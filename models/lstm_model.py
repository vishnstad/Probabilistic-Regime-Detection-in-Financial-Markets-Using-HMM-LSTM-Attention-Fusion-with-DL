"""
Advanced multi-timeframe LSTM architecture with attention mechanisms for forex sentiment analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
import json
import os

from config.settings import (
    MODEL_CONFIG, REGIME_CONFIG, TIMEFRAMES, CURRENCY_PAIRS,
    DATA_PATHS, OUTPUT_CONFIG
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for combining timeframe features"""
    
    def __init__(self, d_model: int, num_heads: int = 8):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear transformations and split into heads
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        # Final linear transformation
        output = self.W_o(context)
        
        return output, attention_weights

class TimeframeLSTM(nn.Module):
    """LSTM module for processing single timeframe data"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2, 
                 dropout: float = 0.3):
        super(TimeframeLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
            bidirectional=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size * 2)  # *2 for bidirectional
        
    def forward(self, x):
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply layer normalization
        lstm_out = self.layer_norm(lstm_out)
        
        # Apply dropout
        lstm_out = self.dropout(lstm_out)
        
        return lstm_out, hidden, cell

class SessionAwareLSTM(nn.Module):
    """Session-aware LSTM for processing trading session data"""
    
    def __init__(self, input_size: int, hidden_size: int, num_sessions: int = 3):
        super(SessionAwareLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_sessions = num_sessions
        
        # Separate LSTM for each trading session
        self.session_lstms = nn.ModuleList([
            nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
            for _ in range(num_sessions)
        ])
        
        # Session attention weights
        self.session_attention = nn.Linear(hidden_size * 2, 1)
        
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x, session_mask):
        """
        Forward pass with session-aware processing
        
        Args:
            x: Input tensor [batch_size, seq_len, input_size]
            session_mask: Session mask [batch_size, seq_len, num_sessions]
        """
        batch_size, seq_len, _ = x.size()
        
        # Process each session
        session_outputs = []
        for i, lstm in enumerate(self.session_lstms):
            # Apply session mask
            masked_input = x * session_mask[:, :, i:i+1]
            
            # LSTM forward pass
            lstm_out, _ = lstm(masked_input)
            session_outputs.append(lstm_out)
        
        # Stack session outputs
        session_outputs = torch.stack(session_outputs, dim=2)  # [batch, seq, sessions, hidden*2]
        
        # Calculate session attention weights
        attention_weights = self.session_attention(session_outputs)  # [batch, seq, sessions, 1]
        attention_weights = F.softmax(attention_weights.squeeze(-1), dim=-1)  # [batch, seq, sessions]
        
        # Apply attention weights
        weighted_output = torch.sum(session_outputs * attention_weights.unsqueeze(-1), dim=2)
        
        return weighted_output, attention_weights

class ForexSentimentLSTM(nn.Module):
    """Advanced multi-timeframe LSTM model for forex sentiment analysis"""
    
    def __init__(self, config: Dict):
        super(ForexSentimentLSTM, self).__init__()
        
        self.config = config
        self.num_regimes = len(REGIME_CONFIG['regimes'])
        
        # Input dimensions for different timeframes
        self.input_dims = {
            '1H': config.get('input_dim_1h', 50),
            '4H': config.get('input_dim_4h', 50),
            '1D': config.get('input_dim_1d', 50)
        }
        
        # LSTM units for each timeframe
        self.lstm_units = config.get('lstm_units', [128, 64, 32])
        
        # Timeframe-specific LSTMs
        self.timeframe_lstms = nn.ModuleDict({
            '1H': TimeframeLSTM(
                input_size=self.input_dims['1H'],
                hidden_size=self.lstm_units[0],
                num_layers=2,
                dropout=config.get('dropout_rate', 0.3)
            ),
            '4H': TimeframeLSTM(
                input_size=self.input_dims['4H'],
                hidden_size=self.lstm_units[1],
                num_layers=2,
                dropout=config.get('dropout_rate', 0.3)
            ),
            '1D': TimeframeLSTM(
                input_size=self.input_dims['1D'],
                hidden_size=self.lstm_units[2],
                num_layers=2,
                dropout=config.get('dropout_rate', 0.3)
            )
        })
        
        # Session-aware LSTM
        self.session_lstm = SessionAwareLSTM(
            input_size=self.input_dims['1H'],
            hidden_size=self.lstm_units[0],
            num_sessions=3
        )
        
        # Multi-head attention for combining timeframes
        self.cross_timeframe_attention = MultiHeadAttention(
            d_model=self.lstm_units[0] * 2,  # *2 for bidirectional
            num_heads=config.get('attention_heads', 8)
        )
        
        # Feature fusion layers
        total_features = sum(self.lstm_units) * 2  # *2 for bidirectional
        self.feature_fusion = nn.Sequential(
            nn.Linear(total_features, 256),
            nn.ReLU(),
            nn.Dropout(config.get('dropout_rate', 0.3)),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(config.get('dropout_rate', 0.3))
        )
        
        # Multi-task output heads
        self.regime_classifier = nn.Linear(128, self.num_regimes)
        self.volatility_predictor = nn.Linear(128, 1)
        self.confidence_estimator = nn.Linear(128, 1)
        self.trend_strength_predictor = nn.Linear(128, 1)
        
        # Attention weight extraction
        self.attention_extractor = nn.Linear(128, 3)  # For 3 timeframes
        
    def forward(self, inputs: Dict[str, torch.Tensor], session_mask: torch.Tensor = None):
        """
        Forward pass through the multi-timeframe LSTM model
        
        Args:
            inputs: Dictionary with timeframe data
            session_mask: Session mask for session-aware processing
            
        Returns:
            Dictionary with model outputs
        """
        timeframe_outputs = {}
        attention_weights = {}
        
        # Process each timeframe
        for timeframe, data in inputs.items():
            if timeframe in self.timeframe_lstms:
                lstm_out, hidden, cell = self.timeframe_lstms[timeframe](data)
                
                # Use last timestep output
                timeframe_outputs[timeframe] = lstm_out[:, -1, :]  # [batch, hidden*2]
        
        # Process session-aware data if available
        if session_mask is not None and '1H' in inputs:
            session_out, session_attention = self.session_lstm(inputs['1H'], session_mask)
            timeframe_outputs['session'] = session_out[:, -1, :]
            attention_weights['session'] = session_attention
        
        # Combine timeframe features
        combined_features = torch.cat([
            timeframe_outputs['1H'],
            timeframe_outputs['4H'],
            timeframe_outputs['1D']
        ], dim=1)
        
        # Apply feature fusion
        fused_features = self.feature_fusion(combined_features)
        
        # Multi-task predictions
        regime_logits = self.regime_classifier(fused_features)
        regime_probs = F.softmax(regime_logits, dim=-1)
        
        volatility_pred = F.relu(self.volatility_predictor(fused_features))  # Ensure positive
        confidence_pred = torch.sigmoid(self.confidence_estimator(fused_features))  # 0-1
        trend_strength_pred = torch.tanh(self.trend_strength_predictor(fused_features))  # -1 to 1
        
        # Extract attention weights for interpretability
        timeframe_attention = F.softmax(self.attention_extractor(fused_features), dim=-1)
        
        return {
            'regime_probabilities': regime_probs,
            'regime_logits': regime_logits,
            'volatility_forecast': volatility_pred,
            'confidence': confidence_pred,
            'trend_strength': trend_strength_pred,
            'timeframe_attention': timeframe_attention,
            'session_attention': attention_weights.get('session'),
            'fused_features': fused_features
        }
    
    def predict_regime(self, inputs: Dict[str, torch.Tensor], 
                      session_mask: torch.Tensor = None) -> Dict[str, float]:
        """
        Predict market regime for given inputs
        
        Args:
            inputs: Dictionary with timeframe data
            session_mask: Session mask for session-aware processing
            
        Returns:
            Dictionary with regime predictions
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(inputs, session_mask)
            
            regime_probs = outputs['regime_probabilities'].cpu().numpy()[0]
            regime_labels = REGIME_CONFIG['regimes']
            
            regime_predictions = {
                label: float(prob) for label, prob in zip(regime_labels, regime_probs)
            }
            
            return {
                'regime_probabilities': regime_predictions,
                'predicted_regime': regime_labels[np.argmax(regime_probs)],
                'confidence': float(outputs['confidence'].cpu().numpy()[0]),
                'volatility_forecast': float(outputs['volatility_forecast'].cpu().numpy()[0]),
                'trend_strength': float(outputs['trend_strength'].cpu().numpy()[0]),
                'timeframe_attention': {
                    '1H': float(outputs['timeframe_attention'][0][0].cpu().numpy()),
                    '4H': float(outputs['timeframe_attention'][0][1].cpu().numpy()),
                    '1D': float(outputs['timeframe_attention'][0][2].cpu().numpy())
                }
            }

class LSTMTrainer:
    """Trainer class for the LSTM model"""
    
    def __init__(self, model: ForexSentimentLSTM, config: Dict):
        self.model = model
        self.config = config
        
        # Setup optimizer and loss functions
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.get('learning_rate', 0.001),
            weight_decay=1e-5
        )
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=5, factor=0.5
        )
        
        # Loss functions for multi-task learning
        self.regime_loss = nn.CrossEntropyLoss()
        self.volatility_loss = nn.MSELoss()
        self.confidence_loss = nn.MSELoss()
        self.trend_loss = nn.MSELoss()
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'regime_accuracy': [],
            'volatility_mae': []
        }
    
    def train_epoch(self, train_loader, device: str = 'cpu') -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move data to device
            inputs = {k: v.to(device) for k, v in batch['inputs'].items()}
            targets = {k: v.to(device) for k, v in batch['targets'].items()}
            session_mask = batch.get('session_mask', None)
            if session_mask is not None:
                session_mask = session_mask.to(device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs, session_mask)
            
            # Calculate losses
            regime_loss = self.regime_loss(outputs['regime_logits'], targets['regime'])
            volatility_loss = self.volatility_loss(outputs['volatility_forecast'], targets['volatility'])
            confidence_loss = self.confidence_loss(outputs['confidence'], targets['confidence'])
            trend_loss = self.trend_loss(outputs['trend_strength'], targets['trend_strength'])
            
            # Combined loss
            total_batch_loss = (
                regime_loss + 
                0.5 * volatility_loss + 
                0.3 * confidence_loss + 
                0.2 * trend_loss
            )
            
            # Backward pass
            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += total_batch_loss.item()
            
            if batch_idx % 100 == 0:
                logger.info(f'Batch {batch_idx}, Loss: {total_batch_loss.item():.4f}')
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader, device: str = 'cpu') -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        regime_correct = 0
        volatility_mae = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Move data to device
                inputs = {k: v.to(device) for k, v in batch['inputs'].items()}
                targets = {k: v.to(device) for k, v in batch['targets'].items()}
                session_mask = batch.get('session_mask', None)
                if session_mask is not None:
                    session_mask = session_mask.to(device)
                
                # Forward pass
                outputs = self.model(inputs, session_mask)
                
                # Calculate losses
                regime_loss = self.regime_loss(outputs['regime_logits'], targets['regime'])
                volatility_loss = self.volatility_loss(outputs['volatility_forecast'], targets['volatility'])
                confidence_loss = self.confidence_loss(outputs['confidence'], targets['confidence'])
                trend_loss = self.trend_loss(outputs['trend_strength'], targets['trend_strength'])
                
                total_batch_loss = (
                    regime_loss + 
                    0.5 * volatility_loss + 
                    0.3 * confidence_loss + 
                    0.2 * trend_loss
                )
                
                total_loss += total_batch_loss.item()
                
                # Calculate metrics
                regime_pred = torch.argmax(outputs['regime_probabilities'], dim=1)
                regime_correct += (regime_pred == targets['regime']).sum().item()
                volatility_mae += torch.abs(outputs['volatility_forecast'] - targets['volatility']).sum().item()
                total_samples += targets['regime'].size(0)
        
        return {
            'val_loss': total_loss / len(val_loader),
            'regime_accuracy': regime_correct / total_samples,
            'volatility_mae': volatility_mae / total_samples
        }
    
    def save_model(self, filepath: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_history': self.training_history,
            'config': self.config
        }
        torch.save(checkpoint, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_history = checkpoint['training_history']
        logger.info(f"Model loaded from {filepath}")

def create_model_config(input_dims: Dict[str, int]) -> Dict:
    """Create model configuration"""
    return {
        'input_dim_1h': input_dims.get('1H', 50),
        'input_dim_4h': input_dims.get('4H', 50),
        'input_dim_1d': input_dims.get('1D', 50),
        'lstm_units': MODEL_CONFIG['lstm_units'],
        'dropout_rate': MODEL_CONFIG['dropout_rate'],
        'attention_heads': MODEL_CONFIG['attention_heads'],
        'learning_rate': MODEL_CONFIG['learning_rate']
    }

def main():
    """Main function to demonstrate model creation"""
    # Create sample model configuration
    input_dims = {'1H': 50, '4H': 50, '1D': 50}
    config = create_model_config(input_dims)
    
    # Create model
    model = ForexSentimentLSTM(config)
    
    # Create sample inputs
    batch_size = 2
    seq_len = 60
    
    sample_inputs = {
        '1H': torch.randn(batch_size, seq_len, input_dims['1H']),
        '4H': torch.randn(batch_size, seq_len, input_dims['4H']),
        '1D': torch.randn(batch_size, seq_len, input_dims['1D'])
    }
    
    # Forward pass
    outputs = model(sample_inputs)
    
    print("Model created successfully!")
    print(f"Regime probabilities shape: {outputs['regime_probabilities'].shape}")
    print(f"Volatility forecast shape: {outputs['volatility_forecast'].shape}")
    print(f"Confidence shape: {outputs['confidence'].shape}")
    print(f"Trend strength shape: {outputs['trend_strength'].shape}")

if __name__ == "__main__":
    main()
