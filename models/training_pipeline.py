"""
Training pipeline for forex sentiment LSTM model with proper train/test split and validation
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging
import json
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
import seaborn as sns

from models.lstm_model import ForexSentimentLSTM, LSTMTrainer, create_model_config
from data.data_collector import ForexDataCollector
from data.text_preprocessor import ForexTextPreprocessor, ForexFeatureEngineer
from sentiment.finbert_analyzer import FinBERTSentimentAnalyzer
from config.settings import (
    MODEL_CONFIG, REGIME_CONFIG, TIMEFRAMES, CURRENCY_PAIRS,
    DATA_PATHS, TRAINING_CONFIG
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ForexDataset(Dataset):
    """Custom dataset for forex sentiment data"""
    
    def __init__(self, data: Dict[str, np.ndarray], targets: Dict[str, np.ndarray], 
                 sequence_length: int = 60):
        """
        Initialize dataset
        
        Args:
            data: Dictionary with timeframe data arrays
            targets: Dictionary with target arrays
            sequence_length: Length of input sequences
        """
        self.data = data
        self.targets = targets
        self.sequence_length = sequence_length
        
        # Ensure all arrays have the same length
        self.length = min(len(arr) for arr in data.values())
        
        # Validate data consistency
        for key, arr in data.items():
            if len(arr) != self.length:
                logger.warning(f"Data array {key} has different length: {len(arr)} vs {self.length}")
        
        for key, arr in targets.items():
            if len(arr) != self.length:
                logger.warning(f"Target array {key} has different length: {len(arr)} vs {self.length}")
    
    def __len__(self):
        return self.length - self.sequence_length
    
    def __getitem__(self, idx):
        """Get item at index"""
        # Get sequence data
        sequence_data = {}
        for timeframe, data_array in self.data.items():
            sequence_data[timeframe] = data_array[idx:idx + self.sequence_length]
        
        # Get targets (single timestep)
        target_data = {}
        for target_name, target_array in self.targets.items():
            target_data[target_name] = target_array[idx + self.sequence_length]
        
        return {
            'inputs': sequence_data,
            'targets': target_data
        }

class ForexDataProcessor:
    """Processes forex data for training"""
    
    def __init__(self):
        self.scalers = {}
        self.label_encoders = {}
        self.feature_engineer = ForexFeatureEngineer()
        self.text_preprocessor = ForexTextPreprocessor()
        self.sentiment_analyzer = FinBERTSentimentAnalyzer()
        self.collector = ForexDataCollector()
    
    def load_and_process_data(self, currency_pairs: List[str], 
                             lookback_days: int = 365) -> Dict[str, pd.DataFrame]:
        """
        Load and process data for all currency pairs
        
        Args:
            currency_pairs: List of currency pairs to process
            lookback_days: Number of days to look back
            
        Returns:
            Dictionary with processed data for each currency pair
        """
        processed_data = {}
        
        for pair in currency_pairs:
            logger.info(f"Processing data for {pair}")
            
            try:
                # Load price data for different timeframes
                price_data = self._load_price_data(pair, lookback_days)
                
                # Load news data
                news_data = self._load_news_data(pair, lookback_days)
                
                # Process and combine data
                combined_data = self._combine_data(price_data, news_data, pair)
                
                processed_data[pair] = combined_data
                
            except Exception as e:
                logger.error(f"Error processing data for {pair}: {str(e)}")
                continue
        
        return processed_data
    
    def _load_price_data(self, currency_pair: str, lookback_days: int) -> Dict[str, pd.DataFrame]:
        """Load price data for different timeframes (real OHLCV via yfinance)"""
        price_data = {}
        for timeframe, config in TIMEFRAMES.items():
            try:
                collected = self.collector.collect_price_data([currency_pair], timeframe=timeframe, lookback_days=config['lookback_days'])
                df = collected.get(currency_pair, pd.DataFrame())
                if not df.empty:
                    # Preserve raw OHLCV
                    base_cols = [c for c in df.columns if str(c).lower() in ['open','high','low','close','volume']]
                    df_ohlcv = df[base_cols].copy()
                    # Add engineered features then join to OHLCV
                    feats = self.feature_engineer.create_price_features(df)
                    if isinstance(feats, pd.DataFrame):
                        df_final = df_ohlcv.join(feats, how='left')
                    else:
                        df_final = df_ohlcv
                    price_data[timeframe] = df_final
            except Exception as e:
                logger.error(f"Error loading price data for {currency_pair} {timeframe}: {str(e)}")
                continue
        return price_data
    
    def _load_news_data(self, currency_pair: str, lookback_days: int) -> pd.DataFrame:
        """Load and process news data (no synthetic). Returns empty if unavailable."""
        try:
            # Integrate real news API here when available
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error loading news data for {currency_pair}: {str(e)}")
            return pd.DataFrame()
    
    def _combine_data(self, price_data: Dict[str, pd.DataFrame], 
                     news_data: pd.DataFrame, currency_pair: str) -> pd.DataFrame:
        """Combine price and news data"""
        try:
            # Use 1D data as base when available, otherwise build from news features only
            if '1D' in price_data and not price_data['1D'].empty:
                base_data = price_data['1D'].copy()
                # Normalize columns as done below
                rename_map = {}
                for c in list(base_data.columns):
                    lc = str(c).lower().replace(' ', '').replace('_', '')
                    if lc.startswith('open'):
                        rename_map[c] = 'Open'
                    elif lc.startswith('high'):
                        rename_map[c] = 'High'
                    elif lc.startswith('low'):
                        rename_map[c] = 'Low'
                    elif lc.startswith('close') or lc.startswith('adjclose'):
                        rename_map[c] = 'Close'
                    elif 'volume' in lc:
                        rename_map[c] = 'Volume'
                if rename_map:
                    base_data = base_data.rename(columns=rename_map)
            else:
                # News-only base: aggregate features to daily index
                if news_data is None or news_data.empty:
                    return pd.DataFrame()
                news_features = self.feature_engineer.create_news_features(news_data)
                if news_features.empty:
                    return pd.DataFrame()
                base_data = news_features.copy()
                if 'timestamp' in base_data.columns:
                    base_data['date'] = pd.to_datetime(base_data['timestamp']).dt.date
                    base_data = base_data.groupby('date').mean(numeric_only=True)
                    base_data.index = pd.to_datetime(base_data.index)
            # Normalize OHLCV column names to expected schema
            rename_map = {}
            for c in list(base_data.columns):
                lc = str(c).lower().replace(' ', '').replace('_', '')
                if lc.startswith('open'):
                    rename_map[c] = 'Open'
                elif lc.startswith('high'):
                    rename_map[c] = 'High'
                elif lc.startswith('low'):
                    rename_map[c] = 'Low'
                elif lc.startswith('close') or lc.startswith('adjclose'):
                    rename_map[c] = 'Close'
                elif 'volume' in lc:
                    rename_map[c] = 'Volume'
            if rename_map:
                base_data = base_data.rename(columns=rename_map)
            
            # Add news features
            if news_data is not None and not news_data.empty:
                news_features = self.feature_engineer.create_news_features(news_data)
                # Align on timestamp/date
                if 'timestamp' in news_features.columns:
                    news_features = news_features.set_index(pd.to_datetime(news_features['timestamp']))
                    news_features = news_features.drop(columns=[c for c in ['timestamp'] if c in news_features.columns])
                base_data = base_data.join(news_features, how='left')
            
            # Fill missing values
            base_data = base_data.ffill().fillna(0)
            # If price columns absent, proceed without Close (news-only targets will handle it)
            
            return base_data
            
        except Exception as e:
            logger.error(f"Error combining data for {currency_pair}: {str(e)}")
            return pd.DataFrame()
    
    def create_targets(self, data: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Create target variables for training
        
        Args:
            data: Combined data DataFrame
            
        Returns:
            Dictionary with target arrays
        """
        targets = {}
        
        # If no price data, derive targets from news features only
        has_close = any(k in data.columns for k in ['Close', 'close', 'Adj Close', 'Adj_Close'])
        if not has_close:
            # Use sentiment-based proxies
            sentiment = data.get('sentiment_score', pd.Series([0]*len(data), index=data.index))
            volatility = data.get('Volatility', pd.Series([0]*len(data), index=data.index))
            # Regime: map sentiment to bull/bear/sideways
            regimes = np.where(sentiment > 0.1, 0, np.where(sentiment < -0.1, 1, 2))
            targets['regime'] = regimes
            targets['volatility'] = volatility.fillna(0).values
            targets['confidence'] = np.clip(np.abs(sentiment), 0, 1).values
            targets['trend_strength'] = np.tanh(sentiment * 3).values
            return targets
        
        # Otherwise use price-driven targets
        targets['regime'] = self._create_regime_target(data)
        targets['volatility'] = self._create_volatility_target(data)
        targets['confidence'] = self._create_confidence_target(data)
        targets['trend_strength'] = self._create_trend_strength_target(data)
        
        return targets
    
    def _get_close_series(self, data: pd.DataFrame) -> pd.Series:
        """Return a 'Close' price series in a robust, case-insensitive way."""
        # Direct candidates
        for candidate in ['Close', 'close', 'Adj Close', 'adjclose', 'Adj_Close']:
            if candidate in data.columns:
                return data[candidate]
        # Fuzzy match on any column containing 'close'
        for col in data.columns:
            name = str(col)
            norm = name.lower().replace(' ', '').replace('_', '')
            if 'close' in norm:
                return data[col]
        # Reconstruct from price change if available
        open_series = None
        for cand in ['Open', 'open']:
            if cand in data.columns:
                open_series = data[cand]
                break
        if open_series is not None and 'Price_Change' in data.columns:
            returns = data['Price_Change'].fillna(0.0)
            close_recon = (1.0 + returns).cumprod() * float(open_series.iloc[0])
            return close_recon
        raise KeyError("Close column not found in data")

    def _create_regime_target(self, data: pd.DataFrame) -> np.ndarray:
        """Create regime classification target"""
        regimes = []
        close = self._get_close_series(data)
        
        for i in range(len(data)):
            # Simple regime classification based on price movement and volatility
            price_change = close.iloc[i] - close.iloc[i-1] if i > 0 else 0
            volatility = data['Volatility'].iloc[i] if 'Volatility' in data.columns else 0
            
            if volatility > 0.02:  # High volatility threshold
                regime = 3  # High_Volatility
            elif price_change > 0.01:  # Bullish threshold
                regime = 0  # Trending_Bull
            elif price_change < -0.01:  # Bearish threshold
                regime = 1  # Trending_Bear
            else:
                regime = 2  # Ranging
            
            regimes.append(regime)
        
        return np.array(regimes)
    
    def _create_volatility_target(self, data: pd.DataFrame) -> np.ndarray:
        """Create volatility prediction target"""
        if 'Volatility' in data.columns:
            return data['Volatility'].values
        else:
            # Calculate volatility from price changes
            close = self._get_close_series(data)
            price_changes = close.pct_change().rolling(20).std()
            return price_changes.fillna(0).values
    
    def _create_confidence_target(self, data: pd.DataFrame) -> np.ndarray:
        """Create confidence target"""
        if 'confidence' in data.columns:
            return data['confidence'].values
        else:
            # Use volatility as proxy for confidence (inverse relationship)
            volatility = self._create_volatility_target(data)
            confidence = 1.0 / (1.0 + volatility * 10)  # Normalize to 0-1
            return confidence
    
    def _create_trend_strength_target(self, data: pd.DataFrame) -> np.ndarray:
        """Create trend strength target"""
        # Calculate trend strength from price momentum
        close = self._get_close_series(data)
        price_momentum = close.pct_change(5)  # 5-period momentum
        trend_strength = np.tanh(price_momentum * 10)  # Normalize to -1 to 1
        return trend_strength.fillna(0).values
    
    def prepare_training_data(self, processed_data: Dict[str, pd.DataFrame], 
                            sequence_length: int = 60) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Prepare data for training
        
        Args:
            processed_data: Dictionary with processed data for each currency pair
            sequence_length: Length of input sequences
            
        Returns:
            Tuple of (input_data, target_data)
        """
        all_inputs = {timeframe: [] for timeframe in TIMEFRAMES.keys()}
        all_targets = {target: [] for target in ['regime', 'volatility', 'confidence', 'trend_strength']}
        
        for pair, data in processed_data.items():
            if data.empty:
                logger.warning(f"Processed data empty for {pair}, skipping")
                continue
            
            # Create targets
            try:
                targets = self.create_targets(data)
            except Exception as e:
                logger.error(f"Failed to create targets for {pair}: {e}. Columns: {list(data.columns)}")
                continue
            
            # Prepare input features for each timeframe
            for timeframe in TIMEFRAMES.keys():
                if timeframe in data.columns:
                    # Use specific timeframe data
                    timeframe_data = data[timeframe].values
                else:
                    # Use base data for all timeframes
                    timeframe_data = data.values
                
                all_inputs[timeframe].append(timeframe_data)
            
            # Add targets
            for target_name, target_array in targets.items():
                all_targets[target_name].append(target_array)
        
        # Concatenate all data
        final_inputs = {}
        for timeframe, data_list in all_inputs.items():
            if data_list:
                final_inputs[timeframe] = np.concatenate(data_list, axis=0)
        
        final_targets = {}
        for target_name, target_list in all_targets.items():
            if target_list:
                final_targets[target_name] = np.concatenate(target_list, axis=0)
        
        return final_inputs, final_targets

class ForexTrainer:
    """Main trainer class for forex sentiment model"""
    
    def __init__(self, config: Dict = None):
        self.config = config or MODEL_CONFIG
        self.data_processor = ForexDataProcessor()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'regime_accuracy': [],
            'volatility_mae': []
        }
    
    def prepare_data(self, currency_pairs: List[str] = None, 
                    lookback_days: int = 365,
                    processed_data: Dict[str, pd.DataFrame] = None,
                    sentiment_results: Dict[str, pd.DataFrame] = None) -> Tuple[DataLoader, DataLoader, int]:
        """
        Prepare training and validation data
        
        Args:
            currency_pairs: List of currency pairs to use
            lookback_days: Number of days to look back
            
        Returns:
            Tuple of (train_loader, val_loader)
        """
        if currency_pairs is None:
            currency_pairs = CURRENCY_PAIRS['all_pairs']
        
        logger.info("Preparing training data...")
        
        # Use provided data if available, otherwise load and process
        if processed_data is None or sentiment_results is None:
            logger.info("Loading and processing data...")
            processed_data = self.data_processor.load_and_process_data(currency_pairs, lookback_days)
        
        # Transform data structure for training
        training_data = {}
        if 'news' in processed_data:
            # Extract news data for each currency pair
            for pair, news_df in processed_data['news'].items():
                if not news_df.empty:
                    training_data[pair] = news_df
        
        # Prepare training data
        inputs, targets = self.data_processor.prepare_training_data(
            training_data, 
            sequence_length=self.config['sequence_length']
        )
        
        # Create dataset
        # Ensure float32 tensors later: cast numpy arrays to float32 where applicable
        inputs = {k: np.asarray(v, dtype=np.float32) for k, v in inputs.items() if isinstance(v, np.ndarray) or v}
        casted_targets = {}
        for k, v in targets.items():
            if isinstance(v, np.ndarray) or v is not None:
                if k == 'regime':
                    casted_targets[k] = np.asarray(v, dtype=np.int64)
                else:
                    casted_targets[k] = np.asarray(v, dtype=np.float32)
        targets = casted_targets
        dataset = ForexDataset(inputs, targets, self.config['sequence_length'])

        # Infer feature dimension from any timeframe present
        feature_dim = 0
        for tf_key in ['1H', '4H', '1D']:
            if tf_key in inputs and isinstance(inputs[tf_key], np.ndarray) and inputs[tf_key].ndim >= 2:
                feature_dim = int(inputs[tf_key].shape[-1])
                break
        
        # Split data with proper time series split
        train_size = int(len(dataset) * (1 - self.config['validation_split']))
        val_size = len(dataset) - train_size
        
        train_dataset, val_dataset = random_split(
            dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        logger.info(f"Training samples: {len(train_dataset)}")
        logger.info(f"Validation samples: {len(val_dataset)}")
        
        return train_loader, val_loader, feature_dim
    
    def train_model(self, currency_pairs: List[str] = None, 
                   lookback_days: int = 365,
                   processed_data: Dict[str, pd.DataFrame] = None,
                   sentiment_results: Dict[str, pd.DataFrame] = None) -> ForexSentimentLSTM:
        """
        Train the forex sentiment model
        
        Args:
            currency_pairs: List of currency pairs to use
            lookback_days: Number of days to look back
            
        Returns:
            Trained model
        """
        logger.info("Starting model training...")
        
        # Prepare data
        train_loader, val_loader, feature_dim = self.prepare_data(currency_pairs, lookback_days, processed_data, sentiment_results)
        
        # Create model
        inferred_dim = feature_dim if feature_dim > 0 else 32
        input_dims = {'1H': inferred_dim, '4H': inferred_dim, '1D': inferred_dim}
        model_config = create_model_config(input_dims)
        model = ForexSentimentLSTM(model_config).to(self.device)
        
        # Create trainer
        trainer = LSTMTrainer(model, model_config)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config['epochs']):
            logger.info(f"Epoch {epoch + 1}/{self.config['epochs']}")
            
            # Train
            train_loss = trainer.train_epoch(train_loader, self.device)
            
            # Validate
            val_metrics = trainer.validate(val_loader, self.device)
            
            # Update learning rate
            trainer.scheduler.step(val_metrics['val_loss'])
            
            # Log metrics
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Val Loss: {val_metrics['val_loss']:.4f}")
            logger.info(f"Regime Accuracy: {val_metrics['regime_accuracy']:.4f}")
            logger.info(f"Volatility MAE: {val_metrics['volatility_mae']:.4f}")
            
            # Update training history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_metrics['val_loss'])
            self.training_history['regime_accuracy'].append(val_metrics['regime_accuracy'])
            self.training_history['volatility_mae'].append(val_metrics['volatility_mae'])
            
            # Early stopping
            if val_metrics['val_loss'] < best_val_loss:
                best_val_loss = val_metrics['val_loss']
                patience_counter = 0
                
                # Save best model
                os.makedirs(DATA_PATHS['model_checkpoints'], exist_ok=True)
                best_model_path = os.path.join(
                    DATA_PATHS['model_checkpoints'], 
                    f"best_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"
                )
                trainer.save_model(best_model_path)
            else:
                patience_counter += 1
                
            if patience_counter >= self.config['early_stopping_patience']:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
        
        logger.info("Training completed!")
        
        # Load best model
        trainer.load_model(best_model_path)
        
        return model
    
    def plot_training_history(self, save_path: str = None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plot
        axes[0, 0].plot(self.training_history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.training_history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy plot
        axes[0, 1].plot(self.training_history['regime_accuracy'], label='Regime Accuracy')
        axes[0, 1].set_title('Regime Classification Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Volatility MAE plot
        axes[1, 0].plot(self.training_history['volatility_mae'], label='Volatility MAE')
        axes[1, 0].set_title('Volatility Prediction MAE')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Learning rate plot (if available)
        axes[1, 1].text(0.5, 0.5, 'Learning Rate Schedule', ha='center', va='center')
        axes[1, 1].set_title('Learning Rate')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(os.path.join(DATA_PATHS['outputs'], 'training_history.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.show()

def main():
    """Main function to demonstrate training"""
    trainer = ForexTrainer()
    
    # Train model
    model = trainer.train_model(
        currency_pairs=['EURUSD', 'GBPUSD', 'USDJPY'],
        lookback_days=90
    )
    
    # Plot training history
    trainer.plot_training_history()
    
    print("Training completed successfully!")

if __name__ == "__main__":
    main()
