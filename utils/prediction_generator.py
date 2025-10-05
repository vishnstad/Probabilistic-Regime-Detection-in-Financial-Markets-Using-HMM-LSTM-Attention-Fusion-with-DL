"""
Prediction output module for generating JSON format compatible with HMM model
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import logging
import os
import torch

from models.lstm_model import ForexSentimentLSTM, create_model_config
from data.data_collector import ForexDataCollector
from data.text_preprocessor import ForexTextPreprocessor, ForexFeatureEngineer
from sentiment.finbert_analyzer import FinBERTSentimentAnalyzer
from config.settings import (
    CURRENCY_PAIRS, REGIME_CONFIG, TIMEFRAMES, TRADING_SESSIONS,
    DATA_PATHS, OUTPUT_CONFIG, TRAINING_CONFIG
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ForexPredictionGenerator:
    """Generates forex sentiment predictions in JSON format compatible with HMM model"""
    
    def __init__(self, model_path: str = None):
        """
        Initialize prediction generator
        
        Args:
            model_path: Path to trained model checkpoint
        """
        self.model_path = model_path
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize components
        self.data_collector = ForexDataCollector()
        self.text_preprocessor = ForexTextPreprocessor()
        self.feature_engineer = ForexFeatureEngineer()
        self.sentiment_analyzer = FinBERTSentimentAnalyzer()
        
        # Load model if path provided
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """Load trained model from checkpoint"""
        try:
            logger.info(f"Loading model from {model_path}")
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Create model with same config
            config = checkpoint['config']
            self.model = ForexSentimentLSTM(config).to(self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def generate_predictions(self, currency_pairs: List[str] = None, 
                           prediction_date: str = None) -> Dict[str, Any]:
        """
        Generate predictions for specified currency pairs
        
        Args:
            currency_pairs: List of currency pairs to predict
            prediction_date: Date to generate predictions for (YYYY-MM-DD format)
            
        Returns:
            Dictionary with predictions in HMM-compatible format
        """
        if currency_pairs is None:
            currency_pairs = CURRENCY_PAIRS['all_pairs']
        
        if prediction_date is None:
            prediction_date = datetime.now().strftime('%Y-%m-%d')
        
        logger.info(f"Generating predictions for {currency_pairs} on {prediction_date}")
        
        predictions = {
            'timestamp': prediction_date,
            'model_type': 'LSTM_Sentiment',
            'currency_pairs': {},
            'model_metadata': {
                'model_name': 'ForexSentimentLSTM',
                'version': '1.0',
                'training_date': datetime.now().strftime('%Y-%m-%d'),
                'features_used': ['price_data', 'news_sentiment', 'economic_events', 'technical_indicators']
            }
        }
        
        # Generate predictions for each currency pair
        for pair in currency_pairs:
            try:
                pair_predictions = self._predict_currency_pair(pair, prediction_date)
                predictions['currency_pairs'][pair] = pair_predictions
                
            except Exception as e:
                logger.error(f"Error predicting {pair}: {str(e)}")
                # Add error prediction
                predictions['currency_pairs'][pair] = self._create_error_prediction(pair)
        
        return predictions
    
    def _predict_currency_pair(self, currency_pair: str, 
                             prediction_date: str) -> Dict[str, Any]:
        """
        Predict sentiment for a specific currency pair
        
        Args:
            currency_pair: Currency pair to predict
            prediction_date: Date to predict for
            
        Returns:
            Dictionary with predictions
        """
        # Collect recent data
        recent_data = self._collect_recent_data(currency_pair, prediction_date)
        
        if not recent_data:
            logger.warning(f"No recent data available for {currency_pair}")
            return self._create_error_prediction(currency_pair)
        
        # Prepare input features
        input_features = self._prepare_input_features(recent_data, currency_pair)
        
        if not input_features:
            logger.warning(f"Could not prepare input features for {currency_pair}")
            return self._create_error_prediction(currency_pair)
        
        # Generate model predictions
        if self.model is not None:
            model_predictions = self._run_model_prediction(input_features)
        else:
            logger.warning("No model loaded, using fallback predictions")
            model_predictions = self._create_fallback_predictions(currency_pair)
        
        # Format predictions in HMM-compatible format
        formatted_predictions = self._format_predictions(
            model_predictions, currency_pair, prediction_date
        )
        
        return formatted_predictions
    
    def _collect_recent_data(self, currency_pair: str, 
                           prediction_date: str) -> Dict[str, pd.DataFrame]:
        """Collect recent data for prediction"""
        try:
            # Calculate date range
            pred_date = datetime.strptime(prediction_date, '%Y-%m-%d')
            start_date = pred_date - timedelta(days=30)  # Look back 30 days
            
            # Collect price data
            price_data = {}
            for timeframe, config in TIMEFRAMES.items():
                try:
                    data = self.data_collector.collect_price_data(
                        [currency_pair], 
                        timeframe=timeframe,
                        lookback_days=config['lookback_days']
                    )
                    if currency_pair in data:
                        price_data[timeframe] = data[currency_pair]
                except Exception as e:
                    logger.error(f"Error collecting {timeframe} data: {str(e)}")
                    continue
            
            # Collect news data
            news_data = self.data_collector.collect_news_data(
                [currency_pair], 
                lookback_days=30
            )
            
            return {
                'price_data': price_data,
                'news_data': news_data
            }
            
        except Exception as e:
            logger.error(f"Error collecting recent data: {str(e)}")
            return {}
    
    def _prepare_input_features(self, recent_data: Dict[str, pd.DataFrame], 
                               currency_pair: str) -> Optional[Dict[str, torch.Tensor]]:
        """Prepare input features for model prediction"""
        try:
            input_features = {}
            
            # Process price data for each timeframe
            for timeframe, price_data in recent_data['price_data'].items():
                if not price_data.empty:
                    # Create price features
                    price_features = self.feature_engineer.create_price_features(price_data)
                    
                    # Normalize features
                    normalized_features = self.feature_engineer.normalize_features(
                        price_features, 'price'
                    )
                    
                    # Convert to tensor
                    feature_array = normalized_features.values[-60:]  # Last 60 timesteps
                    if len(feature_array) < 60:
                        # Pad with zeros if insufficient data
                        padding = np.zeros((60 - len(feature_array), feature_array.shape[1]))
                        feature_array = np.vstack([padding, feature_array])
                    
                    input_features[timeframe] = torch.FloatTensor(feature_array).unsqueeze(0)
            
            # Process news data
            if not recent_data['news_data'].empty:
                news_features = self.feature_engineer.create_news_features(
                    recent_data['news_data']
                )
                
                # Add news features to 1H timeframe
                if '1H' in input_features:
                    news_array = news_features.values[-60:] if len(news_features) >= 60 else news_features.values
                    if len(news_array) < 60:
                        padding = np.zeros((60 - len(news_array), news_array.shape[1]))
                        news_array = np.vstack([padding, news_array])
                    
                    # Combine with existing 1H features
                    existing_features = input_features['1H'].squeeze(0).numpy()
                    combined_features = np.concatenate([existing_features, news_array], axis=1)
                    input_features['1H'] = torch.FloatTensor(combined_features).unsqueeze(0)
            
            return input_features
            
        except Exception as e:
            logger.error(f"Error preparing input features: {str(e)}")
            return None
    
    def _run_model_prediction(self, input_features: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Run model prediction"""
        try:
            # Move features to device
            device_features = {k: v.to(self.device) for k, v in input_features.items()}
            
            # Generate predictions
            with torch.no_grad():
                predictions = self.model.predict_regime(device_features)
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error running model prediction: {str(e)}")
            return self._create_fallback_predictions("UNKNOWN")
    
    def _create_fallback_predictions(self, currency_pair: str) -> Dict[str, Any]:
        """Create fallback predictions when model is not available"""
        # Create HMM-compatible fallback predictions
        hmm_probabilities = {
            'Sideways': 0.6,  # Higher probability for sideways
            'Bear': 0.2,
            'Bull': 0.2
        }
        
        return {
            'current_regime': {
                'state_index': 0,  # Sideways
                'regime_label': 'Sideways',
                'posterior_probability': 0.6
            },
            'next_step_probabilities': hmm_probabilities,
            'model_info': {
                'symbol': currency_pair.replace('USD', '_USD'),
                'n_states': 3,
                'model_path': f"lstm_sentiment_{currency_pair}_fallback.pth",
                'model_type': 'LSTM_Sentiment_Fallback'
            },
            'current_posterior_distribution': hmm_probabilities,
            'lstm_analysis': {
                'original_regime': 'Ranging',
                'confidence': 0.5,
                'volatility_forecast': 0.01,
                'trend_strength': 0.0,
                'fallback': True
            }
        }
    
    def _format_predictions(self, model_predictions: Dict[str, Any], 
                          currency_pair: str, prediction_date: str) -> Dict[str, Any]:
        """Format predictions in HMM-compatible format"""
        
        # Map LSTM regimes to HMM regime format
        regime_mapping = {
            'Trending_Bull': 'Bull',
            'Trending_Bear': 'Bear', 
            'Ranging': 'Sideways',
            'High_Volatility': 'Sideways'  # Map high volatility to sideways for HMM compatibility
        }
        
        # Get predicted regime and probabilities
        predicted_regime = model_predictions['predicted_regime']
        regime_probs = model_predictions['regime_probabilities']
        
        # Map to HMM format
        hmm_regime = regime_mapping.get(predicted_regime, 'Sideways')
        
        # Create HMM-compatible regime probabilities
        hmm_probabilities = {
            'Sideways': regime_probs.get('Ranging', 0.0) + regime_probs.get('High_Volatility', 0.0),
            'Bear': regime_probs.get('Trending_Bear', 0.0),
            'Bull': regime_probs.get('Trending_Bull', 0.0)
        }
        
        # Normalize probabilities to sum to 1
        total_prob = sum(hmm_probabilities.values())
        if total_prob > 0:
            hmm_probabilities = {k: v/total_prob for k, v in hmm_probabilities.items()}
        
        # Find state index (0=Sideways, 1=Bear, 2=Bull)
        state_index = {'Sideways': 0, 'Bear': 1, 'Bull': 2}[hmm_regime]
        
        # Base prediction structure matching HMM format
        prediction = {
            'timestamp': prediction_date,
            'current_regime': {
                'state_index': state_index,
                'regime_label': hmm_regime,
                'posterior_probability': hmm_probabilities[hmm_regime]
            },
            'next_step_probabilities': hmm_probabilities,
            'model_info': {
                'symbol': currency_pair.replace('USD', '_USD'),  # Convert EURUSD to EUR_USD format
                'n_states': 3,
                'model_path': f"lstm_sentiment_{currency_pair}_model.pth",
                'model_type': 'LSTM_Sentiment'
            },
            'current_posterior_distribution': hmm_probabilities,
            # Additional LSTM-specific information
            'lstm_analysis': {
                'original_regime': predicted_regime,
                'confidence': model_predictions['confidence'],
                'volatility_forecast': model_predictions['volatility_forecast'],
                'trend_strength': model_predictions['trend_strength'],
                'sentiment_analysis': {
                    'overall_sentiment': self._map_regime_to_sentiment(predicted_regime),
                    'sentiment_score': model_predictions['trend_strength'],
                    'confidence': model_predictions['confidence']
                },
                'timeframe_analysis': {
                    'attention_weights': model_predictions['timeframe_attention'],
                    'primary_timeframe': max(model_predictions['timeframe_attention'], 
                                          key=model_predictions['timeframe_attention'].get)
                },
                'trading_session_analysis': self._analyze_trading_sessions(currency_pair, prediction_date),
                'economic_events': self._get_economic_events(prediction_date),
                'feature_importance': self._calculate_feature_importance(model_predictions),
                'risk_assessment': {
                    'volatility_level': self._assess_volatility_level(model_predictions['volatility_forecast']),
                    'confidence_level': self._assess_confidence_level(model_predictions['confidence']),
                    'trend_strength_level': self._assess_trend_strength(model_predictions['trend_strength'])
                }
            }
        }
        
        return prediction
    
    def _map_regime_to_sentiment(self, regime: str) -> str:
        """Map regime to sentiment label"""
        regime_sentiment_map = {
            'Trending_Bull': 'positive',
            'Trending_Bear': 'negative',
            'Ranging': 'neutral',
            'High_Volatility': 'uncertain'
        }
        return regime_sentiment_map.get(regime, 'neutral')
    
    def _analyze_trading_sessions(self, currency_pair: str, prediction_date: str) -> Dict[str, Any]:
        """Analyze trading session sentiment"""
        sessions = {}
        
        for session_name, session_config in TRADING_SESSIONS.items():
            sessions[session_name] = {
                'session_name': session_name,
                'time_range': f"{session_config['start']}-{session_config['end']} UTC",
                'sentiment': 'neutral',  # Would be calculated from session-specific data
                'activity_level': 'medium',  # Would be calculated from volume/news activity
                'impact_score': 0.5  # Would be calculated from historical impact
            }
        
        return sessions
    
    def _get_economic_events(self, prediction_date: str) -> List[Dict[str, Any]]:
        """Get economic events for the prediction date"""
        # This would typically fetch from an economic calendar API
        sample_events = [
            {
                'event': 'FOMC Meeting',
                'currency': 'USD',
                'impact': 'High',
                'time': '14:00 UTC',
                'description': 'Federal Open Market Committee meeting'
            }
        ]
        return sample_events
    
    def _calculate_feature_importance(self, model_predictions: Dict[str, Any]) -> Dict[str, float]:
        """Calculate feature importance scores"""
        # This would typically be extracted from the model's attention weights
        return {
            'price_momentum': 0.3,
            'news_sentiment': 0.25,
            'technical_indicators': 0.2,
            'economic_events': 0.15,
            'trading_session': 0.1
        }
    
    def _assess_volatility_level(self, volatility_forecast: float) -> str:
        """Assess volatility level"""
        if volatility_forecast > 0.02:
            return 'high'
        elif volatility_forecast > 0.01:
            return 'medium'
        else:
            return 'low'
    
    def _assess_confidence_level(self, confidence: float) -> str:
        """Assess confidence level"""
        if confidence > 0.8:
            return 'high'
        elif confidence > 0.6:
            return 'medium'
        else:
            return 'low'
    
    def _assess_trend_strength(self, trend_strength: float) -> str:
        """Assess trend strength level"""
        if abs(trend_strength) > 0.7:
            return 'strong'
        elif abs(trend_strength) > 0.3:
            return 'moderate'
        else:
            return 'weak'
    
    def _create_error_prediction(self, currency_pair: str) -> Dict[str, Any]:
        """Create error prediction when data is unavailable"""
        return {
            'currency_pair': currency_pair,
            'timestamp': datetime.now().strftime('%Y-%m-%d'),
            'model_type': 'LSTM_Sentiment',
            'error': True,
            'error_message': 'Insufficient data for prediction',
            'regime_probabilities': {
                'Trending_Bull': 0.25,
                'Trending_Bear': 0.25,
                'Ranging': 0.25,
                'High_Volatility': 0.25
            },
            'predicted_regime': 'Ranging',
            'confidence': 0.0,
            'volatility_forecast': 0.0,
            'trend_strength': 0.0
        }
    
    def save_predictions(self, predictions: Dict[str, Any], 
                       output_path: str = None) -> str:
        """
        Save predictions to JSON file
        
        Args:
            predictions: Predictions dictionary
            output_path: Output file path
            
        Returns:
            Path to saved file
        """
        try:
            if output_path is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_path = os.path.join(
                    DATA_PATHS['outputs'], 
                    f"lstm_predictions_{timestamp}.json"
                )
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(predictions, f, indent=2, default=str)
            
            logger.info(f"Predictions saved to {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error saving predictions: {str(e)}")
            raise
    
    def load_predictions(self, file_path: str) -> Dict[str, Any]:
        """Load predictions from JSON file"""
        try:
            with open(file_path, 'r') as f:
                predictions = json.load(f)
            
            logger.info(f"Predictions loaded from {file_path}")
            return predictions
            
        except Exception as e:
            logger.error(f"Error loading predictions: {str(e)}")
            raise
    
    def compare_with_hmm(self, lstm_predictions: Dict[str, Any], 
                        hmm_predictions: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare LSTM predictions with HMM predictions
        
        Args:
            lstm_predictions: LSTM model predictions
            hmm_predictions: HMM model predictions (single currency pair format)
            
        Returns:
            Comparison analysis
        """
        comparison = {
            'timestamp': lstm_predictions.get('timestamp', hmm_predictions.get('timestamp')),
            'comparison_analysis': {},
            'consensus_analysis': {},
            'disagreement_analysis': {},
            'probability_comparison': {}
        }
        
        # Handle single currency pair HMM format
        if 'current_regime' in hmm_predictions:
            # Single currency pair comparison
            symbol = hmm_predictions['model_info']['symbol']
            currency_pair = symbol.replace('_', '')  # Convert EUR_USD to EURUSD
            
            if currency_pair in lstm_predictions.get('currency_pairs', {}):
                lstm_pred = lstm_predictions['currency_pairs'][currency_pair]
                
                # Extract HMM regime information
                hmm_regime = hmm_predictions['current_regime']['regime_label']
                hmm_confidence = hmm_predictions['current_regime']['posterior_probability']
                hmm_probabilities = hmm_predictions['next_step_probabilities']
                
                # Extract LSTM regime information
                lstm_regime = lstm_pred['current_regime']['regime_label']
                lstm_confidence = lstm_pred['current_regime']['posterior_probability']
                lstm_probabilities = lstm_pred['next_step_probabilities']
                
                # Compare regime predictions
                comparison['comparison_analysis'][currency_pair] = {
                    'lstm_regime': lstm_regime,
                    'hmm_regime': hmm_regime,
                    'agreement': lstm_regime == hmm_regime,
                    'lstm_confidence': lstm_confidence,
                    'hmm_confidence': hmm_confidence,
                    'lstm_state_index': lstm_pred['current_regime']['state_index'],
                    'hmm_state_index': hmm_predictions['current_regime']['state_index']
                }
                
                # Probability comparison
                comparison['probability_comparison'][currency_pair] = {
                    'sideways': {
                        'lstm': lstm_probabilities.get('Sideways', 0.0),
                        'hmm': hmm_probabilities.get('Sideways', 0.0),
                        'difference': abs(lstm_probabilities.get('Sideways', 0.0) - hmm_probabilities.get('Sideways', 0.0))
                    },
                    'bear': {
                        'lstm': lstm_probabilities.get('Bear', 0.0),
                        'hmm': hmm_probabilities.get('Bear', 0.0),
                        'difference': abs(lstm_probabilities.get('Bear', 0.0) - hmm_probabilities.get('Bear', 0.0))
                    },
                    'bull': {
                        'lstm': lstm_probabilities.get('Bull', 0.0),
                        'hmm': hmm_probabilities.get('Bull', 0.0),
                        'difference': abs(lstm_probabilities.get('Bull', 0.0) - hmm_probabilities.get('Bull', 0.0))
                    }
                }
                
                # Consensus analysis
                if lstm_regime == hmm_regime:
                    comparison['consensus_analysis'][currency_pair] = {
                        'consensus_regime': lstm_regime,
                        'consensus_confidence': (lstm_confidence + hmm_confidence) / 2,
                        'agreement_strength': 'high' if lstm_confidence > 0.7 and hmm_confidence > 0.7 else 'medium',
                        'probability_alignment': 'good' if max(comparison['probability_comparison'][currency_pair][regime]['difference'] 
                                                               for regime in ['sideways', 'bear', 'bull']) < 0.2 else 'poor'
                    }
                else:
                    comparison['disagreement_analysis'][currency_pair] = {
                        'lstm_regime': lstm_regime,
                        'hmm_regime': hmm_regime,
                        'disagreement_type': 'regime_mismatch',
                        'lstm_confidence': lstm_confidence,
                        'hmm_confidence': hmm_confidence,
                        'confidence_difference': abs(lstm_confidence - hmm_confidence),
                        'max_probability_difference': max(comparison['probability_comparison'][currency_pair][regime]['difference'] 
                                                        for regime in ['sideways', 'bear', 'bull'])
                    }
        
        # Handle multiple currency pairs format (legacy support)
        elif 'currency_pairs' in hmm_predictions:
            for pair in lstm_predictions.get('currency_pairs', {}).keys():
                if pair in hmm_predictions.get('currency_pairs', {}):
                    lstm_pred = lstm_predictions['currency_pairs'][pair]
                    hmm_pred = hmm_predictions['currency_pairs'][pair]
                    
                    # Compare regime predictions
                    lstm_regime = lstm_pred.get('predicted_regime', 'Unknown')
                    hmm_regime = hmm_pred.get('predicted_regime', 'Unknown')
                    
                    comparison['comparison_analysis'][pair] = {
                        'lstm_regime': lstm_regime,
                        'hmm_regime': hmm_regime,
                        'agreement': lstm_regime == hmm_regime,
                        'lstm_confidence': lstm_pred.get('confidence', 0.0),
                        'hmm_confidence': hmm_pred.get('confidence', 0.0)
                    }
        
        return comparison

def main():
    """Main function to demonstrate prediction generation"""
    # Initialize prediction generator
    generator = ForexPredictionGenerator()
    
    # Generate predictions
    predictions = generator.generate_predictions(
        currency_pairs=['EURUSD', 'GBPUSD', 'USDJPY'],
        prediction_date='2024-10-04'  # Example date
    )
    
    # Save predictions
    output_path = generator.save_predictions(predictions)
    
    print(f"Predictions generated and saved to: {output_path}")
    print(f"Predicted regimes:")
    for pair, pred in predictions['currency_pairs'].items():
        print(f"  {pair}: {pred['predicted_regime']} (confidence: {pred['confidence']:.3f})")

if __name__ == "__main__":
    main()
