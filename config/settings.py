"""
Configuration settings for Forex Sentiment Analysis
"""

import os
from datetime import datetime, timedelta
from typing import Dict, List

# API Configuration
ALPHA_VANTAGE_API_KEY = os.getenv('ALPHA_VANTAGE_API_KEY', 'SP8BTASNM1RA6YUV')
NEWS_API_KEY = os.getenv('NEWS_API_KEY', '')
FMP_API_KEY = ''
RAPIDAPI_KEY = ''
RAPIDAPI_HOST = ''

# Currency Pairs Configuration
CURRENCY_PAIRS = {
    'major_pairs': ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD'],
    'commodity_pairs': ['XAUUSD', 'XAGUSD'],
    'all_pairs': ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD', 'XAUUSD', 'XAGUSD']
}

# Trading Sessions Configuration
TRADING_SESSIONS = {
    'asian': {'start': '00:00', 'end': '09:00', 'timezone': 'UTC'},
    'european': {'start': '07:00', 'end': '16:00', 'timezone': 'UTC'},
    'american': {'start': '13:00', 'end': '22:00', 'timezone': 'UTC'}
}

# Timeframes Configuration
TIMEFRAMES = {
    '1H': {'interval': '1h', 'lookback_days': 30},
    '4H': {'interval': '4h', 'lookback_days': 90},
    '1D': {'interval': '1d', 'lookback_days': 365}
}

# Pipeline toggles
NEWS_ONLY = True

# Model Configuration
MODEL_CONFIG = {
    'lstm_units': [128, 64, 32],
    'dropout_rate': 0.3,
    'recurrent_dropout': 0.2,
    'attention_heads': 8,
    'sequence_length': 60,
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001,
    'validation_split': 0.2,
    'early_stopping_patience': 10
}

# Sentiment Analysis Configuration
SENTIMENT_CONFIG = {
    'finbert_model': 'ProsusAI/finbert',
    'max_length': 512,
    'batch_size': 16,
    'confidence_threshold': 0.7
}

# Regime Classification Configuration
REGIME_CONFIG = {
    'regimes': ['Trending_Bull', 'Trending_Bear', 'Ranging', 'High_Volatility'],
    'trend_threshold': 0.3,
    'volatility_threshold': 0.7,
    'adx_threshold': 25
}

# Economic Events Configuration
ECONOMIC_EVENTS = {
    'high_impact': ['FOMC', 'ECB', 'BOE', 'BOJ', 'NFP', 'CPI', 'GDP'],
    'medium_impact': ['Retail Sales', 'Industrial Production', 'Trade Balance'],
    'low_impact': ['Consumer Confidence', 'PMI', 'Unemployment Claims']
}

# Technical Indicators Configuration
TECHNICAL_INDICATORS = {
    'momentum': ['RSI', 'MACD', 'Stochastic', 'Williams_R', 'CCI'],
    'trend': ['ADX', 'EMA', 'SMA', 'Bollinger_Bands'],
    'volatility': ['ATR', 'Parkinson_Volatility', 'Garman_Klass_Volatility'],
    'volume': ['OBV', 'Volume_SMA']
}

# Data Paths
DATA_PATHS = {
    'raw_data': 'data/raw/',
    'processed_data': 'data/processed/',
    'news_data': 'data/news/',
    'sentiment_data': 'data/sentiment/',
    'model_checkpoints': 'models/checkpoints/',
    'outputs': 'outputs/',
    'logs': 'logs/'
}

# Feature Engineering Configuration
FEATURE_CONFIG = {
    'text_features': ['sentiment_score', 'sentiment_confidence', 'news_count', 'event_impact'],
    'technical_features': TECHNICAL_INDICATORS,
    'session_features': ['asian_sentiment', 'european_sentiment', 'american_sentiment'],
    'currency_features': ['currency_strength', 'cross_correlation', 'volatility_ratio']
}

# Evaluation Metrics Configuration
EVALUATION_CONFIG = {
    'regime_metrics': ['accuracy', 'precision', 'recall', 'f1_score'],
    'sentiment_metrics': ['mae', 'rmse', 'correlation'],
    'trading_metrics': ['sharpe_ratio', 'max_drawdown', 'win_rate', 'pip_accuracy'],
    'backtest_periods': ['1M', '3M', '6M', '1Y']
}

# Output Format Configuration (compatible with HMM model)
OUTPUT_CONFIG = {
    'prediction_format': {
        'timestamp': 'ISO_format',
        'currency_pair': 'string',
        'regime_probabilities': 'dict',
        'sentiment_score': 'float',
        'confidence': 'float',
        'volatility_forecast': 'float',
        'trend_strength': 'float',
        'session_sentiment': 'dict',
        'economic_events': 'list',
        'feature_importance': 'dict'
    }
}

# Training Configuration
TRAINING_CONFIG = {
    'train_end_date': datetime.now() - timedelta(days=1),  # Train until yesterday
    'test_start_date': datetime.now() - timedelta(days=1),  # Test on yesterday
    'validation_split': 0.2,
    'cross_validation_folds': 5,
    'hyperparameter_tuning': True
}

def get_currency_tickers() -> List[str]:
    """Get all currency pair tickers"""
    return CURRENCY_PAIRS['all_pairs']

def get_trading_sessions() -> Dict[str, Dict]:
    """Get trading session configuration"""
    return TRADING_SESSIONS

def get_model_config() -> Dict:
    """Get model configuration"""
    return MODEL_CONFIG

def get_sentiment_config() -> Dict:
    """Get sentiment analysis configuration"""
    return SENTIMENT_CONFIG

def get_regime_config() -> Dict:
    """Get regime classification configuration"""
    return REGIME_CONFIG
