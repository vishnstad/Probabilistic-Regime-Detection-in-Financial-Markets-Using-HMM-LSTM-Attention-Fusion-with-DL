"""
Forex-specific text preprocessing and feature engineering module
"""

import re
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import spacy

from config.settings import (
    CURRENCY_PAIRS, TRADING_SESSIONS, ECONOMIC_EVENTS,
    TECHNICAL_INDICATORS, FEATURE_CONFIG, DATA_PATHS
)

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except:
    pass

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ForexTextPreprocessor:
    """Preprocesses financial news text with forex-specific features"""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
        # Forex-specific terms
        self.forex_terms = {
            'currency_pairs': CURRENCY_PAIRS['all_pairs'],
            'central_banks': ['FED', 'ECB', 'BOE', 'BOJ', 'RBA', 'BOC', 'SNB', 'RBNZ'],
            'economic_indicators': ['GDP', 'CPI', 'PPI', 'NFP', 'Unemployment', 'Retail Sales', 'PMI'],
            'trading_terms': ['bullish', 'bearish', 'volatility', 'momentum', 'resistance', 'support', 'breakout']
        }
        
        # Currency-specific keywords
        self.currency_keywords = {
            'EUR': ['euro', 'european', 'ecb', 'european central bank'],
            'USD': ['dollar', 'usd', 'fed', 'federal reserve', 'america', 'us'],
            'GBP': ['pound', 'sterling', 'boe', 'bank of england', 'britain', 'uk'],
            'JPY': ['yen', 'jpy', 'boj', 'bank of japan', 'japan', 'japanese'],
            'AUD': ['australian dollar', 'aud', 'rba', 'reserve bank of australia', 'australia'],
            'CAD': ['canadian dollar', 'cad', 'boc', 'bank of canada', 'canada'],
            'CHF': ['swiss franc', 'chf', 'snb', 'swiss national bank', 'switzerland'],
            'XAU': ['gold', 'xau', 'precious metal', 'safe haven'],
            'XAG': ['silver', 'xag', 'precious metal']
        }
        
        # Load spaCy model for NER
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found, using basic preprocessing")
            self.nlp = None
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess financial news text
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Preprocessed text
        """
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep forex symbols
        text = re.sub(r'[^\w\s\$€£¥₽%]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and remove stopwords
        tokens = word_tokenize(text)
        tokens = [token for token in tokens if token not in self.stop_words]
        
        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return ' '.join(tokens)
    
    def extract_currency_mentions(self, text: str) -> Dict[str, int]:
        """
        Extract currency mentions from text
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with currency mentions and counts
        """
        currency_mentions = {}
        
        for currency, keywords in self.currency_keywords.items():
            count = 0
            for keyword in keywords:
                count += len(re.findall(r'\b' + re.escape(keyword) + r'\b', text.lower()))
            if count > 0:
                currency_mentions[currency] = count
        
        return currency_mentions
    
    def extract_economic_events(self, text: str) -> List[str]:
        """
        Extract economic events mentioned in text
        
        Args:
            text: Text to analyze
            
        Returns:
            List of economic events found
        """
        events_found = []
        
        for event_type, events in ECONOMIC_EVENTS.items():
            for event in events:
                if re.search(r'\b' + re.escape(event) + r'\b', text, re.IGNORECASE):
                    events_found.append(event)
        
        return events_found
    
    def calculate_sentiment_features(self, text: str) -> Dict[str, float]:
        """
        Calculate sentiment-related features
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment features
        """
        features = {}
        
        # Text length features
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(re.split(r'[.!?]+', text))
        
        # Forex-specific sentiment indicators
        bullish_words = ['bullish', 'rise', 'increase', 'gain', 'up', 'strong', 'positive', 'growth']
        bearish_words = ['bearish', 'fall', 'decrease', 'loss', 'down', 'weak', 'negative', 'decline']
        
        bullish_count = sum(1 for word in bullish_words if word in text.lower())
        bearish_count = sum(1 for word in bearish_words if word in text.lower())
        
        features['bullish_sentiment'] = bullish_count
        features['bearish_sentiment'] = bearish_count
        features['sentiment_ratio'] = bullish_count / (bearish_count + 1)  # Avoid division by zero
        
        # Volatility indicators
        volatility_words = ['volatile', 'volatility', 'uncertain', 'unstable', 'turbulent']
        features['volatility_mentions'] = sum(1 for word in volatility_words if word in text.lower())
        
        # Central bank mentions
        cb_mentions = sum(1 for cb in self.forex_terms['central_banks'] if cb.lower() in text.lower())
        features['central_bank_mentions'] = cb_mentions
        
        return features
    
    def extract_temporal_features(self, timestamp: datetime) -> Dict[str, float]:
        """
        Extract temporal features from timestamp
        
        Args:
            timestamp: Timestamp to analyze
            
        Returns:
            Dictionary with temporal features
        """
        features = {}
        
        # Time-based features
        features['hour'] = timestamp.hour
        features['day_of_week'] = timestamp.weekday()
        features['day_of_month'] = timestamp.day
        features['month'] = timestamp.month
        features['quarter'] = (timestamp.month - 1) // 3 + 1
        
        # Trading session features
        hour = timestamp.hour
        
        if 0 <= hour < 9:
            features['asian_session'] = 1
            features['european_session'] = 0
            features['american_session'] = 0
        elif 7 <= hour < 16:
            features['asian_session'] = 0
            features['european_session'] = 1
            features['american_session'] = 0
        elif 13 <= hour < 22:
            features['asian_session'] = 0
            features['european_session'] = 0
            features['american_session'] = 1
        else:
            features['asian_session'] = 0
            features['european_session'] = 0
            features['american_session'] = 0
        
        # Market hours (binary)
        features['market_hours'] = 1 if any([
            features['asian_session'], 
            features['european_session'], 
            features['american_session']
        ]) else 0
        
        return features

class ForexFeatureEngineer:
    """Engineers features for forex sentiment analysis"""
    
    def __init__(self):
        self.scalers = {}
        self.vectorizers = {}
        
    def create_price_features(self, price_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create price-based features
        
        Args:
            price_data: OHLCV data with technical indicators
            
        Returns:
            DataFrame with engineered features
        """
        features = pd.DataFrame(index=price_data.index)
        
        # Price change features
        features['price_change_1h'] = price_data['Close'].pct_change(1)
        features['price_change_4h'] = price_data['Close'].pct_change(4)
        features['price_change_1d'] = price_data['Close'].pct_change(24)
        
        # Volatility features
        features['volatility_1h'] = price_data['Close'].rolling(4).std()
        features['volatility_4h'] = price_data['Close'].rolling(16).std()
        features['volatility_1d'] = price_data['Close'].rolling(96).std()
        
        # Technical indicator features
        if 'RSI' in price_data.columns:
            features['rsi'] = price_data['RSI']
            features['rsi_overbought'] = (price_data['RSI'] > 70).astype(int)
            features['rsi_oversold'] = (price_data['RSI'] < 30).astype(int)
        
        if 'MACD' in price_data.columns:
            features['macd'] = price_data['MACD']
            features['macd_signal'] = price_data['MACD_signal']
            features['macd_bullish'] = (price_data['MACD'] > price_data['MACD_signal']).astype(int)
        
        if 'ADX' in price_data.columns:
            features['adx'] = price_data['ADX']
            features['adx_trending'] = (price_data['ADX'] > 25).astype(int)
        
        # Bollinger Bands features
        if all(col in price_data.columns for col in ['BB_upper', 'BB_lower', 'BB_middle']):
            bb_position = (price_data['Close'] - price_data['BB_lower']) / (price_data['BB_upper'] - price_data['BB_lower'])
            features['bb_position'] = bb_position
            features['bb_squeeze'] = ((price_data['BB_upper'] - price_data['BB_lower']) / price_data['BB_middle'] < 0.1).astype(int)
        
        # Volume features
        if 'Volume' in price_data.columns:
            features['volume_ratio'] = price_data['Volume'] / price_data['Volume'].rolling(20).mean()
            features['volume_spike'] = (features['volume_ratio'] > 2).astype(int)
        
        return features
    
    def create_news_features(self, news_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create news-based features
        
        Args:
            news_data: News data with sentiment scores
            
        Returns:
            DataFrame with engineered features
        """
        features = pd.DataFrame(index=news_data.index)
        
        # Sentiment features
        if 'sentiment_score' in news_data.columns:
            features['sentiment_score'] = news_data['sentiment_score']
            features['sentiment_positive'] = (news_data['sentiment_score'] > 0.1).astype(int)
            features['sentiment_negative'] = (news_data['sentiment_score'] < -0.1).astype(int)
        
        # News volume features
        features['news_count_1h'] = news_data.groupby(pd.Grouper(freq='1H')).size()
        features['news_count_4h'] = news_data.groupby(pd.Grouper(freq='4H')).size()
        features['news_count_1d'] = news_data.groupby(pd.Grouper(freq='1D')).size()
        
        # Sentiment aggregation features
        if 'sentiment_score' in news_data.columns:
            sentiment_1h = news_data.groupby(pd.Grouper(freq='1H'))['sentiment_score'].agg(['mean', 'std', 'count'])
            features['sentiment_mean_1h'] = sentiment_1h['mean']
            features['sentiment_std_1h'] = sentiment_1h['std']
            features['sentiment_count_1h'] = sentiment_1h['count']
        
        return features
    
    def create_cross_currency_features(self, price_data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Create cross-currency correlation features
        
        Args:
            price_data_dict: Dictionary with currency pairs as keys and price data as values
            
        Returns:
            Dictionary with cross-currency features
        """
        cross_features = {}
        
        # Calculate currency strength indices
        currency_strength = self._calculate_currency_strength(price_data_dict)
        
        for pair, price_data in price_data_dict.items():
            features = pd.DataFrame(index=price_data.index)
            
            # Currency strength features
            base_currency = pair[:3]
            quote_currency = pair[3:]
            
            if base_currency in currency_strength:
                features[f'{base_currency}_strength'] = currency_strength[base_currency]
            if quote_currency in currency_strength:
                features[f'{quote_currency}_strength'] = currency_strength[quote_currency]
            
            # Cross-correlation features
            for other_pair, other_data in price_data_dict.items():
                if other_pair != pair:
                    # Align data by timestamp
                    common_index = price_data.index.intersection(other_data.index)
                    if len(common_index) > 0:
                        correlation = price_data.loc[common_index, 'Close'].corr(other_data.loc[common_index, 'Close'])
                        features[f'corr_{other_pair}'] = correlation
            
            cross_features[pair] = features
        
        return cross_features
    
    def _calculate_currency_strength(self, price_data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
        """
        Calculate currency strength indices
        
        Args:
            price_data_dict: Dictionary with currency pairs as keys and price data as values
            
        Returns:
            Dictionary with currency strength indices
        """
        currency_strength = {}
        
        # Get all unique currencies
        currencies = set()
        for pair in price_data_dict.keys():
            currencies.add(pair[:3])  # Base currency
            currencies.add(pair[3:])   # Quote currency
        
        # Calculate strength for each currency
        for currency in currencies:
            strength_values = []
            
            for pair, price_data in price_data_dict.items():
                base_currency = pair[:3]
                quote_currency = pair[3:]
                
                if base_currency == currency:
                    # Currency is base, use price directly
                    strength_values.append(price_data['Close'])
                elif quote_currency == currency:
                    # Currency is quote, use inverse price
                    strength_values.append(1 / price_data['Close'])
            
            if strength_values:
                # Average strength across all pairs
                currency_strength[currency] = pd.concat(strength_values, axis=1).mean(axis=1)
        
        return currency_strength
    
    def normalize_features(self, features: pd.DataFrame, feature_type: str) -> pd.DataFrame:
        """
        Normalize features using appropriate scaling
        
        Args:
            features: Features to normalize
            feature_type: Type of features for appropriate scaling
            
        Returns:
            Normalized features
        """
        if feature_type not in self.scalers:
            if feature_type in ['price', 'technical']:
                self.scalers[feature_type] = StandardScaler()
            else:
                self.scalers[feature_type] = MinMaxScaler()
        
        # Handle missing values
        features = features.fillna(method='ffill').fillna(0)
        
        # Normalize features
        normalized_features = pd.DataFrame(
            self.scalers[feature_type].fit_transform(features),
            index=features.index,
            columns=features.columns
        )
        
        return normalized_features
    
    def create_sequence_data(self, features: pd.DataFrame, 
                           sequence_length: int = 60) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequence data for LSTM training
        
        Args:
            features: Feature DataFrame
            sequence_length: Length of input sequences
            
        Returns:
            Tuple of (X, y) arrays for LSTM training
        """
        # Remove rows with any NaN values
        features = features.dropna()
        
        if len(features) < sequence_length + 1:
            logger.warning(f"Not enough data for sequence length {sequence_length}")
            return np.array([]), np.array([])
        
        X, y = [], []
        
        for i in range(sequence_length, len(features)):
            X.append(features.iloc[i-sequence_length:i].values)
            y.append(features.iloc[i].values)
        
        return np.array(X), np.array(y)

def main():
    """Main function to demonstrate preprocessing"""
    preprocessor = ForexTextPreprocessor()
    feature_engineer = ForexFeatureEngineer()
    
    # Sample text preprocessing
    sample_text = "EUR/USD rises as ECB hints at rate cuts. The European Central Bank is considering monetary easing."
    
    processed_text = preprocessor.preprocess_text(sample_text)
    currency_mentions = preprocessor.extract_currency_mentions(sample_text)
    sentiment_features = preprocessor.calculate_sentiment_features(sample_text)
    
    print(f"Original text: {sample_text}")
    print(f"Processed text: {processed_text}")
    print(f"Currency mentions: {currency_mentions}")
    print(f"Sentiment features: {sentiment_features}")

if __name__ == "__main__":
    main()
