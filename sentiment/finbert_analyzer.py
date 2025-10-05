"""
FinBERT-based sentiment analysis for financial news
"""

import torch
import pandas as pd
import numpy as np
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    pipeline, BertTokenizer, BertForSequenceClassification
)
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
import json
import os

from config.settings import SENTIMENT_CONFIG, DATA_PATHS, CURRENCY_PAIRS

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinBERTSentimentAnalyzer:
    """FinBERT-based sentiment analysis for financial news"""
    
    def __init__(self, model_name: str = None):
        """
        Initialize FinBERT sentiment analyzer
        
        Args:
            model_name: Name of the FinBERT model to use
        """
        self.model_name = model_name or SENTIMENT_CONFIG['finbert_model']
        self.max_length = SENTIMENT_CONFIG['max_length']
        self.batch_size = SENTIMENT_CONFIG['batch_size']
        self.confidence_threshold = SENTIMENT_CONFIG['confidence_threshold']
        
        # Initialize model and tokenizer
        self._load_model()
        
        # Sentiment labels mapping
        self.sentiment_labels = {
            0: 'negative',
            1: 'neutral', 
            2: 'positive'
        }
        
        # Currency-specific sentiment weights
        self.currency_weights = self._initialize_currency_weights()
    
    def _load_model(self):
        """Load FinBERT model and tokenizer"""
        try:
            logger.info(f"Loading FinBERT model: {self.model_name}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            
            # Create sentiment analysis pipeline
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                return_all_scores=True,
                device=0 if torch.cuda.is_available() else -1
            )
            
            logger.info("FinBERT model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading FinBERT model: {str(e)}")
            # Fallback to basic sentiment analysis
            self._load_fallback_model()
    
    def _load_fallback_model(self):
        """Load fallback sentiment analysis model"""
        try:
            logger.info("Loading fallback sentiment model")
            
            # Use a general BERT model as fallback
            self.model_name = "bert-base-uncased"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                "nlptown/bert-base-multilingual-uncased-sentiment"
            )
            
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                return_all_scores=True,
                device=0 if torch.cuda.is_available() else -1
            )
            
            logger.info("Fallback model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading fallback model: {str(e)}")
            raise
    
    def _initialize_currency_weights(self) -> Dict[str, float]:
        """Initialize currency-specific sentiment weights"""
        return {
            'EUR': 1.0, 'USD': 1.0, 'GBP': 1.0, 'JPY': 1.0,
            'AUD': 1.0, 'CAD': 1.0, 'CHF': 1.0, 'XAU': 1.2,
            'XAG': 1.1
        }
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of a single text
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores and confidence
        """
        if not text or pd.isna(text):
            return {
                'sentiment_score': 0.0,
                'sentiment_label': 'neutral',
                'confidence': 0.0,
                'negative_score': 0.33,
                'neutral_score': 0.34,
                'positive_score': 0.33
            }
        
        try:
            # Truncate text if too long
            if len(text) > self.max_length:
                text = text[:self.max_length]
            
            # Get sentiment scores
            results = self.sentiment_pipeline(text)
            
            # Extract scores
            scores = {}
            for result in results[0]:
                scores[result['label'].lower()] = result['score']
            
            # Map to our sentiment labels
            negative_score = scores.get('negative', 0.0)
            neutral_score = scores.get('neutral', 0.0)
            positive_score = scores.get('positive', 0.0)
            
            # Calculate overall sentiment score (-1 to 1)
            sentiment_score = positive_score - negative_score
            
            # Determine sentiment label
            if sentiment_score > 0.1:
                sentiment_label = 'positive'
            elif sentiment_score < -0.1:
                sentiment_label = 'negative'
            else:
                sentiment_label = 'neutral'
            
            # Calculate confidence
            confidence = max(negative_score, neutral_score, positive_score)
            
            return {
                'sentiment_score': sentiment_score,
                'sentiment_label': sentiment_label,
                'confidence': confidence,
                'negative_score': negative_score,
                'neutral_score': neutral_score,
                'positive_score': positive_score
            }
            
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {str(e)}")
            return {
                'sentiment_score': 0.0,
                'sentiment_label': 'neutral',
                'confidence': 0.0,
                'negative_score': 0.33,
                'neutral_score': 0.34,
                'positive_score': 0.33
            }
    
    def analyze_batch_sentiment(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Analyze sentiment for a batch of texts
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List of sentiment analysis results
        """
        results = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            
            try:
                # Analyze batch
                batch_results = self.sentiment_pipeline(batch_texts)
                
                for result in batch_results:
                    # Extract scores
                    scores = {}
                    for score_dict in result:
                        scores[score_dict['label'].lower()] = score_dict['score']
                    
                    # Map to our sentiment labels
                    negative_score = scores.get('negative', 0.0)
                    neutral_score = scores.get('neutral', 0.0)
                    positive_score = scores.get('positive', 0.0)
                    
                    # Calculate overall sentiment score
                    sentiment_score = positive_score - negative_score
                    
                    # Determine sentiment label
                    if sentiment_score > 0.1:
                        sentiment_label = 'positive'
                    elif sentiment_score < -0.1:
                        sentiment_label = 'negative'
                    else:
                        sentiment_label = 'neutral'
                    
                    # Calculate confidence
                    confidence = max(negative_score, neutral_score, positive_score)
                    
                    results.append({
                        'sentiment_score': sentiment_score,
                        'sentiment_label': sentiment_label,
                        'confidence': confidence,
                        'negative_score': negative_score,
                        'neutral_score': neutral_score,
                        'positive_score': positive_score
                    })
                    
            except Exception as e:
                logger.error(f"Error analyzing batch sentiment: {str(e)}")
                # Add neutral sentiment for failed batch
                for _ in batch_texts:
                    results.append({
                        'sentiment_score': 0.0,
                        'sentiment_label': 'neutral',
                        'confidence': 0.0,
                        'negative_score': 0.33,
                        'neutral_score': 0.34,
                        'positive_score': 0.33
                    })
        
        return results
    
    def analyze_currency_sentiment(self, news_data: pd.DataFrame, 
                                 currency_pair: str) -> pd.DataFrame:
        """
        Analyze sentiment for currency-specific news
        
        Args:
            news_data: DataFrame with news data
            currency_pair: Currency pair to analyze
            
        Returns:
            DataFrame with sentiment analysis results
        """
        logger.info(f"Analyzing sentiment for {currency_pair}")
        
        # Filter news relevant to currency pair
        relevant_news = self._filter_currency_news(news_data, currency_pair)
        
        if relevant_news.empty:
            logger.warning(f"No relevant news found for {currency_pair}")
            return pd.DataFrame()
        
        # Analyze sentiment
        texts = relevant_news['text'].tolist()
        sentiment_results = self.analyze_batch_sentiment(texts)
        
        # Add sentiment results to dataframe
        sentiment_df = pd.DataFrame(sentiment_results)
        sentiment_df.index = relevant_news.index
        
        # Combine with original data
        result_df = pd.concat([relevant_news, sentiment_df], axis=1)
        
        # Apply currency-specific weights
        result_df = self._apply_currency_weights(result_df, currency_pair)
        
        return result_df
    
    def _filter_currency_news(self, news_data: pd.DataFrame, 
                            currency_pair: str) -> pd.DataFrame:
        """
        Filter news relevant to specific currency pair
        
        Args:
            news_data: DataFrame with news data
            currency_pair: Currency pair to filter for
            
        Returns:
            Filtered DataFrame
        """
        base_currency = currency_pair[:3]
        quote_currency = currency_pair[3:]
        
        # Create filter conditions
        conditions = []
        
        # Filter by currency pair column if exists
        if 'currency_pair' in news_data.columns:
            conditions.append(news_data['currency_pair'] == currency_pair)
        
        # Filter by text content
        if 'text' in news_data.columns:
            text_conditions = []
            
            # Check for currency mentions in text
            for currency in [base_currency, quote_currency]:
                if currency in self.currency_weights:
                    currency_keywords = self._get_currency_keywords(currency)
                    for keyword in currency_keywords:
                        text_conditions.append(
                            news_data['text'].str.contains(keyword, case=False, na=False)
                        )
            
            if text_conditions:
                conditions.append(pd.concat(text_conditions, axis=1).any(axis=1))
        
        # Apply filters
        if conditions:
            filtered_data = news_data[pd.concat(conditions, axis=1).any(axis=1)]
        else:
            filtered_data = news_data
        
        return filtered_data
    
    def _get_currency_keywords(self, currency: str) -> List[str]:
        """Get keywords for a specific currency"""
        currency_keywords = {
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
        
        return currency_keywords.get(currency, [currency.lower()])
    
    def _apply_currency_weights(self, sentiment_df: pd.DataFrame, 
                               currency_pair: str) -> pd.DataFrame:
        """
        Apply currency-specific weights to sentiment scores
        
        Args:
            sentiment_df: DataFrame with sentiment scores
            currency_pair: Currency pair
            
        Returns:
            DataFrame with weighted sentiment scores
        """
        base_currency = currency_pair[:3]
        quote_currency = currency_pair[3:]
        
        # Get weights
        base_weight = self.currency_weights.get(base_currency, 1.0)
        quote_weight = self.currency_weights.get(quote_currency, 1.0)
        
        # Apply weights
        weight_factor = (base_weight + quote_weight) / 2
        
        # Ensure we're working with Series, not DataFrame
        sentiment_score_series = sentiment_df['sentiment_score'] if 'sentiment_score' in sentiment_df.columns else pd.Series([0.0] * len(sentiment_df))
        confidence_series = sentiment_df['confidence'] if 'confidence' in sentiment_df.columns else pd.Series([0.5] * len(sentiment_df))
        
        sentiment_df['weighted_sentiment_score'] = sentiment_score_series * weight_factor
        sentiment_df['weighted_confidence'] = confidence_series * weight_factor
        
        return sentiment_df
    
    def aggregate_sentiment_by_timeframe(self, sentiment_data: pd.DataFrame, 
                                       timeframe: str = '1H') -> pd.DataFrame:
        """
        Aggregate sentiment data by timeframe
        
        Args:
            sentiment_data: DataFrame with sentiment data
            timeframe: Timeframe for aggregation ('1H', '4H', '1D')
            
        Returns:
            Aggregated sentiment DataFrame
        """
        if sentiment_data.empty:
            return pd.DataFrame()
        
        # Ensure timestamp column exists
        if 'timestamp' not in sentiment_data.columns:
            logger.error("Timestamp column not found in sentiment data")
            return pd.DataFrame()
        
        # Set timestamp as index
        sentiment_data = sentiment_data.set_index('timestamp')
        
        # Aggregate by timeframe
        aggregated = sentiment_data.groupby(pd.Grouper(freq=timeframe)).agg({
            'sentiment_score': ['mean', 'std', 'count'],
            'confidence': ['mean', 'max'],
            'weighted_sentiment_score': ['mean', 'std'],
            'weighted_confidence': ['mean', 'max']
        })
        
        # Flatten column names
        aggregated.columns = ['_'.join(col).strip() for col in aggregated.columns]
        
        # Calculate additional metrics
        aggregated['sentiment_volatility'] = aggregated['sentiment_score_std']
        aggregated['news_intensity'] = aggregated['sentiment_score_count']
        aggregated['sentiment_trend'] = aggregated['sentiment_score_mean'].diff()
        
        return aggregated
    
    def save_sentiment_data(self, sentiment_data: pd.DataFrame, 
                          currency_pair: str, timeframe: str = '1H'):
        """
        Save sentiment data to file
        
        Args:
            sentiment_data: DataFrame with sentiment data
            currency_pair: Currency pair
            timeframe: Timeframe
        """
        try:
            os.makedirs(DATA_PATHS['sentiment_data'], exist_ok=True)
            
            filename = f"sentiment_{currency_pair}_{timeframe}_{datetime.now().strftime('%Y%m%d')}.json"
            filepath = os.path.join(DATA_PATHS['sentiment_data'], filename)
            
            sentiment_data.to_json(filepath, orient='records', date_format='iso')
            logger.info(f"Sentiment data saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving sentiment data: {str(e)}")
    
    def load_sentiment_data(self, currency_pair: str, timeframe: str = '1H', 
                          date: str = None) -> Optional[pd.DataFrame]:
        """
        Load previously saved sentiment data
        
        Args:
            currency_pair: Currency pair
            timeframe: Timeframe
            date: Date string (YYYYMMDD format)
            
        Returns:
            DataFrame with sentiment data or None
        """
        try:
            if date is None:
                date = datetime.now().strftime('%Y%m%d')
            
            filename = f"sentiment_{currency_pair}_{timeframe}_{date}.json"
            filepath = os.path.join(DATA_PATHS['sentiment_data'], filename)
            
            if os.path.exists(filepath):
                sentiment_data = pd.read_json(filepath, orient='records')
                sentiment_data['timestamp'] = pd.to_datetime(sentiment_data['timestamp'])
                logger.info(f"Sentiment data loaded from {filepath}")
                return sentiment_data
            else:
                logger.warning(f"Sentiment data file not found: {filepath}")
                return None
                
        except Exception as e:
            logger.error(f"Error loading sentiment data: {str(e)}")
            return None

def main():
    """Main function to demonstrate sentiment analysis"""
    analyzer = FinBERTSentimentAnalyzer()
    
    # Sample financial news
    sample_news = [
        "EUR/USD rises as ECB hints at rate cuts. The European Central Bank is considering monetary easing.",
        "USD/JPY falls on weak economic data. The Federal Reserve may delay interest rate increases.",
        "Gold prices surge as investors seek safe haven assets amid market uncertainty."
    ]
    
    # Analyze sentiment
    for i, text in enumerate(sample_news):
        result = analyzer.analyze_sentiment(text)
        print(f"\nNews {i+1}: {text}")
        print(f"Sentiment: {result['sentiment_label']} (Score: {result['sentiment_score']:.3f})")
        print(f"Confidence: {result['confidence']:.3f}")

if __name__ == "__main__":
    main()
