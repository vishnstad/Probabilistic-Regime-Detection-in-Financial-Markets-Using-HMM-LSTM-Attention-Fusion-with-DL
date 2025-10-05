"""
Multi-currency forex data collection module
"""

import os
import json
import pandas as pd
import numpy as np
import requests
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import time
import logging
from alpha_vantage.timeseries import TimeSeries
# from alpha_vantage.news import NewsFeed  # Commented out as it may not be available
from bs4 import BeautifulSoup
import re

from config.settings import (
    CURRENCY_PAIRS, ALPHA_VANTAGE_API_KEY, NEWS_API_KEY,
    TIMEFRAMES, TRADING_SESSIONS, ECONOMIC_EVENTS, DATA_PATHS,
    FMP_API_KEY
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ForexDataCollector:
    """Collects comprehensive forex data from multiple sources"""
    
    def __init__(self):
        self.alpha_vantage = TimeSeries(key=ALPHA_VANTAGE_API_KEY)
        # self.news_feed = NewsFeed(key=ALPHA_VANTAGE_API_KEY)  # Commented out
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
    def collect_price_data(self, currency_pairs: List[str], 
                          timeframe: str = '1D', 
                          lookback_days: int = 365) -> Dict[str, pd.DataFrame]:
        """
        Collect OHLCV data for currency pairs
        
        Args:
            currency_pairs: List of currency pairs to collect
            timeframe: Data timeframe (1H, 4H, 1D)
            lookback_days: Number of days to look back
            
        Returns:
            Dictionary with currency pairs as keys and DataFrames as values
        """
        from config.settings import NEWS_ONLY
        price_data = {}
        end_date = datetime.now()
        start_date = end_date - timedelta(days=lookback_days)
        
        if NEWS_ONLY:
            # Skip OHLC entirely in news-only mode
            return price_data

        for pair in currency_pairs:
            try:
                logger.info(f"Collecting price data for {pair}")
                
                # Convert forex pair to yfinance format
                if pair in ['XAUUSD', 'XAGUSD']:
                    ticker = f"{pair}=X"
                else:
                    ticker = f"{pair}=X"
                
                # Download data using yfinance
                # Map timeframe to yfinance interval
                interval_map = {'1H': '60m', '4H': '4h', '1D': '1d'}
                yf_interval = interval_map.get(timeframe, '1d')
                data = yf.download(
                    ticker,
                    start=start_date,
                    end=end_date,
                    interval=yf_interval,
                    progress=False,
                    group_by='column',
                    auto_adjust=False
                )
                
                if not data.empty:
                    # Clean and format data
                    # yfinance may return either 5 cols (auto_adjust=True) or 6 cols (with Adj Close)
                    if len(data.columns) == 6:
                        data.columns = ['Open', 'High', 'Low', 'Close', 'Adj_Close', 'Volume']
                        data = data.drop('Adj_Close', axis=1)
                    elif len(data.columns) == 5:
                        data.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                    data.index.name = 'timestamp'
                    
                    # Add technical indicators
                    data = self._add_technical_indicators(data)
                    
                    price_data[pair] = data
                    logger.info(f"Successfully collected {len(data)} records for {pair}")
                else:
                    logger.warning(f"No data found for {pair}")
                    
                # Rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error collecting data for {pair}: {str(e)}")
                continue
                
        return price_data
    
    def collect_news_data(self, currency_pairs: List[str], 
                         lookback_days: int = 30) -> Dict[str, List[Dict]]:
        """
        Collect financial news data
        
        Args:
            currency_pairs: List of currency pairs to collect news for
            lookback_days: Number of days to look back
            
        Returns:
            Dictionary with currency pairs as keys and news lists as values
        """
        news_data = {}
        
        for pair in currency_pairs:
            try:
                logger.info(f"Collecting news data for {pair}")
                
                # FMP Forex/general news (current endpoints)
                fmp_news = self._collect_fmp_news(pair, lookback_days)
                
                # Alpha Vantage NEWS_SENTIMENT fallback (if available)
                av_news = self._collect_alpha_vantage_news(pair, lookback_days)
                
                # Aggregate
                all_news = []
                all_news.extend(fmp_news)
                all_news.extend(av_news)
                
                # Store news data for this currency pair
                news_data[pair] = all_news
                
                # Rate limiting
                time.sleep(1)
                
            except Exception as e:
                logger.error(f"Error collecting news for {pair}: {str(e)}")
                news_data[pair] = []
                continue
            
        return news_data
    
    def collect_economic_events(self, lookback_days: int = 30) -> pd.DataFrame:
        """
        Collect economic calendar events
        
        Args:
            lookback_days: Number of days to look back
            
        Returns:
            DataFrame with economic events
        """
        # Rapid/econ events disabled as requested; return empty DataFrame
        return pd.DataFrame()
    
    def _add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to price data"""
        try:
            import ta
            
            # Price-based indicators
            data['RSI'] = ta.momentum.RSIIndicator(data['Close']).rsi()
            data['MACD'] = ta.trend.MACD(data['Close']).macd()
            data['MACD_signal'] = ta.trend.MACD(data['Close']).macd_signal()
            data['MACD_histogram'] = ta.trend.MACD(data['Close']).macd_diff()
            
            # Trend indicators
            data['ADX'] = ta.trend.ADXIndicator(data['High'], data['Low'], data['Close']).adx()
            data['EMA_20'] = ta.trend.EMAIndicator(data['Close'], window=20).ema_indicator()
            data['EMA_50'] = ta.trend.EMAIndicator(data['Close'], window=50).ema_indicator()
            
            # Volatility indicators
            data['ATR'] = ta.volatility.AverageTrueRange(data['High'], data['Low'], data['Close']).average_true_range()
            data['BB_upper'] = ta.volatility.BollingerBands(data['Close']).bollinger_hband()
            data['BB_lower'] = ta.volatility.BollingerBands(data['Close']).bollinger_lband()
            data['BB_middle'] = ta.volatility.BollingerBands(data['Close']).bollinger_mavg()
            
            # Volume indicators
            data['OBV'] = ta.volume.OnBalanceVolumeIndicator(data['Close'], data['Volume']).on_balance_volume()
            
            # Additional custom indicators
            data['Price_Change'] = data['Close'].pct_change()
            data['Volatility'] = data['Price_Change'].rolling(window=20).std()
            data['Volume_SMA'] = data['Volume'].rolling(window=20).mean()
            
        except ImportError:
            logger.warning("TA library not available, skipping technical indicators")
        except Exception as e:
            logger.error(f"Error adding technical indicators: {str(e)}")
        
        return data
    
    def _collect_additional_news(self, currency_pair: str, lookback_days: int) -> List[Dict]:
        """Collect news from additional sources"""
        additional_news = []
        
        try:
            # Sample additional news sources
            news_sources = [
                'https://www.forexfactory.com/',
                'https://www.investing.com/news/',
                'https://www.bloomberg.com/markets/currencies'
            ]
            
            # This is a placeholder - in practice, you'd implement web scraping
            # or use APIs from these sources
            
        except Exception as e:
            logger.error(f"Error collecting additional news: {str(e)}")
        
        return additional_news

    def _collect_fmp_news(self, currency_pair: str, lookback_days: int) -> List[Dict]:
        """Collect forex-related news from Financial Modeling Prep (FMP)."""
        if not FMP_API_KEY:
            return []
        try:
            # Use FMP stock_news endpoint with tickers heuristic
            base = currency_pair[:3]
            quote = currency_pair[3:]
            end_date = datetime.utcnow()
            start_date = end_date - timedelta(days=lookback_days)
            collected: List[Dict] = []

            url = "https://financialmodelingprep.com/api/v3/stock_news"
            # Try multiple queries: base currency, quote, and generic 'FOREX'
            queries = [base, quote, f"{base}{quote}", "FOREX"]
            for q in queries:
                params = {
                    'tickers': q,
                    'limit': 50,
                    'apikey': FMP_API_KEY
                }
                r = self.session.get(url, params=params, timeout=30)
                if r.status_code != 200:
                    logger.warning(f"FMP news request failed: {r.status_code} {r.text[:120]}")
                    continue
                data = r.json()
                if not isinstance(data, list):
                    continue
                for item in data:
                    published = item.get('publishedDate') or item.get('date')
                    try:
                        ts = pd.to_datetime(published)
                    except Exception:
                        ts = None
                    if ts is None:
                        continue
                    if ts < start_date or ts > end_date:
                        continue
                    title = item.get('title') or ''
                    text = item.get('text') or item.get('content') or ''
                    joined = f"{title} {text}".upper()
                    if any(tok in joined for tok in [base, quote, currency_pair]):
                        collected.append({
                            'timestamp': ts.strftime('%Y-%m-%d %H:%M:%S'),
                            'title': title,
                            'summary': item.get('summary') or text[:280],
                            'source': item.get('site') or item.get('source') or 'FMP',
                            'url': item.get('url') or item.get('link'),
                            'currency_pair': currency_pair
                        })
            # Normalize
            for c in collected:
                if c['timestamp']:
                    try:
                        c['timestamp'] = pd.to_datetime(c['timestamp']).strftime('%Y-%m-%d %H:%M:%S')
                    except Exception:
                        pass
            return collected
        except Exception as e:
            logger.error(f"Error collecting FMP news: {str(e)}")
            return []

    def _collect_alpha_vantage_news(self, currency_pair: str, lookback_days: int) -> List[Dict]:
        """Collect news from Alpha Vantage NEWS_SENTIMENT for FX pairs."""
        if not ALPHA_VANTAGE_API_KEY:
            return []
        
        # Map currency pairs to related stock indices/companies for news collection
        forex_to_stocks = {
            'EURUSD': 'EUR',  # Try EUR first, fallback to major European stocks
            'GBPUSD': 'GBP',  # Try GBP first, fallback to UK stocks
            'USDJPY': 'JPY',  # Try JPY first, fallback to Japanese stocks
            'USDCHF': 'CHF',  # Try CHF first, fallback to Swiss stocks
            'AUDUSD': 'AUD',  # Try AUD first, fallback to Australian stocks
            'USDCAD': 'CAD',  # Try CAD first, fallback to Canadian stocks
            'XAUUSD': 'GLD',  # Gold ETF
            'XAGUSD': 'SLV'   # Silver ETF
        }
        
        # Fallback to major stocks if currency symbols don't work
        forex_fallbacks = {
            'EURUSD': ['AAPL', 'MSFT', 'GOOGL'],  # Major US tech companies
            'GBPUSD': ['AAPL', 'MSFT', 'GOOGL'],  # Major US tech companies
            'USDJPY': ['AAPL', 'MSFT', 'GOOGL'],  # Major US tech companies
            'USDCHF': ['AAPL', 'MSFT', 'GOOGL'],  # Major US tech companies
            'AUDUSD': ['AAPL', 'MSFT', 'GOOGL'],  # Major US tech companies
            'USDCAD': ['AAPL', 'MSFT', 'GOOGL'],  # Major US tech companies
            'XAUUSD': ['GLD', 'GDX', 'NEM'],      # Gold-related stocks
            'XAGUSD': ['SLV', 'PAAS', 'CDE']      # Silver-related stocks
        }
        
        try:
            # First try with currency symbol
            tickers_to_try = [forex_to_stocks.get(currency_pair, 'AAPL')]
            # Add fallback tickers
            tickers_to_try.extend(forex_fallbacks.get(currency_pair, ['AAPL']))
            
            all_items = []
            
            for ticker in tickers_to_try[:2]:  # Try first 2 tickers only
                try:
                    url = "https://www.alphavantage.co/query"
                    params = {
                        'function': 'NEWS_SENTIMENT',
                        'tickers': ticker,
                        'sort': 'LATEST',
                        'limit': 50,  # Reduced limit per ticker
                        'apikey': ALPHA_VANTAGE_API_KEY
                    }
                    
                    r = self.session.get(url, params=params, timeout=30)
                    if r.status_code != 200:
                        logger.warning(f"Alpha Vantage news request failed for {ticker}: {r.status_code}")
                        continue
                        
                    data = r.json()
                    feed = data.get('feed', [])
                    
                    if not feed:
                        continue
                        
                    logger.info(f"Alpha Vantage returned {len(feed)} news items for {ticker} (used for {currency_pair})")
                    
                    for item in feed:
                        ts = item.get('time_published')
                        try:
                            ts_parsed = pd.to_datetime(ts)
                        except Exception:
                            continue
                            
                        # Filter for recent news within lookback period
                        if ts_parsed < datetime.now() - timedelta(days=lookback_days):
                            continue
                            
                        title = item.get('title', '')
                        summary = item.get('summary', '')
                        url_link = item.get('url')
                        
                        # Extract sentiment information
                        sentiment_score = item.get('overall_sentiment_score', 0.0)
                        sentiment_label = item.get('overall_sentiment_label', 'neutral')
                        
                        all_items.append({
                            'timestamp': ts_parsed.strftime('%Y-%m-%d %H:%M:%S'),
                            'title': title,
                            'summary': summary,
                            'source': item.get('source') or 'AlphaVantage',
                            'url': url_link,
                            'currency_pair': currency_pair,
                            'sentiment_score': float(sentiment_score),
                            'sentiment_label': sentiment_label,
                            'original_ticker': ticker
                        })
                    
                    # If we got items from this ticker, we can stop trying others
                    if all_items:
                        break
                        
                except Exception as e:
                    logger.warning(f"Error collecting news for ticker {ticker}: {str(e)}")
                    continue
            
            return all_items
            
        except Exception as e:
            logger.error(f"Error collecting Alpha Vantage news: {str(e)}")
            return []
    
    def _create_sample_news(self, currency_pair: str, lookback_days: int) -> List[Dict]:
        """Create sample news data for demonstration"""
        sample_news = []
        
        # Create sample news for the past few days
        for i in range(min(lookback_days, 7)):  # Limit to 7 days for demo
            date = datetime.now() - timedelta(days=i)
            
            # Create sample news articles
            articles = [
                {
                    'timestamp': date.strftime('%Y-%m-%d %H:%M:%S'),
                    'title': f'{currency_pair} Market Analysis - {date.strftime("%Y-%m-%d")}',
                    'summary': f'Market analysis for {currency_pair} shows mixed signals with moderate volatility.',
                    'source': 'Financial News',
                    'url': f'https://example.com/news/{currency_pair}_{date.strftime("%Y%m%d")}',
                    'currency_pair': currency_pair,
                    'sentiment_score': 0.1,  # Slightly positive
                    'sentiment_label': 'positive'
                },
                {
                    'timestamp': (date + timedelta(hours=6)).strftime('%Y-%m-%d %H:%M:%S'),
                    'title': f'Economic Indicators Impact {currency_pair}',
                    'summary': f'Economic indicators suggest cautious outlook for {currency_pair} trading.',
                    'source': 'Economic Times',
                    'url': f'https://example.com/economics/{currency_pair}_{date.strftime("%Y%m%d")}',
                    'currency_pair': currency_pair,
                    'sentiment_score': -0.2,  # Slightly negative
                    'sentiment_label': 'negative'
                }
            ]
            
            sample_news.extend(articles)
        
        return sample_news
    
    def save_data(self, data: Dict, data_type: str, currency_pair: str = None):
        """Save collected data to files"""
        try:
            os.makedirs(DATA_PATHS['raw_data'], exist_ok=True)
            
            if currency_pair:
                filename = f"{data_type}_{currency_pair}_{datetime.now().strftime('%Y%m%d')}.json"
            else:
                filename = f"{data_type}_{datetime.now().strftime('%Y%m%d')}.json"
            
            filepath = os.path.join(DATA_PATHS['raw_data'], filename)
            
            if isinstance(data, pd.DataFrame):
                data.to_json(filepath, orient='records', date_format='iso')
            else:
                with open(filepath, 'w') as f:
                    json.dump(data, f, indent=2, default=str)
            
            logger.info(f"Data saved to {filepath}")
            
            # Save demo sample for news data
            if data_type == 'news' and data:
                self._save_demo_sample(data)
            
        except Exception as e:
            logger.error(f"Error saving data: {str(e)}")
    
    def _save_demo_sample(self, news_data: Dict):
        """Save a sample of collected news for demonstration"""
        try:
            sample_items = []
            for pair, news_list in news_data.items():
                if news_list:
                    # Take first 3 news items from each pair
                    sample_items.extend(news_list[:3])
            
            if sample_items:
                demo_content = f"""FOREX NEWS SAMPLE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
=====================================

Total sample items: {len(sample_items)}

"""
                for i, item in enumerate(sample_items[:10], 1):  # Show first 10 items
                    demo_content += f"""
Item {i}:
Currency: {item.get('currency_pair', 'N/A')}
Timestamp: {item.get('timestamp', 'N/A')}
Title: {item.get('title', 'N/A')[:100]}...
Source: {item.get('source', 'N/A')}
Sentiment Score: {item.get('sentiment_score', 'N/A')}
Sentiment Label: {item.get('sentiment_label', 'N/A')}
---
"""
                
                os.makedirs('data', exist_ok=True)
                with open('data/demo_sample.txt', 'w', encoding='utf-8') as f:
                    f.write(demo_content)
                
                logger.info(f"Demo sample saved to data/demo_sample.txt with {len(sample_items)} items")
                
        except Exception as e:
            logger.error(f"Error saving demo sample: {str(e)}")
    
    def load_data(self, data_type: str, currency_pair: str = None, 
                  date: str = None) -> Optional[Dict]:
        """Load previously saved data"""
        try:
            if date is None:
                date = datetime.now().strftime('%Y%m%d')
            
            if currency_pair:
                filename = f"{data_type}_{currency_pair}_{date}.json"
            else:
                filename = f"{data_type}_{date}.json"
            
            filepath = os.path.join(DATA_PATHS['raw_data'], filename)
            
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    data = json.load(f)
                logger.info(f"Data loaded from {filepath}")
                return data
            else:
                logger.warning(f"Data file not found: {filepath}")
                return None
                
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            return None

def main():
    """Main function to collect all forex data"""
    collector = ForexDataCollector()
    
    # Collect price data for all currency pairs
    logger.info("Starting data collection...")
    
    # Collect 1D data for all pairs
    price_data_1d = collector.collect_price_data(
        CURRENCY_PAIRS['all_pairs'], 
        timeframe='1D', 
        lookback_days=365
    )
    
    # Collect 4H data for major pairs
    price_data_4h = collector.collect_price_data(
        CURRENCY_PAIRS['major_pairs'], 
        timeframe='4H', 
        lookback_days=90
    )
    
    # Collect 1H data for major pairs
    price_data_1h = collector.collect_price_data(
        CURRENCY_PAIRS['major_pairs'], 
        timeframe='1H', 
        lookback_days=30
    )
    
    # Collect news data
    news_data = collector.collect_news_data(
        CURRENCY_PAIRS['all_pairs'], 
        lookback_days=30
    )
    
    # Collect economic events
    economic_events = collector.collect_economic_events(lookback_days=30)
    
    # Save all data
    collector.save_data(price_data_1d, 'price_1d')
    collector.save_data(price_data_4h, 'price_4h')
    collector.save_data(price_data_1h, 'price_1h')
    collector.save_data(news_data, 'news')
    collector.save_data(economic_events, 'economic_events')
    
    logger.info("Data collection completed!")

if __name__ == "__main__":
    main()
