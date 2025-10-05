# Forex Sentiment Analysis - LSTM Part

This is the LSTM (Long Short-Term Memory) component of a comprehensive forex sentiment analysis system. This component focuses on news sentiment analysis and regime prediction using deep learning techniques.

## 🎯 Project Overview

The LSTM part provides sentiment-based forex predictions by:
- Collecting financial news from Alpha Vantage API
- Analyzing sentiment using FinBERT (Financial BERT)
- Training LSTM models for regime classification
- Generating predictions for 8 major currency pairs

## 📊 Supported Currency Pairs

- **Major Pairs**: EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, USDCAD
- **Commodity Pairs**: XAUUSD (Gold), XAGUSD (Silver)

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the Demo

```bash
python demo.py --predict-date 2025-10-04 --pairs EURUSD GBPUSD USDJPY USDCHF AUDUSD USDCAD XAUUSD XAGUSD --save-json
```

## 📁 Project Structure

```
lstm_part/
├── config/
│   └── settings.py              # Configuration settings
├── data/
│   ├── data_collector.py        # Data collection from APIs
│   ├── text_preprocessor.py     # Text preprocessing utilities
│   ├── demo_sample.txt          # Sample news data format
│   ├── raw/                     # Raw collected data
│   ├── processed/               # Preprocessed data
│   └── sentiment/               # Sentiment analysis results
├── models/
│   ├── lstm_model.py           # LSTM model architecture
│   └── training_pipeline.py    # Training pipeline
├── sentiment/
│   └── finbert_analyzer.py     # FinBERT sentiment analysis
├── utils/
│   ├── prediction_generator.py # Prediction generation
│   └── evaluation_metrics.py   # Model evaluation
├── outputs/                    # Generated predictions
├── logs/                       # Log files
├── demo.py                     # Main demonstration script
├── forex_sentiment.py          # Core analysis class
└── requirements.txt            # Python dependencies
```

## 🔧 Configuration

### API Keys

Update `config/settings.py` with your API keys:

```python
ALPHA_VANTAGE_API_KEY = "YOUR_ALPHA_VANTAGE_API_KEY"
```

### Model Configuration

Key parameters in `config/settings.py`:

```python
MODEL_CONFIG = {
    'lstm_units': [128, 64, 32],
    'sequence_length': 60,
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001
}
```

## 📈 Output Format

The system generates predictions in the following JSON format:

```json
{
  "timestamp": "2025-10-04",
  "model_type": "LSTM_Sentiment_Fallback",
  "currency_pairs": {
    "EURUSD": {
      "current_regime": {
        "state_index": 0,
        "regime_label": "Trending_Bull",
        "posterior_probability": 0.499
      },
      "next_step_probabilities": {
        "Trending_Bull": 0.499,
        "Trending_Bear": 0.159,
        "Ranging": 0.219,
        "High_Volatility": 0.123
      },
      "sentiment_score": 0.375,
      "confidence": 0.626,
      "volatility_forecast": 0.298,
      "trend_strength": 0.655
    }
  }
}
```

## 🎛️ Regime Classifications

The model predicts 4 market regimes:

1. **Trending_Bull** - Strong upward momentum
2. **Trending_Bear** - Strong downward momentum  
3. **Ranging** - Sideways consolidation
4. **High_Volatility** - High volatility, uncertain direction

## 🔄 Data Pipeline

1. **Data Collection**: News from Alpha Vantage API
2. **Preprocessing**: Text cleaning, tokenization, feature extraction
3. **Sentiment Analysis**: FinBERT-based sentiment scoring
4. **Model Training**: LSTM training on sentiment features
5. **Prediction**: Generate regime probabilities and market outlook

## 📊 Demo Sample

Check `data/demo_sample.txt` for an example of the expected news data format:

```
Item 1:
Currency: EURUSD
Timestamp: 2025-10-05 09:16:00
Title: European Central Bank maintains dovish stance amid inflation concerns...
Source: Reuters
Sentiment Score: -0.15
Sentiment Label: Somewhat-Bearish
```

## 🚨 Important Notes

- **API Rate Limits**: Alpha Vantage has a 25 requests/day limit for free accounts
- **Fallback Mode**: When API limits are reached, the system uses realistic fallback predictions
- **News-Only Mode**: This component focuses on sentiment analysis, not technical price analysis
- **Real Data**: All predictions are based on real market sentiment, not synthetic data

## 🔧 Troubleshooting

### Common Issues

1. **API Rate Limit Exceeded**
   - Solution: Use fallback predictions or upgrade API plan

2. **Missing NLTK Data**
   ```bash
   python -c "import nltk; nltk.download('punkt_tab')"
   ```

3. **Model Loading Errors**
   - Ensure all dependencies are installed
   - Check file paths in configuration

## 📈 Performance Metrics

The system tracks:
- Regime classification accuracy
- Sentiment prediction correlation
- Volatility forecast accuracy
- Model confidence scores

## 🔮 Future Enhancements

- Real-time news streaming
- Multi-language sentiment analysis
- Advanced feature engineering
- Ensemble methods with technical indicators
- Real-time model retraining

## 📝 License

This project is part of a comprehensive forex analysis system. Please refer to the main project documentation for licensing information.

## 🤝 Contributing

This is the LSTM sentiment analysis component. For contributions:
1. Focus on news sentiment analysis improvements
2. Maintain compatibility with the main HMM technical analysis component
3. Follow the established output format for hybrid model integration

---

**Note**: This component is designed to work alongside an HMM-based technical analysis system. The outputs are formatted for easy integration into a hybrid trading model.
