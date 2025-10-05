# Installation Guide

## Quick Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/forex-sentiment-lstm.git
cd forex-sentiment-lstm
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Install from requirements.txt
pip install -r requirements.txt

# Or install as package
pip install -e .
```

### 4. Download NLTK Data

```bash
python -c "import nltk; nltk.download('punkt_tab')"
```

### 5. Configure API Keys

Edit `config/settings.py` and add your Alpha Vantage API key:

```python
ALPHA_VANTAGE_API_KEY = "YOUR_API_KEY_HERE"
```

### 6. Run Demo

```bash
python demo.py --predict-date 2025-10-04 --pairs EURUSD GBPUSD USDJPY --save-json
```

## Detailed Installation

### System Requirements

- Python 3.8 or higher
- 4GB+ RAM (8GB+ recommended)
- 2GB+ free disk space
- Internet connection for API calls

### Dependencies

The system requires the following major dependencies:

- **PyTorch**: Deep learning framework for LSTM models
- **Transformers**: For FinBERT sentiment analysis
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Requests**: HTTP library for API calls
- **NLTK**: Natural language processing
- **scikit-learn**: Machine learning utilities
- **yfinance**: Financial data collection
- **Alpha Vantage**: Financial news API

### API Setup

#### Alpha Vantage API

1. Sign up at [Alpha Vantage](https://www.alphavantage.co/support/#api-key)
2. Get your free API key (25 requests/day limit)
3. Add the key to `config/settings.py`

```python
ALPHA_VANTAGE_API_KEY = "YOUR_API_KEY_HERE"
```

**Note**: Free tier has 25 requests/day limit. For production use, consider upgrading to a premium plan.

### Troubleshooting

#### Common Issues

1. **CUDA/PyTorch Issues**
   ```bash
   # Install CPU-only version if CUDA issues
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   ```

2. **Memory Issues**
   ```bash
   # Reduce batch size in config/settings.py
   MODEL_CONFIG['batch_size'] = 16
   ```

3. **API Rate Limits**
   - Use fallback predictions when rate limit exceeded
   - Consider upgrading API plan for production

4. **NLTK Data Missing**
   ```bash
   python -c "import nltk; nltk.download('punkt_tab')"
   ```

#### Performance Optimization

1. **GPU Acceleration**
   - Install CUDA-compatible PyTorch
   - Set `device = 'cuda'` in model configuration

2. **Memory Optimization**
   - Reduce `batch_size` in settings
   - Use `sequence_length = 30` instead of 60
   - Enable gradient checkpointing

3. **API Optimization**
   - Cache API responses
   - Use batch API calls when available
   - Implement request queuing

### Development Setup

For development and contribution:

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Format code
black .

# Lint code
flake8 .

# Type checking
mypy .
```

### Docker Installation

```bash
# Build Docker image
docker build -t forex-sentiment-lstm .

# Run container
docker run -p 8000:8000 forex-sentiment-lstm
```

### Production Deployment

1. **Environment Variables**
   ```bash
   export ALPHA_VANTAGE_API_KEY="your_key_here"
   export PYTHONPATH="/path/to/project:$PYTHONPATH"
   ```

2. **Process Management**
   ```bash
   # Using systemd (Linux)
   sudo systemctl enable forex-sentiment-lstm
   sudo systemctl start forex-sentiment-lstm
   ```

3. **Monitoring**
   - Set up log monitoring
   - Monitor API usage
   - Track prediction accuracy

### Support

For issues and questions:
- Check the [FAQ](README.md#faq)
- Open an issue on GitHub
- Contact the development team

---

**Note**: This is the LSTM sentiment analysis component. For complete forex analysis, integrate with the HMM technical analysis component.
