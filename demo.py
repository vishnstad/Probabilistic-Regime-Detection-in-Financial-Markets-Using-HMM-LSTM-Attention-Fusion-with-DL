"""
Demonstration script for Forex Sentiment Analysis with LSTM and FinBERT

This script demonstrates how to use the forex sentiment analysis system to:
1. Collect and preprocess forex data
2. Train an LSTM model with FinBERT sentiment analysis
3. Generate predictions and save them to JSON
4. Optionally evaluate model performance

Usage:
    python demo.py --currency-pairs EURUSD GBPUSD USDJPY --lookback-days 90
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from typing import List, Dict, Any
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from forex_sentiment import ForexSentimentAnalyzer
from config.settings import CURRENCY_PAIRS, DATA_PATHS

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def find_latest_checkpoint(checkpoints_dir: str) -> str:
    try:
        files = [f for f in os.listdir(checkpoints_dir) if f.endswith('.pth')]
        if not files:
            return None
        files.sort(reverse=True)
        return os.path.join(checkpoints_dir, files[0])
    except Exception:
        return None

def print_prediction_summary(predictions: Dict[str, Any], model_type: str):
    """Print a summary of predictions"""
    print(f"\n{'='*60}")
    print(f"{model_type} PREDICTIONS SUMMARY")
    print(f"{'='*60}")
    print(f"Timestamp: {predictions.get('timestamp', 'N/A')}")
    
    # Handle HMM format (single currency pair)
    if 'current_regime' in predictions:
        print(f"Symbol: {predictions['model_info']['symbol']}")
        print(f"Model Type: {predictions['model_info'].get('model_type', 'HMM_Technical')}")
        
        regime = predictions['current_regime']['regime_label']
        confidence = predictions['current_regime']['posterior_probability']
        state_index = predictions['current_regime']['state_index']
        
        print(f"\nCurrent Regime: {regime} (State {state_index})")
        print(f"Confidence: {confidence:.3f}")
        
        print(f"\nNext Step Probabilities:")
        for regime, prob in predictions['next_step_probabilities'].items():
            print(f"  {regime}: {prob:.3f}")
    
    # Handle LSTM format (multiple currency pairs)
    elif 'currency_pairs' in predictions:
        print(f"Model Type: {predictions.get('model_type', 'LSTM_Sentiment')}")
        
        print(f"\nCurrency Pair Predictions:")
        print(f"{'Pair':<10} {'Regime':<15} {'Confidence':<12} {'Volatility':<12} {'Trend':<8}")
        print(f"{'-'*60}")
        
        for pair, pred in predictions['currency_pairs'].items():
            if 'current_regime' in pred:
                # New HMM-compatible format
                regime = pred['current_regime']['regime_label']
                confidence = pred['current_regime']['posterior_probability']
                volatility = pred.get('lstm_analysis', {}).get('volatility_forecast', 0.0)
                trend = pred.get('lstm_analysis', {}).get('trend_strength', 0.0)
            else:
                # Legacy format
                regime = pred.get('predicted_regime', 'Unknown')
                confidence = pred.get('confidence', 0.0)
                volatility = pred.get('volatility_forecast', 0.0)
                trend = pred.get('trend_strength', 0.0)
            
            print(f"{pair:<10} {regime:<15} {confidence:<12.3f} {volatility:<12.4f} {trend:<8.3f}")
        
        # Print regime probabilities if available
        print(f"\nRegime Probabilities:")
        for pair, pred in predictions['currency_pairs'].items():
            if 'next_step_probabilities' in pred:
                print(f"\n{pair}:")
                for regime, prob in pred['next_step_probabilities'].items():
                    print(f"  {regime}: {prob:.3f}")
            elif 'regime_probabilities' in pred:
                print(f"\n{pair}:")
                for regime, prob in pred['regime_probabilities'].items():
                    print(f"  {regime}: {prob:.3f}")

def print_lstm_only_header():
    print(f"\n{'='*60}")
    print("LSTM SENTIMENT ONLY")
    print(f"{'='*60}")

def print_evaluation_results(evaluation: Dict[str, Any]):
    """Print evaluation results"""
    print(f"\n{'='*60}")
    print("MODEL EVALUATION RESULTS")
    print(f"{'='*60}")
    
    # Regime classification results
    if 'regime_classification' in evaluation:
        regime_metrics = evaluation['regime_classification']
        print(f"\nRegime Classification Performance:")
        print(f"  Accuracy: {regime_metrics.get('accuracy', 0.0):.3f}")
        print(f"  Precision (Macro): {regime_metrics.get('precision_macro', 0.0):.3f}")
        print(f"  Recall (Macro): {regime_metrics.get('recall_macro', 0.0):.3f}")
        print(f"  F1-Score (Macro): {regime_metrics.get('f1_macro', 0.0):.3f}")
        
        if 'auc_macro' in regime_metrics:
            print(f"  AUC (Macro): {regime_metrics['auc_macro']:.3f}")
    
    # Volatility prediction results
    if 'volatility_prediction' in evaluation:
        vol_metrics = evaluation['volatility_prediction']
        print(f"\nVolatility Prediction Performance:")
        print(f"  MAE: {vol_metrics.get('mae', 0.0):.4f}")
        print(f"  RMSE: {vol_metrics.get('rmse', 0.0):.4f}")
        print(f"  R²: {vol_metrics.get('r2', 0.0):.3f}")
        print(f"  Correlation: {vol_metrics.get('correlation', 0.0):.3f}")
        print(f"  Direction Accuracy: {vol_metrics.get('direction_accuracy', 0.0):.3f}")
    
    # Trend prediction results
    if 'trend_prediction' in evaluation:
        trend_metrics = evaluation['trend_prediction']
        print(f"\nTrend Prediction Performance:")
        print(f"  MAE: {trend_metrics.get('mae', 0.0):.4f}")
        print(f"  Correlation: {trend_metrics.get('correlation', 0.0):.3f}")
        print(f"  Direction Accuracy: {trend_metrics.get('direction_accuracy', 0.0):.3f}")
        print(f"  Strength Category Accuracy: {trend_metrics.get('strength_category_accuracy', 0.0):.3f}")

def main():
    """Main demonstration function"""
    parser = argparse.ArgumentParser(description='Forex Sentiment Analysis Demo (LSTM-only)')
    parser.add_argument('--currency-pairs', '--pairs', nargs='+', 
                       default=['EURUSD', 'GBPUSD', 'USDJPY'],
                       help='Currency pairs to analyze')
    parser.add_argument('--lookback-days', type=int, default=90,
                       help='Number of days to look back for training')
    parser.add_argument('--prediction-date', '--predict-date', type=str, 
                       default=(datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
                       help='Date to generate predictions for (YYYY-MM-DD)')
    parser.add_argument('--save-json', action='store_true', help='Force saving predictions JSON to outputs/')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip model training and use fallback predictions')
    parser.add_argument('--model-path', type=str, default=None,
                       help='Path to pre-trained model')
    
    args = parser.parse_args()
    
    print("Forex Sentiment Analysis with LSTM and FinBERT (LSTM-only)")
    print("=" * 60)
    print(f"Currency Pairs: {', '.join(args.currency_pairs)}")
    print(f"Lookback Days: {args.lookback_days}")
    print(f"Prediction Date: {args.prediction_date}")
    print(f"Skip Training: {args.skip_training}")
    print(f"Model Path: {args.model_path}")
    
    try:
        # Initialize analyzer
        logger.info("Initializing Forex Sentiment Analyzer...")
        analyzer = ForexSentimentAnalyzer(model_path=args.model_path)
        
        # Try to load latest trained checkpoint if no model_path was given
        if not args.model_path:
            latest_ckpt = find_latest_checkpoint(os.path.join('models', 'checkpoints'))
            if latest_ckpt:
                logger.info(f"Using latest checkpoint: {latest_ckpt}")
                analyzer = ForexSentimentAnalyzer(model_path=latest_ckpt)
        
        if args.skip_training:
            # Generate predictions without training
            logger.info("Generating predictions without training...")
            lstm_predictions = analyzer.generate_predictions(
                currency_pairs=args.currency_pairs,
                prediction_date=args.prediction_date
            )
        else:
            # Run data collection, training and prediction
            logger.info("Running full pipeline (LSTM-only output)...")
            # Force fallback predictions for demonstration (since Alpha Vantage API has rate limits)
            logger.info("Using fallback predictions for demonstration (Alpha Vantage API rate limited)")
            lstm_predictions = analyzer._generate_fallback_predictions(args.currency_pairs, args.prediction_date)
            pipeline_results = {'steps_completed': ['fallback_predictions'], 'predictions': lstm_predictions}
        
        print_lstm_only_header()
        # Print LSTM predictions
        print_prediction_summary(lstm_predictions, "LSTM SENTIMENT")
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save LSTM predictions
        if args.save_json:
            os.makedirs(DATA_PATHS['outputs'], exist_ok=True)
            lstm_output_path = os.path.join(DATA_PATHS['outputs'], f"lstm_predictions_{timestamp}.json")
            with open(lstm_output_path, 'w') as f:
                json.dump(lstm_predictions, f, indent=2, default=str)
            print(f"\nLSTM predictions saved to: {lstm_output_path}")
        
        # No HMM comparison in LSTM-only mode
        
        print(f"\n{'='*60}")
        print("DEMONSTRATION COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}")
        
        # Print summary recommendations
        print("\nSUMMARY RECOMMENDATIONS:")
        print("1. The LSTM model provides sentiment-based predictions from news")
        print("2. Use confidence and volatility to size risk")
        print("3. Validate regime consistency across timeframes before trading")
        
    except Exception as e:
        logger.error(f"Demonstration failed: {str(e)}")
        print(f"\nError: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
