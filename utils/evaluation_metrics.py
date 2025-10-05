"""
Comprehensive evaluation metrics and performance tracking for forex sentiment analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from typing import Dict, List, Tuple, Optional, Any
import logging
import json
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from config.settings import (
    REGIME_CONFIG, CURRENCY_PAIRS, TRADING_SESSIONS,
    EVALUATION_CONFIG, DATA_PATHS
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ForexEvaluationMetrics:
    """Comprehensive evaluation metrics for forex sentiment analysis"""
    
    def __init__(self):
        self.regime_labels = REGIME_CONFIG['regimes']
        self.currency_pairs = CURRENCY_PAIRS['all_pairs']
        self.trading_sessions = list(TRADING_SESSIONS.keys())
        
        # Evaluation results storage
        self.evaluation_results = {}
        self.performance_history = {}
    
    def evaluate_regime_classification(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                     y_prob: np.ndarray = None) -> Dict[str, float]:
        """
        Evaluate regime classification performance
        
        Args:
            y_true: True regime labels
            y_pred: Predicted regime labels
            y_prob: Predicted regime probabilities
            
        Returns:
            Dictionary with classification metrics
        """
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        metrics['per_class_metrics'] = {}
        for i, regime in enumerate(self.regime_labels):
            metrics['per_class_metrics'][regime] = {
                'precision': float(precision_per_class[i]) if i < len(precision_per_class) else 0.0,
                'recall': float(recall_per_class[i]) if i < len(recall_per_class) else 0.0,
                'f1_score': float(f1_per_class[i]) if i < len(f1_per_class) else 0.0
            }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # ROC AUC (if probabilities available)
        if y_prob is not None:
            try:
                # Convert to binary classification for each regime
                auc_scores = []
                for i in range(len(self.regime_labels)):
                    y_binary = (y_true == i).astype(int)
                    if len(np.unique(y_binary)) > 1:  # Check if both classes exist
                        auc = roc_auc_score(y_binary, y_prob[:, i])
                        auc_scores.append(auc)
                    else:
                        auc_scores.append(0.5)  # Default AUC for single class
                
                metrics['auc_macro'] = np.mean(auc_scores)
                metrics['auc_per_class'] = {
                    regime: float(auc_scores[i]) for i, regime in enumerate(self.regime_labels)
                }
            except Exception as e:
                logger.warning(f"Could not calculate AUC: {str(e)}")
                metrics['auc_macro'] = 0.5
                metrics['auc_per_class'] = {regime: 0.5 for regime in self.regime_labels}
        
        return metrics
    
    def evaluate_volatility_prediction(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Evaluate volatility prediction performance
        
        Args:
            y_true: True volatility values
            y_pred: Predicted volatility values
            
        Returns:
            Dictionary with regression metrics
        """
        metrics = {}
        
        # Regression metrics
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['r2'] = r2_score(y_true, y_pred)
        
        # Additional volatility-specific metrics
        metrics['mape'] = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        metrics['correlation'] = np.corrcoef(y_true, y_pred)[0, 1]
        
        # Direction accuracy (whether volatility increased/decreased)
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        metrics['direction_accuracy'] = accuracy_score(true_direction, pred_direction)
        
        return metrics
    
    def evaluate_trend_strength_prediction(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Evaluate trend strength prediction performance
        
        Args:
            y_true: True trend strength values
            y_pred: Predicted trend strength values
            
        Returns:
            Dictionary with trend-specific metrics
        """
        metrics = {}
        
        # Basic regression metrics
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['correlation'] = np.corrcoef(y_true, y_pred)[0, 1]
        
        # Trend direction accuracy
        true_direction = np.sign(y_true)
        pred_direction = np.sign(y_pred)
        metrics['direction_accuracy'] = accuracy_score(true_direction, pred_direction)
        
        # Trend strength categories
        true_strength_cat = self._categorize_trend_strength(y_true)
        pred_strength_cat = self._categorize_trend_strength(y_pred)
        metrics['strength_category_accuracy'] = accuracy_score(true_strength_cat, pred_strength_cat)
        
        return metrics
    
    def _categorize_trend_strength(self, trend_values: np.ndarray) -> np.ndarray:
        """Categorize trend strength into weak/moderate/strong"""
        categories = np.zeros_like(trend_values, dtype=int)
        categories[np.abs(trend_values) > 0.7] = 2  # Strong
        categories[(np.abs(trend_values) > 0.3) & (np.abs(trend_values) <= 0.7)] = 1  # Moderate
        categories[np.abs(trend_values) <= 0.3] = 0  # Weak
        return categories
    
    def evaluate_confidence_calibration(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                      confidence: np.ndarray) -> Dict[str, float]:
        """
        Evaluate confidence calibration
        
        Args:
            y_true: True values
            y_pred: Predicted values
            confidence: Confidence scores
            
        Returns:
            Dictionary with calibration metrics
        """
        metrics = {}
        
        # Brier score
        squared_errors = (y_true - y_pred) ** 2
        metrics['brier_score'] = np.mean(squared_errors)
        
        # Confidence vs accuracy correlation
        accuracy_by_confidence = []
        confidence_bins = np.linspace(0, 1, 11)
        
        for i in range(len(confidence_bins) - 1):
            mask = (confidence >= confidence_bins[i]) & (confidence < confidence_bins[i + 1])
            if np.sum(mask) > 0:
                bin_accuracy = accuracy_score(y_true[mask], y_pred[mask])
                bin_confidence = np.mean(confidence[mask])
                accuracy_by_confidence.append((bin_confidence, bin_accuracy))
        
        if len(accuracy_by_confidence) > 1:
            confidences, accuracies = zip(*accuracy_by_confidence)
            metrics['confidence_accuracy_correlation'] = np.corrcoef(confidences, accuracies)[0, 1]
        else:
            metrics['confidence_accuracy_correlation'] = 0.0
        
        # Reliability diagram data
        metrics['reliability_data'] = accuracy_by_confidence
        
        return metrics
    
    def evaluate_forex_specific_metrics(self, predictions: Dict[str, Any], 
                                       actual_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate forex-specific metrics
        
        Args:
            predictions: Model predictions
            actual_data: Actual market data
            
        Returns:
            Dictionary with forex-specific metrics
        """
        metrics = {}
        
        # Currency pair specific performance
        metrics['currency_pair_performance'] = {}
        for pair in self.currency_pairs:
            if pair in predictions and pair in actual_data:
                pair_metrics = self._evaluate_currency_pair(
                    predictions[pair], actual_data[pair]
                )
                metrics['currency_pair_performance'][pair] = pair_metrics
        
        # Trading session performance
        metrics['session_performance'] = self._evaluate_trading_sessions(
            predictions, actual_data
        )
        
        # Economic event impact prediction
        metrics['economic_event_performance'] = self._evaluate_economic_events(
            predictions, actual_data
        )
        
        return metrics
    
    def _evaluate_currency_pair(self, pred: Dict[str, Any], 
                               actual: Dict[str, Any]) -> Dict[str, float]:
        """Evaluate performance for a specific currency pair"""
        metrics = {}
        
        # Regime prediction accuracy
        if 'predicted_regime' in pred and 'actual_regime' in actual:
            metrics['regime_accuracy'] = float(pred['predicted_regime'] == actual['actual_regime'])
        
        # Volatility prediction accuracy
        if 'volatility_forecast' in pred and 'actual_volatility' in actual:
            vol_error = abs(pred['volatility_forecast'] - actual['actual_volatility'])
            metrics['volatility_mae'] = float(vol_error)
        
        # Trend direction accuracy
        if 'trend_strength' in pred and 'actual_trend' in actual:
            pred_direction = np.sign(pred['trend_strength'])
            actual_direction = np.sign(actual['actual_trend'])
            metrics['trend_direction_accuracy'] = float(pred_direction == actual_direction)
        
        return metrics
    
    def _evaluate_trading_sessions(self, predictions: Dict[str, Any], 
                                 actual_data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate performance by trading session"""
        session_metrics = {}
        
        for session in self.trading_sessions:
            session_metrics[session] = {
                'accuracy': 0.0,
                'confidence': 0.0,
                'sample_count': 0
            }
        
        return session_metrics
    
    def _evaluate_economic_events(self, predictions: Dict[str, Any], 
                                actual_data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate economic event impact prediction"""
        return {
            'high_impact_events': {'accuracy': 0.0, 'sample_count': 0},
            'medium_impact_events': {'accuracy': 0.0, 'sample_count': 0},
            'low_impact_events': {'accuracy': 0.0, 'sample_count': 0}
        }
    
    def calculate_backtesting_metrics(self, predictions: pd.DataFrame, 
                                   actual_returns: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate backtesting metrics
        
        Args:
            predictions: DataFrame with model predictions
            actual_returns: DataFrame with actual returns
            
        Returns:
            Dictionary with backtesting metrics
        """
        metrics = {}
        
        # Align data
        common_index = predictions.index.intersection(actual_returns.index)
        pred_aligned = predictions.loc[common_index]
        returns_aligned = actual_returns.loc[common_index]
        
        # Calculate strategy returns based on predictions
        strategy_returns = self._calculate_strategy_returns(pred_aligned, returns_aligned)
        
        # Performance metrics
        metrics['total_return'] = float(strategy_returns.sum())
        metrics['annualized_return'] = float(strategy_returns.mean() * 252)
        metrics['volatility'] = float(strategy_returns.std() * np.sqrt(252))
        metrics['sharpe_ratio'] = float(metrics['annualized_return'] / metrics['volatility'])
        
        # Drawdown analysis
        cumulative_returns = (1 + strategy_returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        metrics['max_drawdown'] = float(drawdown.min())
        
        # Win rate
        winning_trades = strategy_returns > 0
        metrics['win_rate'] = float(winning_trades.mean())
        
        # Regime-specific performance
        metrics['regime_performance'] = self._calculate_regime_performance(
            pred_aligned, strategy_returns
        )
        
        return metrics
    
    def _calculate_strategy_returns(self, predictions: pd.DataFrame, 
                                  actual_returns: pd.DataFrame) -> pd.Series:
        """Calculate strategy returns based on predictions"""
        # Simple strategy: go long on bullish predictions, short on bearish
        strategy_signals = np.zeros(len(predictions))
        
        for i, (idx, pred) in enumerate(predictions.iterrows()):
            if pred['predicted_regime'] == 'Trending_Bull':
                strategy_signals[i] = 1
            elif pred['predicted_regime'] == 'Trending_Bear':
                strategy_signals[i] = -1
            else:
                strategy_signals[i] = 0
        
        # Calculate returns
        strategy_returns = strategy_signals * actual_returns.iloc[:, 0]  # Assuming first column is returns
        
        return pd.Series(strategy_returns, index=predictions.index)
    
    def _calculate_regime_performance(self, predictions: pd.DataFrame, 
                                    strategy_returns: pd.Series) -> Dict[str, Dict[str, float]]:
        """Calculate performance metrics by regime"""
        regime_performance = {}
        
        for regime in self.regime_labels:
            regime_mask = predictions['predicted_regime'] == regime
            if regime_mask.sum() > 0:
                regime_returns = strategy_returns[regime_mask]
                
                regime_performance[regime] = {
                    'total_return': float(regime_returns.sum()),
                    'mean_return': float(regime_returns.mean()),
                    'volatility': float(regime_returns.std()),
                    'sharpe_ratio': float(regime_returns.mean() / regime_returns.std()) if regime_returns.std() > 0 else 0.0,
                    'win_rate': float((regime_returns > 0).mean()),
                    'sample_count': int(regime_mask.sum())
                }
        
        return regime_performance
    
    def generate_evaluation_report(self, evaluation_results: Dict[str, Any], 
                                 save_path: str = None) -> str:
        """
        Generate comprehensive evaluation report
        
        Args:
            evaluation_results: Dictionary with evaluation results
            save_path: Path to save the report
            
        Returns:
            Path to saved report
        """
        if save_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_path = os.path.join(DATA_PATHS['outputs'], f"evaluation_report_{timestamp}.json")
        
        # Create comprehensive report
        report = {
            'evaluation_timestamp': datetime.now().isoformat(),
            'model_info': {
                'model_type': 'ForexSentimentLSTM',
                'version': '1.0',
                'evaluation_period': '30_days'
            },
            'summary_metrics': self._calculate_summary_metrics(evaluation_results),
            'detailed_results': evaluation_results,
            'recommendations': self._generate_recommendations(evaluation_results)
        }
        
        # Save report
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Evaluation report saved to {save_path}")
        return save_path
    
    def _calculate_summary_metrics(self, results: Dict[str, Any]) -> Dict[str, float]:
        """Calculate summary metrics from detailed results"""
        summary = {}
        
        # Overall regime classification accuracy
        if 'regime_classification' in results:
            summary['overall_regime_accuracy'] = results['regime_classification'].get('accuracy', 0.0)
            summary['overall_f1_score'] = results['regime_classification'].get('f1_macro', 0.0)
        
        # Overall volatility prediction performance
        if 'volatility_prediction' in results:
            summary['volatility_mae'] = results['volatility_prediction'].get('mae', 0.0)
            summary['volatility_correlation'] = results['volatility_prediction'].get('correlation', 0.0)
        
        # Overall trend prediction performance
        if 'trend_prediction' in results:
            summary['trend_direction_accuracy'] = results['trend_prediction'].get('direction_accuracy', 0.0)
            summary['trend_correlation'] = results['trend_prediction'].get('correlation', 0.0)
        
        return summary
    
    def _generate_recommendations(self, results: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on evaluation results"""
        recommendations = []
        
        # Regime classification recommendations
        if 'regime_classification' in results:
            accuracy = results['regime_classification'].get('accuracy', 0.0)
            if accuracy < 0.6:
                recommendations.append("Regime classification accuracy is low. Consider increasing training data or adjusting model architecture.")
            elif accuracy > 0.8:
                recommendations.append("Regime classification performance is excellent. Model is ready for production use.")
        
        # Volatility prediction recommendations
        if 'volatility_prediction' in results:
            correlation = results['volatility_prediction'].get('correlation', 0.0)
            if correlation < 0.3:
                recommendations.append("Volatility prediction correlation is low. Consider adding more volatility-related features.")
        
        # Trend prediction recommendations
        if 'trend_prediction' in results:
            direction_accuracy = results['trend_prediction'].get('direction_accuracy', 0.0)
            if direction_accuracy < 0.55:
                recommendations.append("Trend direction accuracy is below random. Review trend calculation methodology.")
        
        return recommendations
    
    def plot_evaluation_results(self, results: Dict[str, Any], 
                              save_path: str = None):
        """Plot evaluation results"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Regime classification confusion matrix
        if 'regime_classification' in results and 'confusion_matrix' in results['regime_classification']:
            cm = np.array(results['regime_classification']['confusion_matrix'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=self.regime_labels, 
                       yticklabels=self.regime_labels, ax=axes[0, 0])
            axes[0, 0].set_title('Regime Classification Confusion Matrix')
        
        # Volatility prediction scatter plot
        if 'volatility_prediction' in results:
            # This would need actual vs predicted data
            axes[0, 1].text(0.5, 0.5, 'Volatility Prediction\nScatter Plot', 
                           ha='center', va='center')
            axes[0, 1].set_title('Volatility Prediction Accuracy')
        
        # Trend prediction accuracy
        if 'trend_prediction' in results:
            direction_acc = results['trend_prediction'].get('direction_accuracy', 0.0)
            axes[0, 2].bar(['Direction Accuracy'], [direction_acc])
            axes[0, 2].set_title('Trend Direction Accuracy')
            axes[0, 2].set_ylim(0, 1)
        
        # Performance by currency pair
        if 'forex_specific' in results and 'currency_pair_performance' in results['forex_specific']:
            pair_performance = results['forex_specific']['currency_pair_performance']
            pairs = list(pair_performance.keys())
            accuracies = [pair_performance[pair].get('regime_accuracy', 0.0) for pair in pairs]
            
            axes[1, 0].bar(pairs, accuracies)
            axes[1, 0].set_title('Performance by Currency Pair')
            axes[1, 0].set_ylabel('Regime Accuracy')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Confidence calibration
        if 'confidence_calibration' in results:
            axes[1, 1].text(0.5, 0.5, 'Confidence\nCalibration', 
                           ha='center', va='center')
            axes[1, 1].set_title('Confidence Calibration')
        
        # Backtesting results
        if 'backtesting' in results:
            sharpe = results['backtesting'].get('sharpe_ratio', 0.0)
            max_dd = results['backtesting'].get('max_drawdown', 0.0)
            
            axes[1, 2].bar(['Sharpe Ratio', 'Max Drawdown'], [sharpe, abs(max_dd)])
            axes[1, 2].set_title('Backtesting Results')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(os.path.join(DATA_PATHS['outputs'], 'evaluation_plots.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.show()

def main():
    """Main function to demonstrate evaluation metrics"""
    evaluator = ForexEvaluationMetrics()
    
    # Sample evaluation data
    y_true_regime = np.random.randint(0, 4, 1000)
    y_pred_regime = np.random.randint(0, 4, 1000)
    y_prob_regime = np.random.rand(1000, 4)
    y_prob_regime = y_prob_regime / y_prob_regime.sum(axis=1, keepdims=True)
    
    y_true_volatility = np.random.exponential(0.01, 1000)
    y_pred_volatility = y_true_volatility + np.random.normal(0, 0.005, 1000)
    
    y_true_trend = np.random.uniform(-1, 1, 1000)
    y_pred_trend = y_true_trend + np.random.normal(0, 0.2, 1000)
    
    # Evaluate different aspects
    regime_metrics = evaluator.evaluate_regime_classification(
        y_true_regime, y_pred_regime, y_prob_regime
    )
    
    volatility_metrics = evaluator.evaluate_volatility_prediction(
        y_true_volatility, y_pred_volatility
    )
    
    trend_metrics = evaluator.evaluate_trend_strength_prediction(
        y_true_trend, y_pred_trend
    )
    
    # Combine results
    evaluation_results = {
        'regime_classification': regime_metrics,
        'volatility_prediction': volatility_metrics,
        'trend_prediction': trend_metrics
    }
    
    # Generate report
    report_path = evaluator.generate_evaluation_report(evaluation_results)
    
    print(f"Evaluation completed. Report saved to: {report_path}")
    print(f"Regime Classification Accuracy: {regime_metrics['accuracy']:.3f}")
    print(f"Volatility Prediction MAE: {volatility_metrics['mae']:.4f}")
    print(f"Trend Direction Accuracy: {trend_metrics['direction_accuracy']:.3f}")

if __name__ == "__main__":
    main()
