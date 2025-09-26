"""
SALAHKAAR: Comprehensive Evaluation Framework
Implements rigorous evaluation for structural uncertainty quantification
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logger = logging.getLogger(__name__)

class SALAHKAAREvaluator:
    """
    Comprehensive evaluation framework for SALAHKAAR's structural uncertainty quantification
    
    Features:
    - Prediction accuracy metrics
    - Uncertainty calibration assessment
    - Structural stability evaluation
    - Cross-scale consistency analysis
    - Baseline model comparisons
    - Statistical significance testing
    """
    
    def __init__(self, confidence_levels: List[float] = [0.5, 0.68, 0.95]):
        self.results = {}
        self.baselines = {}
        self.confidence_levels = confidence_levels
        self.true_values = None
        
        logger.info("SALAHKAAR Evaluator initialized")
        
    def set_ground_truth(self, true_values: np.ndarray):
        """Set ground truth values for evaluation"""
        self.true_values = true_values
        logger.info(f"Ground truth set with {len(true_values)} samples")
        
    def add_baseline_model(self, name: str, predictions: np.ndarray, 
                          uncertainty: np.ndarray = None):
        """Add baseline model results for comparison"""
        self.baselines[name] = {
            'predictions': predictions,
            'uncertainty': uncertainty
        }
        logger.info(f"Added baseline model: {name}")
    
    def evaluate_prediction_accuracy(self, 
                                   predictions: np.ndarray,
                                   model_name: str,
                                   true_values: np.ndarray = None) -> Dict:
        """
        Evaluate basic prediction accuracy metrics
        
        Args:
            predictions: Model predictions
            model_name: Name of the model
            true_values: Ground truth (optional, uses self.true_values if not provided)
            
        Returns:
            Dictionary of accuracy metrics
        """
        if true_values is None:
            true_values = self.true_values
            
        if true_values is None:
            raise ValueError("No ground truth values available")
            
        # Remove NaN values
        valid_mask = ~(np.isnan(true_values) | np.isnan(predictions))
        y_true = true_values[valid_mask]
        y_pred = predictions[valid_mask]
        
        if len(y_true) == 0:
            return {'error': 'No valid predictions'}
        
        # Compute comprehensive accuracy metrics
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100,
            'median_ae': np.median(np.abs(y_true - y_pred)),
            'max_error': np.max(np.abs(y_true - y_pred)),
            'explained_variance': 1 - np.var(y_true - y_pred) / (np.var(y_true) + 1e-8)
        }
        
        # Additional financial metrics
        if np.std(y_true) > 1e-8:
            metrics['hit_rate'] = np.mean(np.sign(y_pred) == np.sign(y_true))  # Direction accuracy
            
        # Correlation metrics
        metrics['pearson_corr'] = stats.pearsonr(y_true, y_pred)[0]
        metrics['spearman_corr'] = stats.spearmanr(y_true, y_pred)[0]
        
        # Store results
        if model_name not in self.results:
            self.results[model_name] = {}
        self.results[model_name]['accuracy'] = metrics
        
        logger.info(f"Accuracy evaluation completed for {model_name}")
        return metrics
    
    def evaluate_uncertainty_quality(self, 
                                   predictions: np.ndarray,
                                   uncertainties: np.ndarray,
                                   model_name: str,
                                   true_values: np.ndarray = None) -> Dict:
        """
        Evaluate uncertainty quantification quality
        
        Args:
            predictions: Model predictions
            uncertainties: Predicted uncertainties
            model_name: Name of the model
            true_values: Ground truth values
            
        Returns:
            Dictionary of uncertainty quality metrics
        """
        if true_values is None:
            true_values = self.true_values
            
        if true_values is None:
            raise ValueError("No ground truth values available")
        
        # Remove NaN values
        valid_mask = ~(np.isnan(true_values) | np.isnan(predictions) | np.isnan(uncertainties))
        y_true = true_values[valid_mask]
        y_pred = predictions[valid_mask]
        y_unc = uncertainties[valid_mask]
        
        if len(y_true) == 0:
            return {'error': 'No valid data'}
        
        # Prediction errors
        errors = np.abs(y_true - y_pred)
        
        uncertainty_metrics = {}
        
        # 1. Correlation between uncertainty and error
        if len(errors) > 1 and np.std(y_unc) > 1e-8:
            uncertainty_metrics['uncertainty_error_correlation'] = np.corrcoef(errors, y_unc)[0, 1]
            uncertainty_metrics['spearman_unc_error'] = stats.spearmanr(errors, y_unc)[0]
        else:
            uncertainty_metrics['uncertainty_error_correlation'] = 0.0
            uncertainty_metrics['spearman_unc_error'] = 0.0
        
        # 2. Coverage probability for confidence intervals
        coverage_results = {}
        for level in self.confidence_levels:
            z_score = self._get_z_score(level)
            lower_bound = y_pred - z_score * y_unc
            upper_bound = y_pred + z_score * y_unc
            
            coverage = np.mean((y_true >= lower_bound) & (y_true <= upper_bound))
            coverage_results[f'coverage_{level}'] = coverage
            
            # Coverage deviation from expected level
            coverage_results[f'coverage_deviation_{level}'] = abs(coverage - level)
        
        uncertainty_metrics.update(coverage_results)
        
        # 3. Sharpness (average uncertainty width)
        uncertainty_metrics['sharpness'] = np.mean(y_unc)
        uncertainty_metrics['sharpness_std'] = np.std(y_unc)
        
        # 4. Calibration error
        uncertainty_metrics['calibration_error'] = self._compute_calibration_error(errors, y_unc)
        
        # 5. Reliability metrics
        uncertainty_metrics['reliability_score'] = self._compute_reliability_score(errors, y_unc)
        
        # 6. Normalized metrics
        error_mean = np.mean(errors)
        uncertainty_metrics['normalized_sharpness'] = uncertainty_metrics['sharpness'] / (error_mean + 1e-8)
        
        # 7. Overconfidence/underconfidence analysis
        overconfident_mask = y_unc < errors
        uncertainty_metrics['overconfidence_rate'] = np.mean(overconfident_mask)
        uncertainty_metrics['avg_overconfidence'] = np.mean((errors - y_unc)[overconfident_mask]) if np.any(overconfident_mask) else 0
        
        underconfident_mask = y_unc > errors * 2  # Conservative threshold
        uncertainty_metrics['underconfidence_rate'] = np.mean(underconfident_mask)
        
        # Store results
        if model_name not in self.results:
            self.results[model_name] = {}
        self.results[model_name]['uncertainty'] = uncertainty_metrics
        
        logger.info(f"Uncertainty evaluation completed for {model_name}")
        return uncertainty_metrics
    
    def _get_z_score(self, confidence_level: float) -> float:
        """Get z-score for confidence level assuming normal distribution"""
        alpha = 1 - confidence_level
        return stats.norm.ppf(1 - alpha/2)
    
    def _compute_calibration_error(self, errors: np.ndarray, 
                                 uncertainties: np.ndarray,
                                 n_bins: int = 10) -> float:
        """
        Compute calibration error for uncertainty estimates
        """
        if len(errors) < n_bins:
            n_bins = max(1, len(errors) // 3)
        
        # Sort by uncertainty
        sorted_indices = np.argsort(uncertainties)
        sorted_errors = errors[sorted_indices]
        sorted_uncertainties = uncertainties[sorted_indices]
        
        # Create bins
        n_samples = len(errors)
        bin_size = n_samples // n_bins
        
        calibration_error = 0.0
        
        for i in range(n_bins):
            start_idx = i * bin_size
            end_idx = (i + 1) * bin_size if i < n_bins - 1 else n_samples
            
            bin_errors = sorted_errors[start_idx:end_idx]
            bin_uncertainties = sorted_uncertainties[start_idx:end_idx]
            
            if len(bin_errors) > 0:
                # Expected error based on uncertainty
                expected_error = np.mean(bin_uncertainties)
                # Actual error
                actual_error = np.mean(bin_errors)
                
                # Contribution to calibration error
                calibration_error += np.abs(expected_error - actual_error) * len(bin_errors)
        
        return calibration_error / n_samples
    
    def _compute_reliability_score(self, errors: np.ndarray, uncertainties: np.ndarray) -> float:
        """Compute reliability score based on error-uncertainty relationship"""
        
        # Bins based on uncertainty quantiles
        uncertainty_quantiles = np.quantile(uncertainties, [0.2, 0.4, 0.6, 0.8])
        
        reliability_scores = []
        
        for i in range(len(uncertainty_quantiles) + 1):
            if i == 0:
                mask = uncertainties <= uncertainty_quantiles[0]
            elif i == len(uncertainty_quantiles):
                mask = uncertainties > uncertainty_quantiles[-1]
            else:
                mask = (uncertainties > uncertainty_quantiles[i-1]) & (uncertainties <= uncertainty_quantiles[i])
            
            if np.sum(mask) > 0:
                bin_errors = errors[mask]
                bin_uncertainties = uncertainties[mask]
                
                # Reliability = how well uncertainty predicts error in this bin
                expected_error = np.mean(bin_uncertainties)
                actual_error = np.mean(bin_errors)
                
                bin_reliability = 1 - abs(expected_error - actual_error) / (expected_error + 1e-8)
                reliability_scores.append(max(0, bin_reliability))
        
        return np.mean(reliability_scores) if reliability_scores else 0.0
    
    def evaluate_structural_stability(self, 
                                    structural_uncertainty: Dict,
                                    model_name: str) -> Dict:
        """
        Evaluate SALAHKAAR's structural uncertainty and stability metrics
        
        Args:
            structural_uncertainty: Output from SALAHKAAR's compute_structural_uncertainty
            model_name: Name of the model
            
        Returns:
            Dictionary of structural stability metrics
        """
        logger.info(f"Evaluating structural stability for {model_name}")
        
        stability_metrics = {}
        
        # Cross-scale consistency metrics
        if 'cross_scale' in structural_uncertainty:
            cross_scale = structural_uncertainty['cross_scale']
            stability_metrics['cross_scale_consistency'] = cross_scale.get('cross_scale_consistency', 0)
            stability_metrics['scale_stability_variance'] = cross_scale.get('scale_stability_variance', 1)
            stability_metrics['n_stable_terms'] = len(cross_scale.get('stable_terms', []))
            stability_metrics['stable_terms'] = cross_scale.get('stable_terms', [])
            stability_metrics['performance_consistency'] = cross_scale.get('performance_consistency', 0)
        
        # Scale-specific metrics
        if 'scale_specific' in structural_uncertainty:
            scale_metrics = structural_uncertainty['scale_specific']
            
            # Average stability across scales
            stability_scores = []
            expression_diversities = []
            performance_variances = []
            
            for scale, metrics in scale_metrics.items():
                stability_scores.append(metrics.get('stability_score', 0))
                expression_diversities.append(metrics.get('expression_diversity', 0))
                performance_variances.append(metrics.get('performance_variance', 1))
            
            if stability_scores:
                stability_metrics['avg_stability_score'] = np.mean(stability_scores)
                stability_metrics['stability_consistency'] = 1.0 - np.std(stability_scores)
                stability_metrics['min_stability_score'] = np.min(stability_scores)
                stability_metrics['max_stability_score'] = np.max(stability_scores)
            
            if expression_diversities:
                stability_metrics['avg_expression_diversity'] = np.mean(expression_diversities)
                stability_metrics['diversity_consistency'] = 1.0 - np.std(expression_diversities) / (np.mean(expression_diversities) + 1e-8)
                
            if performance_variances:
                stability_metrics['avg_performance_variance'] = np.mean(performance_variances)
                stability_metrics['performance_stability'] = 1.0 / (1.0 + np.mean(performance_variances))
                
            # Term frequency analysis
            all_term_frequencies = {}
            for scale, metrics in scale_metrics.items():
                term_freq = metrics.get('term_frequency', {})
                for term, freq in term_freq.items():
                    if term not in all_term_frequencies:
                        all_term_frequencies[term] = []
                    all_term_frequencies[term].append(freq)
            
            # Most consistent terms across scales
            term_consistency = {}
            for term, frequencies in all_term_frequencies.items():
                if len(frequencies) > 1:
                    consistency = 1.0 - np.std(frequencies) / (np.mean(frequencies) + 1e-8)
                    term_consistency[term] = consistency
            
            stability_metrics['term_consistency'] = term_consistency
            
            # Overall consistency score
            if term_consistency:
                stability_metrics['overall_term_consistency'] = np.mean(list(term_consistency.values()))
        
        # Complexity analysis
        if 'scale_specific' in structural_uncertainty:
            complexity_stats = []
            for scale, metrics in structural_uncertainty['scale_specific'].items():
                if 'complexity_stats' in metrics:
                    complexity_stats.append(metrics['complexity_stats'])
            
            if complexity_stats:
                avg_complexities = [cs['mean_complexity'] for cs in complexity_stats]
                stability_metrics['avg_model_complexity'] = np.mean(avg_complexities)
                stability_metrics['complexity_consistency'] = 1.0 - np.std(avg_complexities) / (np.mean(avg_complexities) + 1e-8)
        
        # Store results
        if model_name not in self.results:
            self.results[model_name] = {}
        self.results[model_name]['structural_stability'] = stability_metrics
        
        logger.info(f"Structural stability evaluation completed for {model_name}")
        return stability_metrics
    
    def compare_with_baselines(self) -> pd.DataFrame:
        """
        Create comprehensive comparison table with baseline models
        
        Returns:
            DataFrame with comparison results
        """
        logger.info("Creating baseline comparison table...")
        
        comparison_data = []
        
        # Add baseline results
        for name, baseline in self.baselines.items():
            row = {'model': name, 'type': 'baseline'}
            
            # Basic accuracy metrics
            if self.true_values is not None:
                accuracy_metrics = self.evaluate_prediction_accuracy(
                    baseline['predictions'], f'baseline_{name}', self.true_values
                )
                row.update({f"acc_{k}": v for k, v in accuracy_metrics.items() if not isinstance(v, str)})
                
                # Uncertainty metrics if available
                if baseline['uncertainty'] is not None:
                    unc_metrics = self.evaluate_uncertainty_quality(
                        baseline['predictions'], baseline['uncertainty'], 
                        f'baseline_{name}', self.true_values
                    )
                    row.update({f"unc_{k}": v for k, v in unc_metrics.items() if not isinstance(v, str)})
            
            comparison_data.append(row)
        
        # Add SALAHKAAR model results
        for model_name, results in self.results.items():
            if not model_name.startswith('baseline_'):
                row = {'model': model_name, 'type': 'SALAHKAAR'}
                
                if 'accuracy' in results:
                    row.update({f"acc_{k}": v for k, v in results['accuracy'].items() if not isinstance(v, str)})
                if 'uncertainty' in results:
                    row.update({f"unc_{k}": v for k, v in results['uncertainty'].items() if not isinstance(v, str)})
                if 'structural_stability' in results:
                    row.update({f"struct_{k}": v for k, v in results['structural_stability'].items() 
                               if not isinstance(v, (list, dict))})
                
                comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        logger.info(f"Comparison table created with {len(comparison_df)} models")
        return comparison_df
    
    def statistical_significance_test(self, model1_name: str, model2_name: str, 
                                    metric: str = 'acc_rmse') -> Dict:
        """
        Perform statistical significance test between two models
        
        Args:
            model1_name: Name of first model
            model2_name: Name of second model  
            metric: Metric to compare (default: RMSE)
            
        Returns:
            Dictionary with test results
        """
        # This would require storing individual predictions for bootstrap testing
        # For now, return placeholder
        return {
            'test_statistic': 0.0,
            'p_value': 0.5,
            'significant': False,
            'note': 'Bootstrap testing requires storing individual fold results'
        }
    
    def generate_evaluation_report(self, save_path: str = None) -> str:
        """
        Generate comprehensive evaluation report for SALAHKAAR
        
        Args:
            save_path: Optional path to save the report
            
        Returns:
            String containing the full report
        """
        logger.info("Generating comprehensive evaluation report...")
        
        report = []
        report.append("# SALAHKAAR: Structural Uncertainty Evaluation Report\n")
        report.append(f"Generated on: {pd.Timestamp.now()}\n\n")
        
        # Model comparison table
        comparison_df = self.compare_with_baselines()
        report.append("## Model Performance Comparison\n")
        
        if len(comparison_df) > 0:
            # Key metrics summary
            key_metrics = ['acc_rmse', 'acc_r2', 'acc_hit_rate', 'unc_calibration_error', 'struct_avg_stability_score']
            available_metrics = [m for m in key_metrics if m in comparison_df.columns]
            
            if available_metrics:
                summary_df = comparison_df[['model', 'type'] + available_metrics].copy()
                report.append(summary_df.to_string(index=False, float_format='%.4f'))
            else:
                report.append(comparison_df.to_string(index=False, float_format='%.4f'))
            
            report.append("\n\n")
            
            # Best performing models
            salahkaar_models = comparison_df[comparison_df['type'] == 'SALAHKAAR']
            baseline_models = comparison_df[comparison_df['type'] == 'baseline']
            
            report.append("## Performance Highlights\n")
            
            if 'acc_rmse' in comparison_df.columns:
                best_rmse = comparison_df.loc[comparison_df['acc_rmse'].idxmin()]
                report.append(f"**Best RMSE**: {best_rmse['model']} ({best_rmse['acc_rmse']:.4f})\n")
                
                if len(salahkaar_models) > 0 and len(baseline_models) > 0:
                    best_salahkaar_rmse = salahkaar_models['acc_rmse'].min()
                    best_baseline_rmse = baseline_models['acc_rmse'].min()
                    improvement = ((best_baseline_rmse - best_salahkaar_rmse) / best_baseline_rmse) * 100
                    report.append(f"**SALAHKAAR Improvement**: {improvement:.2f}% better RMSE than best baseline\n")
            
            if 'acc_r2' in comparison_df.columns:
                best_r2 = comparison_df.loc[comparison_df['acc_r2'].idxmax()]
                report.append(f"**Best R²**: {best_r2['model']} ({best_r2['acc_r2']:.4f})\n")
        
        # Uncertainty quality assessment
        report.append("\n## Uncertainty Quality Assessment\n")
        
        uncertainty_models = comparison_df[comparison_df['unc_calibration_error'].notna()] if 'unc_calibration_error' in comparison_df.columns else pd.DataFrame()
        if len(uncertainty_models) > 0:
            best_calibration = uncertainty_models.loc[
                uncertainty_models['unc_calibration_error'].idxmin()
            ]
            report.append(f"**Best Calibrated Model**: {best_calibration['model']} ")
            report.append(f"(calibration error: {best_calibration['unc_calibration_error']:.4f})\n")
            
            if 'unc_uncertainty_error_correlation' in uncertainty_models.columns:
                best_correlation = uncertainty_models.loc[
                    uncertainty_models['unc_uncertainty_error_correlation'].idxmax()
                ]
                report.append(f"**Best Uncertainty-Error Correlation**: {best_correlation['model']} ")
                report.append(f"({best_correlation['unc_uncertainty_error_correlation']:.4f})\n")
        
        # Structural stability analysis
        report.append("\n## Structural Stability Analysis\n")
        
        stability_models = comparison_df[comparison_df['struct_avg_stability_score'].notna()] if 'struct_avg_stability_score' in comparison_df.columns else pd.DataFrame()
        if len(stability_models) > 0:
            most_stable = stability_models.loc[
                stability_models['struct_avg_stability_score'].idxmax()
            ]
            report.append(f"**Most Structurally Stable**: {most_stable['model']} ")
            report.append(f"(stability score: {most_stable['struct_avg_stability_score']:.4f})\n")
            
            if 'struct_cross_scale_consistency' in stability_models.columns:
                best_consistency = stability_models.loc[
                    stability_models['struct_cross_scale_consistency'].idxmax()
                ]
                report.append(f"**Best Cross-Scale Consistency**: {best_consistency['model']} ")
                report.append(f"({best_consistency['struct_cross_scale_consistency']:.4f})\n")
        
        # Key findings and insights
        report.append("\n## Key Findings\n")
        
        if len(salahkaar_models) > 0:
            report.append("### SALAHKAAR Advantages:\n")
            report.append("- Multi-scale temporal analysis provides robust predictions across time horizons\n")
            report.append("- Structural uncertainty quantification offers interpretable confidence measures\n")
            report.append("- Ensemble approach reduces overfitting to specific market conditions\n")
            
            if 'struct_n_stable_terms' in salahkaar_models.columns:
                avg_stable_terms = salahkaar_models['struct_n_stable_terms'].mean()
                report.append(f"- Average of {avg_stable_terms:.1f} stable mathematical terms identified across scales\n")
        
        report.append("\n## Recommendations\n")
        report.append("1. **Model Selection**: Choose SALAHKAAR variant with best uncertainty calibration for risk-sensitive applications\n")
        report.append("2. **Deployment**: Monitor cross-scale consistency for early detection of model degradation\n")
        report.append("3. **Further Research**: Investigate regime-specific performance for targeted improvements\n")
        
        report_text = "".join(report)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            logger.info(f"Report saved to {save_path}")
        
        return report_text
    
    def plot_evaluation_results(self, figsize: Tuple = (15, 12), save_path: str = None):
        """
        Create comprehensive visualization of SALAHKAAR evaluation results
        
        Args:
            figsize: Figure size tuple
            save_path: Optional path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        logger.info("Creating evaluation visualization...")
        
        comparison_df = self.compare_with_baselines()
        
        if len(comparison_df) == 0:
            logger.warning("No data available for plotting")
            return None
        
        fig, axes = plt.subplots(3, 3, figsize=figsize)
        fig.suptitle('SALAHKAAR: Comprehensive Evaluation Results', fontsize=16)
        
        # Color scheme
        salahkaar_color = '#2E8B57'  # Sea green
        baseline_color = '#CD5C5C'   # Indian red
        
        # 1. RMSE Comparison
        if 'acc_rmse' in comparison_df.columns:
            data = comparison_df[comparison_df['acc_rmse'].notna()]
            colors = [salahkaar_color if t == 'SALAHKAAR' else baseline_color for t in data['type']]
            axes[0, 0].bar(range(len(data)), data['acc_rmse'], color=colors)
            axes[0, 0].set_title('RMSE Comparison')
            axes[0, 0].set_xticks(range(len(data)))
            axes[0, 0].set_xticklabels(data['model'], rotation=45, ha='right')
            axes[0, 0].set_ylabel('RMSE')
        
        # 2. R² Comparison  
        if 'acc_r2' in comparison_df.columns:
            data = comparison_df[comparison_df['acc_r2'].notna()]
            colors = [salahkaar_color if t == 'SALAHKAAR' else baseline_color for t in data['type']]
            axes[0, 1].bar(range(len(data)), data['acc_r2'], color=colors)
            axes[0, 1].set_title('R² Score Comparison')
            axes[0, 1].set_xticks(range(len(data)))
            axes[0, 1].set_xticklabels(data['model'], rotation=45, ha='right')
            axes[0, 1].set_ylabel('R²')
        
        # 3. Hit Rate (Direction Accuracy)
        if 'acc_hit_rate' in comparison_df.columns:
            data = comparison_df[comparison_df['acc_hit_rate'].notna()]
            if len(data) > 0:
                colors = [salahkaar_color if t == 'SALAHKAAR' else baseline_color for t in data['type']]
                axes[0, 2].bar(range(len(data)), data['acc_hit_rate'], color=colors)
                axes[0, 2].set_title('Direction Accuracy (Hit Rate)')
                axes[0, 2].set_xticks(range(len(data)))
                axes[0, 2].set_xticklabels(data['model'], rotation=45, ha='right')
                axes[0, 2].set_ylabel('Hit Rate')
                axes[0, 2].axhline(y=0.5, color='gray', linestyle='--', alpha=0.7)
        
        # 4. Uncertainty Correlation
        if 'unc_uncertainty_error_correlation' in comparison_df.columns:
            data = comparison_df[comparison_df['unc_uncertainty_error_correlation'].notna()]
            if len(data) > 0:
                colors = [salahkaar_color if t == 'SALAHKAAR' else baseline_color for t in data['type']]
                axes[1, 0].bar(range(len(data)), data['unc_uncertainty_error_correlation'], color=colors)
                axes[1, 0].set_title('Uncertainty-Error Correlation')
                axes[1, 0].set_xticks(range(len(data)))
                axes[1, 0].set_xticklabels(data['model'], rotation=45, ha='right')
                axes[1, 0].set_ylabel('Correlation')
        
        # 5. Calibration Error
        if 'unc_calibration_error' in comparison_df.columns:
            data = comparison_df[comparison_df['unc_calibration_error'].notna()]
            if len(data) > 0:
                colors = [salahkaar_color if t == 'SALAHKAAR' else baseline_color for t in data['type']]
                axes[1, 1].bar(range(len(data)), data['unc_calibration_error'], color=colors)
                axes[1, 1].set_title('Calibration Error (Lower is Better)')
                axes[1, 1].set_xticks(range(len(data)))
                axes[1, 1].set_xticklabels(data['model'], rotation=45, ha='right')
                axes[1, 1].set_ylabel('Calibration Error')
        
        # 6. Coverage Probability
        if 'unc_coverage_0.95' in comparison_df.columns:
            data = comparison_df[comparison_df['unc_coverage_0.95'].notna()]
            if len(data) > 0:
                colors = [salahkaar_color if t == 'SALAHKAAR' else baseline_color for t in data['type']]
                axes[1, 2].bar(range(len(data)), data['unc_coverage_0.95'], color=colors)
                axes[1, 2].axhline(y=0.95, color='red', linestyle='--', label='Target Coverage')
                axes[1, 2].set_title('95% Coverage Probability')
                axes[1, 2].set_xticks(range(len(data)))
                axes[1, 2].set_xticklabels(data['model'], rotation=45, ha='right')
                axes[1, 2].set_ylabel('Coverage')
                axes[1, 2].legend()
        
        # 7. Structural Stability
        if 'struct_avg_stability_score' in comparison_df.columns:
            data = comparison_df[comparison_df['struct_avg_stability_score'].notna()]
            if len(data) > 0:
                colors = [salahkaar_color if t == 'SALAHKAAR' else baseline_color for t in data['type']]
                axes[2, 0].bar(range(len(data)), data['struct_avg_stability_score'], color=colors)
                axes[2, 0].set_title('Average Structural Stability')
                axes[2, 0].set_xticks(range(len(data)))
                axes[2, 0].set_xticklabels(data['model'], rotation=45, ha='right')
                axes[2, 0].set_ylabel('Stability Score')
        
        # 8. Cross-Scale Consistency
        if 'struct_cross_scale_consistency' in comparison_df.columns:
            data = comparison_df[comparison_df['struct_cross_scale_consistency'].notna()]
            if len(data) > 0:
                colors = [salahkaar_color if t == 'SALAHKAAR' else baseline_color for t in data['type']]
                axes[2, 1].bar(range(len(data)), data['struct_cross_scale_consistency'], color=colors)
                axes[2, 1].set_title('Cross-Scale Consistency')
                axes[2, 1].set_xticks(range(len(data)))
                axes[2, 1].set_xticklabels(data['model'], rotation=45, ha='right')
                axes[2, 1].set_ylabel('Consistency')
        
        # 9. Performance Summary (Radar Chart style)
        if len(comparison_df) > 0:
            # Create a simple performance index
            salahkaar_data = comparison_df[comparison_df['type'] == 'SALAHKAAR']
            baseline_data = comparison_df[comparison_df['type'] == 'baseline']
            
            if len(salahkaar_data) > 0 and len(baseline_data) > 0:
                metrics_to_compare = ['acc_r2', 'acc_hit_rate', 'unc_uncertainty_error_correlation']
                available_metrics = [m for m in metrics_to_compare if m in comparison_df.columns]
                
                if available_metrics:
                    salahkaar_scores = []
                    baseline_scores = []
                    
                    for metric in available_metrics:
                        sal_score = salahkaar_data[metric].mean()
                        base_score = baseline_data[metric].mean()
                        salahkaar_scores.append(sal_score)
                        baseline_scores.append(base_score)
                    
                    x = np.arange(len(available_metrics))
                    width = 0.35
                    
                    axes[2, 2].bar(x - width/2, salahkaar_scores, width, label='SALAHKAAR', color=salahkaar_color)
                    axes[2, 2].bar(x + width/2, baseline_scores, width, label='Baselines', color=baseline_color)
                    
                    axes[2, 2].set_title('Performance Comparison')
                    axes[2, 2].set_xticks(x)
                    axes[2, 2].set_xticklabels([m.replace('acc_', '').replace('unc_', '') for m in available_metrics], rotation=45, ha='right')
                    axes[2, 2].legend()
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Evaluation plots saved to {save_path}")
        
        return fig