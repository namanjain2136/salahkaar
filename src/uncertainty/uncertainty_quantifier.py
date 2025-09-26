"""
SALAHKAAR: Advanced Uncertainty Quantification Module
Implements calibration assessment, reliability metrics, and uncertainty diagnostics
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from typing import Dict, List, Tuple, Optional, Callable, Any
import logging
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

logger = logging.getLogger(__name__)

class UncertaintyQuantifier:
    """
    Advanced uncertainty quantification for SALAHKAAR
    
    Features:
    - Uncertainty calibration assessment
    - Reliability diagrams and metrics
    - Coverage probability analysis
    - Sharpness vs calibration tradeoffs
    - Conformal prediction intervals
    - Uncertainty decomposition (aleatoric vs epistemic)
    """
    
    def __init__(self, 
                 confidence_levels: List[float] = [0.68, 0.90, 0.95, 0.99],
                 n_calibration_bins: int = 10,
                 calibration_method: str = "uniform_mass"):
        """
        Initialize uncertainty quantifier
        
        Args:
            confidence_levels: List of confidence levels to evaluate
            n_calibration_bins: Number of bins for calibration analysis
            calibration_method: Method for binning ("uniform_mass" or "uniform_width")
        """
        self.confidence_levels = confidence_levels
        self.n_calibration_bins = n_calibration_bins
        self.calibration_method = calibration_method
        
        self.calibration_results = {}
        self.reliability_results = {}
        
        logger.info(f"UncertaintyQuantifier initialized with {n_calibration_bins} bins")
    
    def calibrate_uncertainty(self, 
                            predictions: np.ndarray,
                            uncertainties: np.ndarray,
                            true_values: np.ndarray,
                            model_name: str = "model") -> Dict[str, Any]:
        """
        Comprehensive uncertainty calibration analysis
        
        Args:
            predictions: Model predictions
            uncertainties: Predicted uncertainties (standard deviations)
            true_values: Ground truth values
            model_name: Name of the model for tracking
            
        Returns:
            Dictionary with calibration metrics and diagnostic information
        """
        logger.info(f"Performing uncertainty calibration analysis for {model_name}")
        
        # Clean data
        valid_mask = self._get_valid_mask(predictions, uncertainties, true_values)
        pred_clean = predictions[valid_mask]
        unc_clean = uncertainties[valid_mask]
        true_clean = true_values[valid_mask]
        
        if len(pred_clean) < 10:
            logger.warning(f"Insufficient valid data for calibration ({len(pred_clean)} samples)")
            return {}
        
        # Compute prediction errors
        errors = np.abs(true_clean - pred_clean)
        
        calibration_results = {
            'model_name': model_name,
            'n_samples': len(pred_clean),
            'error_uncertainty_correlation': self._compute_error_uncertainty_correlation(errors, unc_clean),
            'calibration_bins': self._create_calibration_bins(unc_clean),
            'reliability_diagram': self._compute_reliability_diagram(errors, unc_clean),
            'coverage_probabilities': self._compute_coverage_probabilities(pred_clean, unc_clean, true_clean),
            'sharpness_metrics': self._compute_sharpness_metrics(unc_clean),
            'calibration_errors': self._compute_calibration_errors(errors, unc_clean),
            'overconfidence_analysis': self._analyze_overconfidence(errors, unc_clean),
            'uncertainty_distribution': self._analyze_uncertainty_distribution(unc_clean)
        }
        
        # Post-hoc calibration
        calibration_results['isotonic_calibration'] = self._isotonic_calibration(errors, unc_clean)
        
        self.calibration_results[model_name] = calibration_results
        return calibration_results
    
    def _get_valid_mask(self, *arrays) -> np.ndarray:
        """Get mask for valid (non-NaN, finite) values across all arrays"""
        valid_mask = np.ones(len(arrays[0]), dtype=bool)
        for array in arrays:
            valid_mask &= np.isfinite(array) & ~np.isnan(array)
        return valid_mask
    
    def _compute_error_uncertainty_correlation(self, 
                                             errors: np.ndarray, 
                                             uncertainties: np.ndarray) -> Dict[str, float]:
        """Compute correlation between prediction errors and uncertainties"""
        
        if len(errors) < 3:
            return {'pearson': 0.0, 'spearman': 0.0, 'kendall': 0.0}
        
        try:
            pearson_r, pearson_p = stats.pearsonr(errors, uncertainties)
            spearman_r, spearman_p = stats.spearmanr(errors, uncertainties)
            kendall_r, kendall_p = stats.kendalltau(errors, uncertainties)
            
            return {
                'pearson': pearson_r if np.isfinite(pearson_r) else 0.0,
                'spearman': spearman_r if np.isfinite(spearman_r) else 0.0, 
                'kendall': kendall_r if np.isfinite(kendall_r) else 0.0,
                'pearson_pvalue': pearson_p if np.isfinite(pearson_p) else 1.0,
                'spearman_pvalue': spearman_p if np.isfinite(spearman_p) else 1.0,
                'kendall_pvalue': kendall_p if np.isfinite(kendall_p) else 1.0
            }
        except Exception as e:
            logger.warning(f"Error computing correlations: {e}")
            return {'pearson': 0.0, 'spearman': 0.0, 'kendall': 0.0}
    
    def _create_calibration_bins(self, uncertainties: np.ndarray) -> Dict[str, Any]:
        """Create bins for calibration analysis"""
        
        if self.calibration_method == "uniform_mass":
            # Equal number of samples in each bin
            bin_boundaries = np.percentile(
                uncertainties, 
                np.linspace(0, 100, self.n_calibration_bins + 1)
            )
        else:
            # Uniform width bins
            bin_boundaries = np.linspace(
                np.min(uncertainties), 
                np.max(uncertainties), 
                self.n_calibration_bins + 1
            )
        
        # Ensure unique boundaries
        bin_boundaries = np.unique(bin_boundaries)
        
        if len(bin_boundaries) < 2:
            logger.warning("Unable to create multiple bins, using single bin")
            bin_boundaries = [np.min(uncertainties), np.max(uncertainties)]
        
        return {
            'boundaries': bin_boundaries,
            'n_bins': len(bin_boundaries) - 1,
            'method': self.calibration_method
        }
    
    def _compute_reliability_diagram(self, 
                                   errors: np.ndarray, 
                                   uncertainties: np.ndarray) -> Dict[str, Any]:
        """Compute reliability diagram data"""
        
        bin_info = self._create_calibration_bins(uncertainties)
        bin_boundaries = bin_info['boundaries']
        
        reliability_data = {
            'bin_centers': [],
            'predicted_confidence': [],
            'observed_accuracy': [],
            'bin_counts': [],
            'bin_confidence_intervals': []
        }
        
        for i in range(len(bin_boundaries) - 1):
            # Find samples in this bin
            in_bin = (uncertainties >= bin_boundaries[i]) & (uncertainties < bin_boundaries[i + 1])
            
            if i == len(bin_boundaries) - 2:  # Last bin includes upper boundary
                in_bin = (uncertainties >= bin_boundaries[i]) & (uncertainties <= bin_boundaries[i + 1])
            
            if np.sum(in_bin) == 0:
                continue
            
            bin_uncertainties = uncertainties[in_bin]
            bin_errors = errors[in_bin]
            
            # Bin center
            bin_center = np.mean(bin_uncertainties)
            
            # Predicted confidence (inverse of uncertainty)
            avg_uncertainty = np.mean(bin_uncertainties)
            predicted_accuracy = 1.0 / (1.0 + avg_uncertainty)  # Convert uncertainty to accuracy
            
            # Observed accuracy (what fraction of predictions were within uncertainty bounds)
            # For Gaussian assumption, ~68% should be within 1 sigma
            within_1sigma = np.mean(bin_errors <= bin_uncertainties)
            
            # Confidence interval for observed accuracy using Wilson score interval
            n = len(bin_errors)
            if n > 0:
                ci_lower, ci_upper = self._wilson_confidence_interval(within_1sigma, n)
            else:
                ci_lower, ci_upper = 0, 1
            
            reliability_data['bin_centers'].append(bin_center)
            reliability_data['predicted_confidence'].append(predicted_accuracy)
            reliability_data['observed_accuracy'].append(within_1sigma)
            reliability_data['bin_counts'].append(n)
            reliability_data['bin_confidence_intervals'].append((ci_lower, ci_upper))
        
        # Overall reliability metrics
        if len(reliability_data['bin_centers']) > 0:
            predicted = np.array(reliability_data['predicted_confidence'])
            observed = np.array(reliability_data['observed_accuracy'])
            counts = np.array(reliability_data['bin_counts'])
            
            # Expected Calibration Error (ECE)
            ece = np.average(np.abs(predicted - observed), weights=counts)
            
            # Maximum Calibration Error (MCE)
            mce = np.max(np.abs(predicted - observed))
            
            # Brier Score decomposition
            brier_reliability = np.average((predicted - observed)**2, weights=counts)
            
            reliability_data['ece'] = ece
            reliability_data['mce'] = mce
            reliability_data['brier_reliability'] = brier_reliability
        
        return reliability_data
    
    def _wilson_confidence_interval(self, p: float, n: int, alpha: float = 0.05) -> Tuple[float, float]:
        """Compute Wilson confidence interval for proportion"""
        if n == 0:
            return 0.0, 1.0
            
        z = stats.norm.ppf(1 - alpha/2)
        denominator = 1 + z**2/n
        centre = (p + z**2/(2*n)) / denominator
        delta = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denominator
        
        return max(0, centre - delta), min(1, centre + delta)
    
    def _compute_coverage_probabilities(self, 
                                      predictions: np.ndarray,
                                      uncertainties: np.ndarray,
                                      true_values: np.ndarray) -> Dict[str, float]:
        """Compute coverage probabilities for different confidence levels"""
        
        coverage = {}
        
        for confidence_level in self.confidence_levels:
            # Z-score for confidence level (assuming Gaussian)
            z_score = stats.norm.ppf((1 + confidence_level) / 2)
            
            # Confidence interval bounds
            lower_bound = predictions - z_score * uncertainties
            upper_bound = predictions + z_score * uncertainties
            
            # Coverage: fraction of true values within bounds
            within_bounds = (true_values >= lower_bound) & (true_values <= upper_bound)
            coverage_prob = np.mean(within_bounds)
            
            coverage[f'coverage_{confidence_level}'] = coverage_prob
            coverage[f'coverage_deviation_{confidence_level}'] = abs(coverage_prob - confidence_level)
        
        # Average coverage across all levels
        deviations = [coverage[f'coverage_deviation_{cl}'] for cl in self.confidence_levels]
        coverage['mean_coverage_deviation'] = np.mean(deviations)
        coverage['max_coverage_deviation'] = np.max(deviations)
        
        return coverage
    
    def _compute_sharpness_metrics(self, uncertainties: np.ndarray) -> Dict[str, float]:
        """Compute sharpness (precision) metrics"""
        
        return {
            'mean_uncertainty': np.mean(uncertainties),
            'median_uncertainty': np.median(uncertainties),
            'std_uncertainty': np.std(uncertainties),
            'uncertainty_range': np.max(uncertainties) - np.min(uncertainties),
            'uncertainty_iqr': np.percentile(uncertainties, 75) - np.percentile(uncertainties, 25),
            'uncertainty_skewness': float(stats.skew(uncertainties)),
            'uncertainty_kurtosis': float(stats.kurtosis(uncertainties))
        }
    
    def _compute_calibration_errors(self, 
                                  errors: np.ndarray, 
                                  uncertainties: np.ndarray) -> Dict[str, float]:
        """Compute various calibration error metrics"""
        
        bin_info = self._create_calibration_bins(uncertainties)
        bin_boundaries = bin_info['boundaries']
        
        calibration_errors = []
        bin_sizes = []
        
        for i in range(len(bin_boundaries) - 1):
            in_bin = (uncertainties >= bin_boundaries[i]) & (uncertainties < bin_boundaries[i + 1])
            
            if i == len(bin_boundaries) - 2:
                in_bin = (uncertainties >= bin_boundaries[i]) & (uncertainties <= bin_boundaries[i + 1])
            
            if np.sum(in_bin) == 0:
                continue
            
            bin_uncertainties = uncertainties[in_bin]
            bin_errors = errors[in_bin]
            
            # Expected error based on uncertainty
            expected_error = np.mean(bin_uncertainties)
            
            # Actual error
            actual_error = np.mean(bin_errors)
            
            # Calibration error for this bin
            bin_cal_error = abs(expected_error - actual_error)
            
            calibration_errors.append(bin_cal_error)
            bin_sizes.append(len(bin_errors))
        
        if len(calibration_errors) == 0:
            return {'uce': 0.0, 'ece': 0.0, 'mce': 0.0}
        
        bin_sizes = np.array(bin_sizes)
        calibration_errors = np.array(calibration_errors)
        
        # Uniform Calibration Error (unweighted)
        uce = np.mean(calibration_errors)
        
        # Expected Calibration Error (weighted by bin size)
        total_samples = np.sum(bin_sizes)
        ece = np.sum(calibration_errors * bin_sizes) / total_samples if total_samples > 0 else 0.0
        
        # Maximum Calibration Error
        mce = np.max(calibration_errors)
        
        return {
            'uce': uce,
            'ece': ece,
            'mce': mce
        }
    
    def _analyze_overconfidence(self, 
                              errors: np.ndarray, 
                              uncertainties: np.ndarray) -> Dict[str, float]:
        """Analyze overconfidence and underconfidence patterns"""
        
        # Overconfident: uncertainty < error
        overconfident_mask = uncertainties < errors
        underconfident_mask = uncertainties > 2 * errors  # Conservative threshold
        well_calibrated_mask = ~(overconfident_mask | underconfident_mask)
        
        analysis = {
            'overconfidence_rate': np.mean(overconfident_mask),
            'underconfidence_rate': np.mean(underconfident_mask),
            'well_calibrated_rate': np.mean(well_calibrated_mask),
            'overconfidence_severity': 0.0,
            'underconfidence_severity': 0.0
        }
        
        if np.any(overconfident_mask):
            # How much underestimated uncertainty on average
            overconf_errors = errors[overconfident_mask]
            overconf_uncertainties = uncertainties[overconfident_mask]
            analysis['overconfidence_severity'] = np.mean(overconf_errors - overconf_uncertainties)
        
        if np.any(underconfident_mask):
            # How much overestimated uncertainty on average
            underconf_errors = errors[underconfident_mask]
            underconf_uncertainties = uncertainties[underconfident_mask]
            analysis['underconfidence_severity'] = np.mean(underconf_uncertainties - underconf_errors)
        
        return analysis
    
    def _analyze_uncertainty_distribution(self, uncertainties: np.ndarray) -> Dict[str, Any]:
        """Analyze the distribution of uncertainty values"""
        
        # Test for normality
        _, normality_p = stats.normaltest(uncertainties)
        
        # Test for log-normality
        log_unc = np.log(uncertainties + 1e-8)
        _, log_normality_p = stats.normaltest(log_unc)
        
        # Estimate distribution parameters
        distribution_fits = {}
        
        # Try different distributions
        distributions = ['norm', 'lognorm', 'gamma', 'beta']
        
        for dist_name in distributions:
            try:
                dist = getattr(stats, dist_name)
                if dist_name == 'beta':
                    # Beta distribution needs values in [0,1]
                    unc_normalized = (uncertainties - np.min(uncertainties)) / (np.max(uncertainties) - np.min(uncertainties) + 1e-8)
                    params = dist.fit(unc_normalized)
                else:
                    params = dist.fit(uncertainties)
                
                # Compute AIC
                if dist_name == 'beta':
                    log_likelihood = np.sum(dist.logpdf(unc_normalized, *params))
                else:
                    log_likelihood = np.sum(dist.logpdf(uncertainties, *params))
                
                aic = 2 * len(params) - 2 * log_likelihood
                
                distribution_fits[dist_name] = {
                    'params': params,
                    'log_likelihood': log_likelihood,
                    'aic': aic
                }
            except Exception as e:
                logger.warning(f"Failed to fit {dist_name} distribution: {e}")
                continue
        
        # Best fitting distribution
        best_dist = min(distribution_fits.keys(), key=lambda k: distribution_fits[k]['aic']) if distribution_fits else 'unknown'
        
        return {
            'normality_test_pvalue': normality_p,
            'log_normality_test_pvalue': log_normality_p,
            'distribution_fits': distribution_fits,
            'best_distribution': best_dist,
            'percentiles': {
                '5th': np.percentile(uncertainties, 5),
                '25th': np.percentile(uncertainties, 25),
                '50th': np.percentile(uncertainties, 50),
                '75th': np.percentile(uncertainties, 75),
                '95th': np.percentile(uncertainties, 95)
            }
        }
    
    def _isotonic_calibration(self, 
                            errors: np.ndarray, 
                            uncertainties: np.ndarray) -> Dict[str, Any]:
        """Perform isotonic calibration for post-hoc calibration"""
        
        try:
            # Sort by uncertainty
            sort_idx = np.argsort(uncertainties)
            sorted_uncertainties = uncertainties[sort_idx]
            sorted_errors = errors[sort_idx]
            
            # Isotonic regression to map uncertainty to expected error
            iso_reg = IsotonicRegression(out_of_bounds='clip')
            calibrated_errors = iso_reg.fit_transform(sorted_uncertainties, sorted_errors)
            
            # Compute calibration improvement
            original_mae = np.mean(np.abs(sorted_errors - sorted_uncertainties))
            calibrated_mae = np.mean(np.abs(sorted_errors - calibrated_errors))
            
            return {
                'calibration_function': iso_reg,
                'original_mae': original_mae,
                'calibrated_mae': calibrated_mae,
                'improvement': original_mae - calibrated_mae,
                'improvement_ratio': calibrated_mae / original_mae if original_mae > 0 else 1.0
            }
            
        except Exception as e:
            logger.warning(f"Isotonic calibration failed: {e}")
            return {}
    
    def conformal_prediction_intervals(self, 
                                     predictions: np.ndarray,
                                     uncertainties: np.ndarray,
                                     true_values: np.ndarray,
                                     alpha: float = 0.1) -> Dict[str, Any]:
        """
        Compute conformal prediction intervals
        
        Args:
            predictions: Model predictions  
            uncertainties: Model uncertainties
            true_values: Ground truth values
            alpha: Miscoverage level (1-alpha is coverage level)
            
        Returns:
            Dictionary with conformal intervals and coverage analysis
        """
        logger.info(f"Computing conformal prediction intervals with coverage {1-alpha}")
        
        valid_mask = self._get_valid_mask(predictions, uncertainties, true_values)
        pred_clean = predictions[valid_mask]
        unc_clean = uncertainties[valid_mask]
        true_clean = true_values[valid_mask]
        
        if len(pred_clean) < 10:
            logger.warning("Insufficient data for conformal prediction")
            return {}
        
        # Split data for calibration
        n_calibration = len(pred_clean) // 2
        
        # Calibration set
        cal_pred = pred_clean[:n_calibration]
        cal_unc = unc_clean[:n_calibration]
        cal_true = true_clean[:n_calibration]
        
        # Test set
        test_pred = pred_clean[n_calibration:]
        test_unc = unc_clean[n_calibration:]
        test_true = true_clean[n_calibration:]
        
        # Compute conformity scores on calibration set
        conformity_scores = np.abs(cal_true - cal_pred) / (cal_unc + 1e-8)  # Normalized absolute residuals
        
        # Compute quantile for desired coverage
        q_level = (1 - alpha) * (1 + 1/len(conformity_scores))  # Adjusted quantile
        quantile = np.percentile(conformity_scores, q_level * 100)
        
        # Construct prediction intervals for test set
        interval_width = quantile * test_unc
        lower_bounds = test_pred - interval_width
        upper_bounds = test_pred + interval_width
        
        # Evaluate coverage on test set
        coverage = np.mean((test_true >= lower_bounds) & (test_true <= upper_bounds))
        
        # Interval statistics
        avg_interval_width = np.mean(interval_width)
        interval_efficiency = avg_interval_width / np.std(test_true - test_pred)
        
        return {
            'conformal_quantile': quantile,
            'target_coverage': 1 - alpha,
            'empirical_coverage': coverage,
            'coverage_error': abs(coverage - (1 - alpha)),
            'average_interval_width': avg_interval_width,
            'interval_efficiency': interval_efficiency,
            'n_calibration': n_calibration,
            'n_test': len(test_pred)
        }
    
    def decompose_uncertainty(self, 
                            ensemble_predictions: List[np.ndarray],
                            uncertainties: List[np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Decompose uncertainty into aleatoric and epistemic components
        
        Args:
            ensemble_predictions: List of predictions from ensemble members
            uncertainties: List of uncertainty estimates from ensemble members
            
        Returns:
            Dictionary with uncertainty decomposition
        """
        if len(ensemble_predictions) < 2:
            logger.warning("Need at least 2 ensemble members for uncertainty decomposition")
            return {}
        
        # Convert to arrays
        pred_array = np.array(ensemble_predictions)  # Shape: (n_models, n_samples)
        unc_array = np.array(uncertainties)
        
        # Ensemble mean prediction
        mean_prediction = np.mean(pred_array, axis=0)
        
        # Epistemic uncertainty (model disagreement)
        epistemic_uncertainty = np.std(pred_array, axis=0)
        
        # Aleatoric uncertainty (average of individual uncertainties)
        aleatoric_uncertainty = np.mean(unc_array, axis=0)
        
        # Total uncertainty (combination)
        total_uncertainty = np.sqrt(epistemic_uncertainty**2 + aleatoric_uncertainty**2)
        
        # Uncertainty ratios
        epistemic_ratio = epistemic_uncertainty / (total_uncertainty + 1e-8)
        aleatoric_ratio = aleatoric_uncertainty / (total_uncertainty + 1e-8)
        
        return {
            'epistemic_uncertainty': epistemic_uncertainty,
            'aleatoric_uncertainty': aleatoric_uncertainty,
            'total_uncertainty': total_uncertainty,
            'epistemic_ratio': epistemic_ratio,
            'aleatoric_ratio': aleatoric_ratio,
            'mean_prediction': mean_prediction
        }
    
    def plot_reliability_diagram(self, 
                                model_name: str, 
                                save_path: str = None,
                                figsize: Tuple[int, int] = (10, 8)):
        """
        Plot reliability diagram for a calibrated model
        
        Args:
            model_name: Name of the model to plot
            save_path: Optional path to save the plot
            figsize: Figure size tuple
        """
        if model_name not in self.calibration_results:
            logger.error(f"No calibration results found for {model_name}")
            return None
        
        try:
            import matplotlib.pyplot as plt
            
            results = self.calibration_results[model_name]
            reliability = results['reliability_diagram']
            
            if len(reliability['bin_centers']) == 0:
                logger.warning("No reliability data to plot")
                return None
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
            fig.suptitle(f'Uncertainty Calibration Analysis: {model_name}', fontsize=14)
            
            # 1. Reliability diagram
            predicted = reliability['predicted_confidence']
            observed = reliability['observed_accuracy']
            counts = reliability['bin_counts']
            
            ax1.scatter(predicted, observed, s=np.array(counts)/10, alpha=0.7)
            ax1.plot([0, 1], [0, 1], 'r--', label='Perfect calibration')
            ax1.set_xlabel('Predicted Confidence')
            ax1.set_ylabel('Observed Accuracy')
            ax1.set_title(f'Reliability Diagram (ECE: {reliability.get("ece", 0):.3f})')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Coverage probability
            coverage = results['coverage_probabilities']
            levels = [cl for cl in self.confidence_levels if f'coverage_{cl}' in coverage]
            empirical_coverage = [coverage[f'coverage_{cl}'] for cl in levels]
            
            ax2.plot(levels, levels, 'r--', label='Perfect coverage')
            ax2.plot(levels, empirical_coverage, 'bo-', label='Empirical coverage')
            ax2.set_xlabel('Target Coverage')
            ax2.set_ylabel('Empirical Coverage')
            ax2.set_title('Coverage Probability')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 3. Error-uncertainty correlation
            error_corr = results['error_uncertainty_correlation']
            ax3.bar(['Pearson', 'Spearman', 'Kendall'], 
                   [error_corr['pearson'], error_corr['spearman'], error_corr['kendall']])
            ax3.set_ylabel('Correlation')
            ax3.set_title('Error-Uncertainty Correlation')
            ax3.grid(True, alpha=0.3)
            
            # 4. Overconfidence analysis
            overconf = results['overconfidence_analysis']
            categories = ['Overconfident', 'Well Calibrated', 'Underconfident']
            rates = [overconf['overconfidence_rate'], overconf['well_calibrated_rate'], 
                    overconf['underconfidence_rate']]
            colors = ['red', 'green', 'blue']
            
            ax4.pie(rates, labels=categories, colors=colors, autopct='%1.1f%%')
            ax4.set_title('Confidence Analysis')
            
            plt.tight_layout()
            
            if save_path:
                fig.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Reliability diagram saved to {save_path}")
            
            return fig
            
        except ImportError:
            logger.warning("Matplotlib not available for plotting")
            return None
        except Exception as e:
            logger.error(f"Error creating reliability diagram: {e}")
            return None
    
    def generate_calibration_report(self, save_path: str = None) -> str:
        """
        Generate comprehensive calibration report
        
        Args:
            save_path: Optional path to save the report
            
        Returns:
            String containing the calibration report
        """
        logger.info("Generating calibration report...")
        
        report = []
        report.append("# SALAHKAAR: Uncertainty Calibration Report\n")
        report.append(f"Generated on: {pd.Timestamp.now()}\n\n")
        
        if not self.calibration_results:
            report.append("No calibration results available.\n")
            return "".join(report)
        
        # Summary table
        report.append("## Calibration Summary\n\n")
        report.append("| Model | ECE | MCE | Coverage Dev | Error-Unc Corr | Overconf Rate |\n")
        report.append("|-------|-----|-----|--------------|----------------|---------------|\n")
        
        for model_name, results in self.calibration_results.items():
            reliability = results.get('reliability_diagram', {})
            coverage = results.get('coverage_probabilities', {})
            correlation = results.get('error_uncertainty_correlation', {})
            overconf = results.get('overconfidence_analysis', {})
            
            ece = reliability.get('ece', 0)
            mce = reliability.get('mce', 0)
            mean_cov_dev = coverage.get('mean_coverage_deviation', 0)
            pearson_corr = correlation.get('pearson', 0)
            overconf_rate = overconf.get('overconfidence_rate', 0)
            
            report.append(f"| {model_name} | {ece:.3f} | {mce:.3f} | {mean_cov_dev:.3f} | {pearson_corr:.3f} | {overconf_rate:.3f} |\n")
        
        report.append("\n## Detailed Analysis\n\n")
        
        for model_name, results in self.calibration_results.items():
            report.append(f"### {model_name}\n\n")
            
            # Basic stats
            report.append(f"**Samples analyzed**: {results.get('n_samples', 0)}\n\n")
            
            # Reliability metrics
            reliability = results.get('reliability_diagram', {})
            if reliability:
                report.append("**Reliability Metrics**:\n")
                report.append(f"- Expected Calibration Error (ECE): {reliability.get('ece', 0):.4f}\n")
                report.append(f"- Maximum Calibration Error (MCE): {reliability.get('mce', 0):.4f}\n")
                report.append(f"- Brier Reliability: {reliability.get('brier_reliability', 0):.4f}\n\n")
            
            # Coverage analysis
            coverage = results.get('coverage_probabilities', {})
            if coverage:
                report.append("**Coverage Analysis**:\n")
                for level in self.confidence_levels:
                    if f'coverage_{level}' in coverage:
                        empirical = coverage[f'coverage_{level}']
                        deviation = coverage[f'coverage_deviation_{level}']
                        report.append(f"- {level*100:.0f}% level: {empirical:.3f} (deviation: {deviation:.3f})\n")
                report.append("\n")
            
            # Correlation analysis
            correlation = results.get('error_uncertainty_correlation', {})
            if correlation:
                report.append("**Error-Uncertainty Correlation**:\n")
                report.append(f"- Pearson: {correlation.get('pearson', 0):.3f} (p={correlation.get('pearson_pvalue', 1):.3f})\n")
                report.append(f"- Spearman: {correlation.get('spearman', 0):.3f} (p={correlation.get('spearman_pvalue', 1):.3f})\n\n")
            
            # Overconfidence analysis
            overconf = results.get('overconfidence_analysis', {})
            if overconf:
                report.append("**Confidence Analysis**:\n")
                report.append(f"- Overconfidence rate: {overconf.get('overconfidence_rate', 0):.3f}\n")
                report.append(f"- Well-calibrated rate: {overconf.get('well_calibrated_rate', 0):.3f}\n")
                report.append(f"- Underconfidence rate: {overconf.get('underconfidence_rate', 0):.3f}\n")
                report.append(f"- Overconfidence severity: {overconf.get('overconfidence_severity', 0):.4f}\n\n")
        
        # Recommendations
        report.append("## Recommendations\n\n")
        
        best_calibrated = min(self.calibration_results.items(), 
                            key=lambda x: x[1].get('reliability_diagram', {}).get('ece', 1))
        
        report.append(f"**Best Calibrated Model**: {best_calibrated[0]} (ECE: {best_calibrated[1].get('reliability_diagram', {}).get('ece', 0):.4f})\n\n")
        
        report.append("**Calibration Improvement Strategies**:\n")
        report.append("1. Use post-hoc calibration methods (Platt scaling, isotonic regression)\n")
        report.append("2. Increase ensemble diversity to improve epistemic uncertainty estimation\n")
        report.append("3. Collect more calibration data for better uncertainty estimation\n")
        report.append("4. Consider temperature scaling for neural network components\n\n")
        
        report_text = "".join(report)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            logger.info(f"Calibration report saved to {save_path}")
        
        return report_text