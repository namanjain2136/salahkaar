"""
SALAHKAAR: Bayesian Model Averaging for Structural Uncertainty
Implements BMA framework for probabilistic weighting of ensemble members
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional, Any
import logging
from sklearn.base import BaseEstimator
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

logger = logging.getLogger(__name__)

class BayesianModelAveraging:
    """
    Bayesian Model Averaging for SALAHKAAR's ensemble symbolic regression
    
    This class implements:
    - Bayesian posterior computation for model weights
    - Model likelihood estimation based on performance
    - Prior specification and updating
    - Ensemble prediction with uncertainty quantification
    """
    
    def __init__(self, 
                 prior_type: str = "uniform",
                 prior_params: Dict = None,
                 likelihood_method: str = "gaussian",
                 temperature: float = 1.0,
                 min_weight: float = 1e-6):
        """
        Initialize Bayesian Model Averaging
        
        Args:
            prior_type: Type of prior distribution ("uniform", "dirichlet", "exponential")
            prior_params: Parameters for prior distribution
            likelihood_method: Method for computing likelihood ("gaussian", "laplace", "student_t")
            temperature: Temperature parameter for likelihood (higher = more uniform weights)
            min_weight: Minimum weight threshold to prevent numerical issues
        """
        self.prior_type = prior_type
        self.prior_params = prior_params or {}
        self.likelihood_method = likelihood_method
        self.temperature = temperature
        self.min_weight = min_weight
        
        self.model_weights = {}
        self.model_posteriors = {}
        self.evidence_history = []
        self.weight_history = []
        
        logger.info(f"BMA initialized with {prior_type} prior and {likelihood_method} likelihood")
    
    def compute_model_likelihood(self, 
                                predictions: np.ndarray, 
                                true_values: np.ndarray,
                                model_complexity: int = None) -> float:
        """
        Compute likelihood of model given data
        
        Args:
            predictions: Model predictions
            true_values: Ground truth values
            model_complexity: Model complexity (for complexity penalty)
            
        Returns:
            Log-likelihood of the model
        """
        # Remove NaN values
        valid_mask = ~(np.isnan(predictions) | np.isnan(true_values))
        if not np.any(valid_mask):
            return -np.inf
            
        y_pred = predictions[valid_mask]
        y_true = true_values[valid_mask]
        
        if len(y_pred) == 0:
            return -np.inf
        
        # Compute residuals
        residuals = y_true - y_pred
        
        try:
            if self.likelihood_method == "gaussian":
                # Gaussian likelihood with MLE for variance
                sigma_hat = np.std(residuals) + 1e-8  # Add small epsilon
                log_likelihood = -0.5 * len(y_pred) * np.log(2 * np.pi * sigma_hat**2)
                log_likelihood -= 0.5 * np.sum(residuals**2) / (sigma_hat**2)
                
            elif self.likelihood_method == "laplace":
                # Laplace likelihood (more robust to outliers)
                scale = np.mean(np.abs(residuals)) + 1e-8
                log_likelihood = -len(y_pred) * np.log(2 * scale)
                log_likelihood -= np.sum(np.abs(residuals)) / scale
                
            elif self.likelihood_method == "student_t":
                # Student's t-distribution (heavy tails)
                df = max(3, len(y_pred) // 10)  # Degrees of freedom
                scale = np.std(residuals) + 1e-8
                log_likelihood = np.sum(stats.t.logpdf(residuals / scale, df=df))
                log_likelihood -= len(y_pred) * np.log(scale)
                
            else:
                raise ValueError(f"Unknown likelihood method: {self.likelihood_method}")
            
            # Apply temperature scaling
            log_likelihood /= self.temperature
            
            # Complexity penalty (MDL-style)
            if model_complexity is not None:
                complexity_penalty = 0.5 * model_complexity * np.log(len(y_pred))
                log_likelihood -= complexity_penalty
            
            return log_likelihood if np.isfinite(log_likelihood) else -1e10
            
        except Exception as e:
            logger.warning(f"Error computing likelihood: {e}")
            return -1e10
    
    def compute_prior_weight(self, model_id: str, n_models: int) -> float:
        """
        Compute prior weight for a model
        
        Args:
            model_id: Identifier for the model
            n_models: Total number of models
            
        Returns:
            Prior weight (log scale)
        """
        if self.prior_type == "uniform":
            return -np.log(n_models)  # Uniform prior
            
        elif self.prior_type == "dirichlet":
            # Dirichlet prior with concentration parameter
            alpha = self.prior_params.get("alpha", 1.0)
            return (alpha - 1) * np.log(1/n_models)
            
        elif self.prior_type == "exponential":
            # Exponential prior (favors simpler models)
            rate = self.prior_params.get("rate", 1.0)
            model_complexity = self.prior_params.get(f"complexity_{model_id}", 10)
            return -rate * model_complexity - np.log(rate)
            
        else:
            logger.warning(f"Unknown prior type: {self.prior_type}, using uniform")
            return -np.log(n_models)
    
    def update_model_weights(self, 
                           model_performances: Dict[str, Dict],
                           true_values: np.ndarray) -> Dict[str, float]:
        """
        Update model weights using Bayesian model averaging
        
        Args:
            model_performances: Dict mapping model_id to performance metrics
                              Must contain 'predictions' and optionally 'complexity'
            true_values: Ground truth values
            
        Returns:
            Dictionary mapping model_id to normalized weights
        """
        logger.info(f"Updating BMA weights for {len(model_performances)} models")
        
        if len(model_performances) == 0:
            return {}
        
        model_ids = list(model_performances.keys())
        n_models = len(model_ids)
        
        log_weights = {}
        
        for model_id in model_ids:
            model_data = model_performances[model_id]
            predictions = model_data['predictions']
            complexity = model_data.get('complexity', None)
            
            # Compute likelihood
            log_likelihood = self.compute_model_likelihood(
                predictions, true_values, complexity
            )
            
            # Compute prior
            log_prior = self.compute_prior_weight(model_id, n_models)
            
            # Posterior (log scale)
            log_posterior = log_likelihood + log_prior
            log_weights[model_id] = log_posterior
        
        # Normalize weights (convert to probability scale)
        max_log_weight = max(log_weights.values())
        
        # Subtract max for numerical stability
        normalized_log_weights = {
            model_id: weight - max_log_weight 
            for model_id, weight in log_weights.items()
        }
        
        # Convert to probability scale
        weights = {
            model_id: np.exp(log_weight)
            for model_id, log_weight in normalized_log_weights.items()
        }
        
        # Normalize to sum to 1
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {
                model_id: max(weight / total_weight, self.min_weight)
                for model_id, weight in weights.items()
            }
            
            # Renormalize after applying minimum weights
            total_weight = sum(weights.values())
            weights = {
                model_id: weight / total_weight
                for model_id, weight in weights.items()
            }
        else:
            # Fallback to uniform weights
            uniform_weight = 1.0 / n_models
            weights = {model_id: uniform_weight for model_id in model_ids}
        
        # Store results
        self.model_weights = weights
        self.model_posteriors = log_weights
        self.weight_history.append(weights.copy())
        
        logger.info(f"Weight update completed. Top model: {max(weights, key=weights.get)} "
                   f"(weight: {weights[max(weights, key=weights.get)]:.4f})")
        
        return weights
    
    def predict_ensemble(self, 
                        model_predictions: Dict[str, np.ndarray],
                        model_uncertainties: Dict[str, np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make ensemble predictions using BMA weights
        
        Args:
            model_predictions: Dict mapping model_id to predictions
            model_uncertainties: Dict mapping model_id to uncertainties (optional)
            
        Returns:
            Tuple of (ensemble_predictions, ensemble_uncertainties)
        """
        if not self.model_weights:
            logger.warning("No model weights available, using uniform weighting")
            n_models = len(model_predictions)
            self.model_weights = {model_id: 1.0/n_models for model_id in model_predictions.keys()}
        
        # Align models with weights
        common_models = set(model_predictions.keys()) & set(self.model_weights.keys())
        if len(common_models) == 0:
            raise ValueError("No common models between predictions and weights")
        
        # Get prediction arrays
        pred_arrays = []
        weights = []
        unc_arrays = []
        
        for model_id in common_models:
            predictions = model_predictions[model_id]
            weight = self.model_weights[model_id]
            
            if len(predictions) > 0 and not np.all(np.isnan(predictions)):
                pred_arrays.append(predictions)
                weights.append(weight)
                
                if model_uncertainties and model_id in model_uncertainties:
                    unc_arrays.append(model_uncertainties[model_id])
                else:
                    # Default uncertainty based on prediction variance
                    unc_arrays.append(np.ones_like(predictions) * np.std(predictions))
        
        if len(pred_arrays) == 0:
            logger.error("No valid predictions available")
            return np.array([]), np.array([])
        
        # Convert to arrays
        predictions_matrix = np.array(pred_arrays)
        weights_array = np.array(weights)
        uncertainties_matrix = np.array(unc_arrays)
        
        # Normalize weights
        weights_array = weights_array / np.sum(weights_array)
        
        # Weighted ensemble prediction
        ensemble_prediction = np.average(predictions_matrix, axis=0, weights=weights_array)
        
        # Ensemble uncertainty (combination of aleatoric and epistemic)
        if len(unc_arrays) > 0:
            # Aleatoric uncertainty (weighted average of individual uncertainties)
            aleatoric_uncertainty = np.average(uncertainties_matrix, axis=0, weights=weights_array)
            
            # Epistemic uncertainty (disagreement between models)
            model_disagreement = np.average(
                (predictions_matrix - ensemble_prediction)**2, 
                axis=0, weights=weights_array
            )
            epistemic_uncertainty = np.sqrt(model_disagreement)
            
            # Total uncertainty
            ensemble_uncertainty = np.sqrt(aleatoric_uncertainty**2 + epistemic_uncertainty**2)
        else:
            # Fallback uncertainty based on model disagreement
            ensemble_uncertainty = np.std(predictions_matrix, axis=0)
        
        return ensemble_prediction, ensemble_uncertainty
    
    def compute_model_evidence(self, 
                             model_performances: Dict[str, Dict],
                             true_values: np.ndarray) -> Dict[str, float]:
        """
        Compute marginal likelihood (evidence) for each model
        
        Args:
            model_performances: Model performance data
            true_values: Ground truth values
            
        Returns:
            Dictionary mapping model_id to log evidence
        """
        evidence = {}
        
        for model_id, model_data in model_performances.items():
            predictions = model_data['predictions']
            complexity = model_data.get('complexity', None)
            
            # For simplicity, use likelihood as evidence approximation
            # In practice, would integrate over parameter space
            log_likelihood = self.compute_model_likelihood(
                predictions, true_values, complexity
            )
            
            log_prior = self.compute_prior_weight(model_id, len(model_performances))
            
            evidence[model_id] = log_likelihood + log_prior
        
        self.evidence_history.append(evidence.copy())
        return evidence
    
    def get_weight_statistics(self) -> Dict[str, Any]:
        """
        Compute statistics about model weights
        
        Returns:
            Dictionary containing weight statistics
        """
        if not self.model_weights:
            return {}
        
        weights = np.array(list(self.model_weights.values()))
        model_ids = list(self.model_weights.keys())
        
        stats = {
            'n_models': len(weights),
            'weight_entropy': -np.sum(weights * np.log(weights + 1e-10)),
            'effective_n_models': 1.0 / np.sum(weights**2),  # Inverse Simpson index
            'max_weight': np.max(weights),
            'min_weight': np.min(weights),
            'weight_variance': np.var(weights),
            'top_model': model_ids[np.argmax(weights)],
            'top_weight': np.max(weights)
        }
        
        # Weight concentration (how concentrated the weights are)
        uniform_entropy = np.log(len(weights))
        stats['weight_concentration'] = 1.0 - stats['weight_entropy'] / uniform_entropy
        
        return stats
    
    def plot_weight_evolution(self, save_path: str = None):
        """
        Plot evolution of model weights over time
        
        Args:
            save_path: Optional path to save the plot
        """
        if len(self.weight_history) < 2:
            logger.warning("Insufficient weight history for plotting")
            return None
        
        try:
            import matplotlib.pyplot as plt
            
            # Extract weight histories
            model_ids = list(self.weight_history[0].keys())
            n_updates = len(self.weight_history)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            for model_id in model_ids:
                weights = [update[model_id] for update in self.weight_history]
                ax.plot(range(n_updates), weights, label=model_id, marker='o')
            
            ax.set_xlabel('Update Iteration')
            ax.set_ylabel('Model Weight')
            ax.set_title('Evolution of BMA Model Weights')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            if save_path:
                fig.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Weight evolution plot saved to {save_path}")
            
            return fig
            
        except ImportError:
            logger.warning("Matplotlib not available for plotting")
            return None
    
    def save_bma_state(self, filepath: str):
        """Save BMA state to file"""
        import pickle
        
        state = {
            'model_weights': self.model_weights,
            'model_posteriors': self.model_posteriors,
            'evidence_history': self.evidence_history,
            'weight_history': self.weight_history,
            'prior_type': self.prior_type,
            'prior_params': self.prior_params,
            'likelihood_method': self.likelihood_method,
            'temperature': self.temperature
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"BMA state saved to {filepath}")
    
    def load_bma_state(self, filepath: str):
        """Load BMA state from file"""
        import pickle
        
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        
        self.model_weights = state['model_weights']
        self.model_posteriors = state['model_posteriors']
        self.evidence_history = state['evidence_history']
        self.weight_history = state['weight_history']
        self.prior_type = state['prior_type']
        self.prior_params = state['prior_params']
        self.likelihood_method = state['likelihood_method']
        self.temperature = state['temperature']
        
        logger.info(f"BMA state loaded from {filepath}")


class OnlineBayesianModelAveraging(BayesianModelAveraging):
    """
    Online version of BMA for streaming data
    
    Extends base BMA with:
    - Exponential forgetting for concept drift adaptation
    - Streaming weight updates
    - Dynamic model inclusion/exclusion
    """
    
    def __init__(self, 
                 forgetting_factor: float = 0.95,
                 adaptation_threshold: float = 0.1,
                 **kwargs):
        """
        Initialize Online BMA
        
        Args:
            forgetting_factor: Exponential forgetting factor (0-1)
            adaptation_threshold: Threshold for triggering adaptation
        """
        super().__init__(**kwargs)
        self.forgetting_factor = forgetting_factor
        self.adaptation_threshold = adaptation_threshold
        self.cumulative_log_likelihood = {}
        self.batch_count = 0
        
        logger.info(f"Online BMA initialized with forgetting factor {forgetting_factor}")
    
    def update_streaming_weights(self, 
                               batch_predictions: Dict[str, np.ndarray],
                               batch_true_values: np.ndarray) -> Dict[str, float]:
        """
        Update weights with streaming data batch
        
        Args:
            batch_predictions: Model predictions for current batch
            batch_true_values: True values for current batch
            
        Returns:
            Updated model weights
        """
        self.batch_count += 1
        
        # Decay previous cumulative likelihoods
        for model_id in self.cumulative_log_likelihood:
            self.cumulative_log_likelihood[model_id] *= self.forgetting_factor
        
        # Add new batch likelihoods
        current_likelihoods = {}
        for model_id, predictions in batch_predictions.items():
            batch_likelihood = self.compute_model_likelihood(predictions, batch_true_values)
            current_likelihoods[model_id] = batch_likelihood
            
            if model_id not in self.cumulative_log_likelihood:
                self.cumulative_log_likelihood[model_id] = 0.0
            
            self.cumulative_log_likelihood[model_id] += batch_likelihood
        
        # Update weights based on cumulative likelihoods
        model_performances = {
            model_id: {'predictions': pred, 'log_likelihood': self.cumulative_log_likelihood[model_id]}
            for model_id, pred in batch_predictions.items()
        }
        
        weights = self._compute_weights_from_likelihoods()
        
        # Check for concept drift
        self._detect_concept_drift(current_likelihoods)
        
        self.model_weights = weights
        self.weight_history.append(weights.copy())
        
        return weights
    
    def _compute_weights_from_likelihoods(self) -> Dict[str, float]:
        """Compute weights from cumulative log-likelihoods"""
        
        if not self.cumulative_log_likelihood:
            return {}
        
        # Normalize likelihoods
        max_likelihood = max(self.cumulative_log_likelihood.values())
        normalized_likelihoods = {
            model_id: likelihood - max_likelihood
            for model_id, likelihood in self.cumulative_log_likelihood.items()
        }
        
        # Convert to weights
        weights = {
            model_id: np.exp(likelihood)
            for model_id, likelihood in normalized_likelihoods.items()
        }
        
        # Normalize
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {model_id: weight / total_weight for model_id, weight in weights.items()}
        
        return weights
    
    def _detect_concept_drift(self, current_likelihoods: Dict[str, float]):
        """Detect concept drift based on likelihood changes"""
        
        if len(self.weight_history) < 2:
            return
        
        # Compare current batch performance with historical average
        prev_weights = self.weight_history[-1]
        
        # Compute weight change magnitude
        weight_change = 0.0
        for model_id in current_likelihoods:
            if model_id in prev_weights and model_id in self.model_weights:
                change = abs(self.model_weights.get(model_id, 0) - prev_weights[model_id])
                weight_change += change
        
        if weight_change > self.adaptation_threshold:
            logger.info(f"Concept drift detected (change: {weight_change:.4f})")
            # Could trigger model retraining or other adaptation strategies