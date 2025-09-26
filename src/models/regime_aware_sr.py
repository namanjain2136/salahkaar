"""
SALAHKAAR: Regime-Aware Structural Uncertainty Enhancement
Implements market regime detection and regime-specific symbolic regression
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from typing import Dict, List, Tuple, Optional
import logging
from ..core.symbolic_regression import MultiScaleSymbolicRegressor

logger = logging.getLogger(__name__)

class RegimeAwareSALAHKAAR:
    """
    SALAHKAAR's Regime-aware structural uncertainty quantification
    
    This class extends SALAHKAAR with:
    - Hidden Markov Model-based regime detection
    - Regime-specific symbolic regression models
    - Regime transition uncertainty quantification
    - Cross-regime stability analysis
    """
    
    def __init__(self, 
                 n_regimes: int = 3,
                 base_sr_config: Dict = None,
                 hmm_covariance_type: str = "full",
                 random_seed: int = 42):
        
        self.n_regimes = n_regimes
        self.regime_model = GaussianHMM(
            n_components=n_regimes, 
            covariance_type=hmm_covariance_type,
            random_state=random_seed
        )
        self.regime_sr_models = {}
        self.base_sr_config = base_sr_config or {}
        self.regime_labels = {}
        self.transition_uncertainty = {}
        self.random_seed = random_seed
        
        logger.info(f"SALAHKAAR Regime-Aware module initialized with {n_regimes} regimes")
        
    def detect_regimes(self, market_data: pd.DataFrame) -> np.ndarray:
        """
        Detect market regimes using Hidden Markov Model
        
        Args:
            market_data: DataFrame with market features
            
        Returns:
            Array of regime labels for each time point
        """
        logger.info("Detecting market regimes using HMM...")
        
        # Features for regime detection (volatility, returns, volume)
        features = []
        
        if 'price_return' in market_data.columns:
            features.append(market_data['price_return'].values)
        if 'volatility' in market_data.columns:
            features.append(market_data['volatility'].values)
        if 'volume_change' in market_data.columns:
            features.append(market_data['volume_change'].values)
            
        if not features:
            logger.error("No suitable features found for regime detection")
            return np.zeros(len(market_data))
            
        features_matrix = np.column_stack(features)
        
        # Remove NaN values
        valid_mask = ~np.isnan(features_matrix).any(axis=1)
        features_clean = features_matrix[valid_mask]
        
        if len(features_clean) < self.n_regimes * 10:  # Need minimum samples per regime
            logger.warning(f"Insufficient data for {self.n_regimes} regimes, using single regime")
            return np.zeros(len(market_data))
        
        try:
            # Fit HMM
            self.regime_model.fit(features_clean)
            
            # Predict regimes for all data
            regimes = np.full(len(market_data), -1)
            regimes[valid_mask] = self.regime_model.predict(features_clean)
            
            # Label regimes based on characteristics
            self._label_regimes(features_clean, regimes[valid_mask])
            
            logger.info(f"Detected {len(np.unique(regimes[regimes >= 0]))} distinct regimes")
            return regimes
            
        except Exception as e:
            logger.error(f"Error in regime detection: {e}")
            return np.zeros(len(market_data))
    
    def _label_regimes(self, features: np.ndarray, regimes: np.ndarray):
        """Label regimes based on their characteristics"""
        
        self.regime_labels = {}
        
        for regime in range(self.n_regimes):
            regime_mask = (regimes == regime)
            if np.sum(regime_mask) == 0:
                continue
                
            regime_features = features[regime_mask]
            
            # Compute regime characteristics
            if regime_features.shape[1] >= 2:  # Have volatility
                avg_volatility = np.mean(regime_features[:, 1])
                avg_return = np.mean(regime_features[:, 0]) if regime_features.shape[1] > 0 else 0
                
                # Label based on volatility and returns
                if avg_volatility > np.percentile(features[:, 1], 75):
                    label = "High_Volatility"
                elif avg_volatility < np.percentile(features[:, 1], 25):
                    label = "Low_Volatility"
                else:
                    label = "Medium_Volatility"
                    
                if avg_return > 0.001:
                    label += "_Bull"
                elif avg_return < -0.001:
                    label += "_Bear"
                else:
                    label += "_Neutral"
            else:
                label = f"Regime_{regime}"
                
            self.regime_labels[regime] = label
            
        logger.info(f"Regime labels: {self.regime_labels}")
    
    def fit_regime_specific_models(self, 
                                  market_data: pd.DataFrame, 
                                  target: pd.Series,
                                  regimes: np.ndarray):
        """
        Fit separate SALAHKAAR models for each market regime
        
        Args:
            market_data: Market features DataFrame
            target: Target variable (e.g., future returns)
            regimes: Regime labels for each time point
        """
        logger.info("Fitting regime-specific SALAHKAAR models...")
        
        for regime in range(self.n_regimes):
            regime_mask = (regimes == regime)
            regime_size = np.sum(regime_mask)
            
            if regime_size < 50:  # Skip regimes with too few samples
                logger.warning(f"Regime {regime} has only {regime_size} samples, skipping...")
                continue
            
            logger.info(f"Training regime {regime} ({self.regime_labels.get(regime, f'Regime_{regime}')}) with {regime_size} samples")
            
            # Extract regime-specific data
            regime_data = market_data[regime_mask].copy()
            regime_target = target[regime_mask]
            
            # Initialize SALAHKAAR for this regime
            regime_sr = MultiScaleSymbolicRegressor(**self.base_sr_config)
            
            # Prepare multi-scale data for regime
            try:
                regime_multiscale_data = regime_sr.prepare_multiscale_data(regime_data)
                
                # Train models at each scale
                for scale, scale_data in regime_multiscale_data.items():
                    if len(scale_data) < 20:
                        logger.warning(f"Insufficient data for regime {regime} at scale {scale}")
                        continue
                        
                    # Prepare features for this scale
                    scale_features = []
                    feature_names = ['price_return', 'volume_change', 'volatility', 'rsi', 'macd']
                    
                    for feature in feature_names:
                        if feature in scale_data.columns:
                            scale_features.append(scale_data[feature].values)
                        else:
                            # Create dummy feature if missing
                            scale_features.append(np.zeros(len(scale_data)))
                    
                    scale_X = np.column_stack(scale_features)
                    
                    # Target is next period return
                    scale_y = scale_data['price_return'].shift(-1).values[:-1]
                    scale_X = scale_X[:-1]  # Align with target
                    
                    # Remove NaN
                    valid = ~(np.isnan(scale_X).any(axis=1) | np.isnan(scale_y))
                    if np.sum(valid) < 15:
                        logger.warning(f"Too few valid samples for regime {regime} at scale {scale}")
                        continue
                        
                    scale_X_clean = scale_X[valid]
                    scale_y_clean = scale_y[valid]
                    
                    # Fit ensemble for this regime and scale
                    regime_sr.fit_ensemble_at_scale(scale, scale_X_clean, scale_y_clean)
                
                # Compute structural uncertainty for this regime
                regime_sr.compute_structural_uncertainty()
                
                self.regime_sr_models[regime] = regime_sr
                logger.info(f"Successfully trained regime {regime} model")
                
            except Exception as e:
                logger.error(f"Error training regime {regime}: {e}")
                continue
    
    def compute_regime_transition_uncertainty(self, 
                                            market_data: pd.DataFrame) -> Dict:
        """
        Compute uncertainty related to regime transitions
        
        Args:
            market_data: Market data DataFrame
            
        Returns:
            Dictionary containing transition uncertainty metrics
        """
        logger.info("Computing regime transition uncertainty...")
        
        regimes = self.detect_regimes(market_data)
        
        # Identify transition points
        transitions = np.diff(regimes)
        transition_indices = np.where(transitions != 0)[0]
        
        if len(transition_indices) == 0:
            logger.info("No regime transitions detected")
            return {}
        
        # Analyze prediction uncertainty around transitions
        transition_uncertainty = {}
        
        for idx in transition_indices:
            if idx < 5 or idx > len(market_data) - 6:
                continue  # Skip transitions too close to boundaries
                
            window_start = max(0, idx - 2)
            window_end = min(len(market_data), idx + 3)
            
            window_data = market_data.iloc[window_start:window_end]
            
            # Get predictions from both regimes around transition
            old_regime = regimes[idx]
            new_regime = regimes[idx + 1]
            
            if (old_regime in self.regime_sr_models and 
                new_regime in self.regime_sr_models and
                old_regime != new_regime):
                
                # Prepare features for prediction
                feature_names = ['price_return', 'volume_change', 'volatility', 'rsi', 'macd']
                features = []
                
                for feature in feature_names:
                    if feature in window_data.columns:
                        features.append(window_data[feature].values)
                    else:
                        features.append(np.zeros(len(window_data)))
                
                X = np.column_stack(features)
                
                # Remove NaN rows
                valid_mask = ~np.isnan(X).any(axis=1)
                if np.sum(valid_mask) == 0:
                    continue
                    
                X_clean = X[valid_mask]
                
                try:
                    # Get predictions from both regime models
                    old_pred, old_unc = self.regime_sr_models[old_regime].predict_with_uncertainty(X_clean)
                    new_pred, new_unc = self.regime_sr_models[new_regime].predict_with_uncertainty(X_clean)
                    
                    # Compute disagreement between regime models
                    regime_disagreement = np.mean(np.abs(old_pred - new_pred))
                    combined_uncertainty = np.mean(old_unc + new_unc)
                    
                    transition_uncertainty[idx] = {
                        'regime_disagreement': regime_disagreement,
                        'combined_uncertainty': combined_uncertainty,
                        'old_regime': int(old_regime),
                        'new_regime': int(new_regime),
                        'old_regime_label': self.regime_labels.get(old_regime, f"Regime_{old_regime}"),
                        'new_regime_label': self.regime_labels.get(new_regime, f"Regime_{new_regime}")
                    }
                    
                except Exception as e:
                    logger.warning(f"Error computing transition uncertainty at {idx}: {e}")
                    continue
        
        self.transition_uncertainty = transition_uncertainty
        logger.info(f"Computed transition uncertainty for {len(transition_uncertainty)} transitions")
        return transition_uncertainty
    
    def predict_with_regime_uncertainty(self, 
                                      market_data: pd.DataFrame) -> Tuple[np.ndarray, Dict]:
        """
        Make predictions incorporating regime uncertainty
        
        Args:
            market_data: Market data for prediction
            
        Returns:
            Tuple of (predictions, uncertainty_breakdown)
        """
        logger.info("Making predictions with regime uncertainty...")
        
        # Detect current regimes
        current_regimes = self.detect_regimes(market_data)
        
        # Prepare features
        feature_names = ['price_return', 'volume_change', 'volatility', 'rsi', 'macd']
        features = []
        
        for feature in feature_names:
            if feature in market_data.columns:
                features.append(market_data[feature].values)
            else:
                features.append(np.zeros(len(market_data)))
        
        X = np.column_stack(features)
        
        predictions = np.zeros(len(market_data))
        uncertainty_breakdown = {
            'regime_uncertainty': np.zeros(len(market_data)),
            'structural_uncertainty': np.zeros(len(market_data)),
            'regime_predictions': {}
        }
        
        # Get predictions from each regime model
        for regime, sr_model in self.regime_sr_models.items():
            try:
                # Handle NaN values
                valid_mask = ~np.isnan(X).any(axis=1)
                if not np.any(valid_mask):
                    continue
                    
                X_valid = X[valid_mask]
                regime_pred_valid, regime_unc_valid = sr_model.predict_with_uncertainty(X_valid)
                
                # Fill predictions for valid indices
                regime_pred = np.zeros(len(market_data))
                regime_unc = np.ones(len(market_data))
                
                regime_pred[valid_mask] = regime_pred_valid
                regime_unc[valid_mask] = regime_unc_valid
                
                uncertainty_breakdown['regime_predictions'][regime] = {
                    'predictions': regime_pred,
                    'uncertainty': regime_unc,
                    'label': self.regime_labels.get(regime, f"Regime_{regime}")
                }
                
            except Exception as e:
                logger.warning(f"Error getting predictions from regime {regime}: {e}")
                continue
        
        # Compute regime probabilities for each time point
        try:
            valid_mask = ~np.isnan(X).any(axis=1)
            if np.any(valid_mask):
                regime_probs = self.regime_model.predict_proba(X[valid_mask])
            else:
                regime_probs = np.ones((1, self.n_regimes)) / self.n_regimes
        except:
            regime_probs = np.ones((np.sum(valid_mask), self.n_regimes)) / self.n_regimes
        
        # Weighted predictions based on regime probabilities
        prob_idx = 0
        for i in range(len(market_data)):
            if np.isnan(X[i]).any():
                predictions[i] = 0
                uncertainty_breakdown['regime_uncertainty'][i] = 1.0
                uncertainty_breakdown['structural_uncertainty'][i] = 1.0
                continue
            
            if prob_idx < len(regime_probs):
                regime_prob = regime_probs[prob_idx]
                prob_idx += 1
                
                # Weighted prediction across regimes
                weighted_pred = 0
                weighted_unc = 0
                total_weight = 0
                
                for regime, prob in enumerate(regime_prob):
                    if regime in self.regime_sr_models and regime in uncertainty_breakdown['regime_predictions']:
                        regime_predictions = uncertainty_breakdown['regime_predictions'][regime]
                        weighted_pred += prob * regime_predictions['predictions'][i]
                        weighted_unc += prob * regime_predictions['uncertainty'][i]
                        total_weight += prob
                
                if total_weight > 0:
                    predictions[i] = weighted_pred
                    uncertainty_breakdown['structural_uncertainty'][i] = weighted_unc
                
                # Regime uncertainty (entropy of regime probabilities)
                regime_entropy = -np.sum(regime_prob * np.log(regime_prob + 1e-10))
                uncertainty_breakdown['regime_uncertainty'][i] = regime_entropy / np.log(self.n_regimes)  # Normalize
        
        logger.info("Regime-aware predictions completed")
        return predictions, uncertainty_breakdown
    
    def get_regime_analysis_summary(self) -> Dict:
        """Get comprehensive summary of regime analysis"""
        
        summary = {
            'model_name': 'SALAHKAAR_RegimeAware',
            'n_regimes': self.n_regimes,
            'regime_labels': self.regime_labels,
            'n_regime_models_trained': len(self.regime_sr_models),
            'n_transitions_analyzed': len(self.transition_uncertainty),
        }
        
        # Add regime-specific model summaries
        regime_summaries = {}
        for regime, model in self.regime_sr_models.items():
            regime_summaries[regime] = model.get_model_summary()
            
        summary['regime_model_summaries'] = regime_summaries
        
        return summary