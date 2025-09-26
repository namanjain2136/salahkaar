"""
SALAHKAAR: Multi-Scale Structural Uncertainty in Symbolic Regression
Core Symbolic Regression Engine with Multi-Scale Capability
"""

import torch
import numpy as np
from deap import gp, creator, base, tools, algorithms
from typing import List, Dict, Tuple, Optional
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class MultiScaleSymbolicRegressor:
    """
    SALAHKAAR's Multi-scale symbolic regression with structural uncertainty quantification
    
    This class implements the core functionality for:
    - Multi-scale temporal analysis across different time horizons
    - Ensemble-based symbolic regression using genetic programming
    - Structural uncertainty quantification across mathematical expressions
    - Cross-scale consistency analysis
    """
    
    def __init__(self, 
                 time_scales: List[int] = [1, 5, 22, 66],
                 population_size: int = 100,
                 n_generations: int = 50,
                 ensemble_size: int = 20,
                 random_seed: int = 42):
        
        self.time_scales = time_scales
        self.population_size = population_size  
        self.n_generations = n_generations
        self.ensemble_size = ensemble_size
        self.random_seed = random_seed
        
        # Initialize GP framework
        self._setup_gp_framework()
        self.scale_models = {scale: [] for scale in time_scales}
        self.structural_uncertainty = {}
        
        logger.info(f"SALAHKAAR initialized with scales: {time_scales}")
        
    def _setup_gp_framework(self):
        """Initialize DEAP genetic programming components for SALAHKAAR"""
        
        # Define primitive set for financial time series
        self.pset = gp.PrimitiveSet("SALAHKAAR_MAIN", 5)  # 5 input features
        self.pset.addPrimitive(np.add, 2)
        self.pset.addPrimitive(np.subtract, 2) 
        self.pset.addPrimitive(np.multiply, 2)
        self.pset.addPrimitive(self._protected_div, 2)
        self.pset.addPrimitive(np.sin, 1)
        self.pset.addPrimitive(np.cos, 1)
        self.pset.addPrimitive(self._protected_log, 1)
        self.pset.addPrimitive(self._protected_exp, 1)
        self.pset.addPrimitive(self._protected_sqrt, 1)
        self.pset.addPrimitive(np.tanh, 1)
        
        # Add constants
        self.pset.addEphemeralConstant("rand_const", lambda: np.random.uniform(-1, 1))
        
        # Rename arguments for financial context
        self.pset.renameArguments(ARG0='price_return')
        self.pset.renameArguments(ARG1='volume_change') 
        self.pset.renameArguments(ARG2='volatility')
        self.pset.renameArguments(ARG3='rsi')
        self.pset.renameArguments(ARG4='macd')
        
        # Create fitness and individual classes
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)
            
        self.toolbox = base.Toolbox()
        self.toolbox.register("expr", gp.genHalfAndHalf, pset=self.pset, min_=1, max_=4)
        self.toolbox.register("individual", tools.initIterate, creator.Individual, self.toolbox.expr)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        
    def _protected_div(self, left, right):
        """Protected division to avoid division by zero"""
        return np.where(np.abs(right) < 1e-6, 1.0, left / right)
        
    def _protected_log(self, x):
        """Protected logarithm"""
        return np.where(x > 0, np.log(np.abs(x) + 1e-6), 0.0)
        
    def _protected_exp(self, x):
        """Protected exponential"""
        return np.where(np.abs(x) < 100, np.exp(np.clip(x, -100, 100)), np.sign(x) * 1e10)
    
    def _protected_sqrt(self, x):
        """Protected square root"""
        return np.sqrt(np.abs(x))

    def prepare_multiscale_data(self, data: pd.DataFrame) -> Dict[int, pd.DataFrame]:
        """
        Prepare data at multiple time scales for SALAHKAAR analysis
        
        Args:
            data: Raw time series data with OHLCV and indicators
            
        Returns:
            Dictionary mapping time scales to processed dataframes
        """
        multiscale_data = {}
        
        for scale in self.time_scales:
            logger.info(f"Preparing {scale}-day scale data...")
            
            if scale == 1:
                multiscale_data[scale] = data.copy()
            else:
                # Aggregate data to different time scales
                scaled_data = data.resample(f'{scale}D').agg({
                    'Close': 'last',
                    'Volume': 'mean', 
                    'High': 'max',
                    'Low': 'min',
                    'Open': 'first'
                }).dropna()
                
                if len(scaled_data) < 20:  # Skip if insufficient data
                    logger.warning(f"Insufficient data for scale {scale}, skipping...")
                    continue
                
                # Compute scaled features
                scaled_data['price_return'] = scaled_data['Close'].pct_change()
                scaled_data['volume_change'] = scaled_data['Volume'].pct_change() 
                scaled_data['volatility'] = scaled_data['price_return'].rolling(min(10, len(scaled_data)//2)).std()
                scaled_data['rsi'] = self._compute_rsi(scaled_data['Close'])
                scaled_data['macd'] = self._compute_macd(scaled_data['Close'])
                
                multiscale_data[scale] = scaled_data.dropna()
                
        logger.info(f"Prepared data for {len(multiscale_data)} scales")
        return multiscale_data
    
    def _compute_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Compute RSI indicator"""
        window = min(window, len(prices) // 3)  # Adjust window if data is short
        if window < 2:
            return pd.Series(50.0, index=prices.index)  # Neutral RSI
            
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / (loss + 1e-8)  # Add small epsilon
        return 100 - (100 / (1 + rs))
    
    def _compute_macd(self, prices: pd.Series) -> pd.Series:
        """Compute MACD indicator"""
        if len(prices) < 26:
            return pd.Series(0.0, index=prices.index)
            
        ema_12 = prices.ewm(span=min(12, len(prices)//3)).mean()
        ema_26 = prices.ewm(span=min(26, len(prices)//2)).mean() 
        return ema_12 - ema_26

    def fit_ensemble_at_scale(self, scale: int, X: np.ndarray, y: np.ndarray) -> List:
        """
        Train ensemble of SR models at specific time scale for SALAHKAAR
        
        Args:
            scale: Time scale in days
            X: Feature matrix
            y: Target values
            
        Returns:
            List of trained model dictionaries
        """
        logger.info(f"Training ensemble at {scale}-day scale with {len(X)} samples")
        scale_ensemble = []
        
        def evaluate_individual(individual):
            """Fitness function for genetic programming"""
            func = self.toolbox.compile(expr=individual)
            try:
                y_pred = func(*X.T)
                
                # Check for invalid predictions
                if np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)):
                    return (-1e6,)
                    
                # Multi-objective fitness: accuracy + parsimony
                mse = np.mean((y - y_pred) ** 2)
                complexity_penalty = len(individual) * 0.001  # Parsimony pressure
                
                fitness = -mse - complexity_penalty
                return (fitness,) if fitness > -1e6 else (-1e6,)
                
            except Exception as e:
                return (-1e6,)
        
        # Register GP operators
        self.toolbox.register("evaluate", evaluate_individual)
        self.toolbox.register("select", tools.selTournament, tournsize=3)
        self.toolbox.register("mate", gp.cxOnePoint)
        self.toolbox.register("expr_mut", gp.genFull, min_=0, max_=3)
        self.toolbox.register("mutate", gp.mutUniform, expr=self.toolbox.expr_mut, pset=self.pset)
        
        # Train multiple models with different random seeds for ensemble diversity
        for seed in range(self.ensemble_size):
            np.random.seed(self.random_seed + seed)
            
            try:
                # Create and evolve population
                pop = self.toolbox.population(n=self.population_size)
                hof = tools.HallOfFame(1)
                
                stats = tools.Statistics(lambda ind: ind.fitness.values)
                stats.register("avg", np.mean)
                stats.register("min", np.min)
                stats.register("max", np.max)
                
                # Run genetic algorithm
                pop, log = algorithms.eaSimple(
                    pop, self.toolbox, 
                    cxpb=0.5, mutpb=0.2, ngen=self.n_generations, 
                    stats=stats, halloffame=hof, verbose=False
                )
                
                if len(hof) > 0 and hof[0].fitness.values[0] > -1e5:
                    scale_ensemble.append({
                        'model': hof[0],
                        'fitness': hof[0].fitness.values[0],
                        'expression': str(hof[0]),
                        'complexity': len(hof[0]),
                        'seed': seed,
                        'scale': scale
                    })
                    
            except Exception as e:
                logger.warning(f"Error training model {seed} at scale {scale}: {e}")
                continue
        
        self.scale_models[scale] = scale_ensemble
        logger.info(f"Successfully trained {len(scale_ensemble)} models at scale {scale}")
        return scale_ensemble

    def compute_structural_uncertainty(self) -> Dict:
        """
        Compute SALAHKAAR's structural uncertainty across scales and ensemble members
        
        Returns:
            Dictionary containing comprehensive structural uncertainty metrics
        """
        logger.info("Computing structural uncertainty metrics...")
        structural_metrics = {}
        
        for scale in self.time_scales:
            if not self.scale_models[scale]:
                continue
                
            # Extract mathematical expressions
            expressions = [model['expression'] for model in self.scale_models[scale]]
            fitnesses = [model['fitness'] for model in self.scale_models[scale]]
            complexities = [model['complexity'] for model in self.scale_models[scale]]
            
            # Compute term frequency analysis
            term_frequency = self._analyze_term_frequency(expressions)
            
            # Compute stability metrics
            stability_score = self._compute_stability_score(expressions)
            
            # Performance-based uncertainty
            performance_uncertainty = self._compute_performance_uncertainty(fitnesses)
            
            # Complexity analysis
            complexity_stats = {
                'mean_complexity': np.mean(complexities),
                'complexity_variance': np.var(complexities),
                'complexity_range': max(complexities) - min(complexities)
            }
            
            structural_metrics[scale] = {
                'term_frequency': term_frequency,
                'stability_score': stability_score,
                'expression_diversity': len(set(expressions)),
                'performance_variance': np.var(fitnesses),
                'performance_uncertainty': performance_uncertainty,
                'complexity_stats': complexity_stats,
                'n_models': len(expressions)
            }
            
        # Cross-scale uncertainty analysis
        cross_scale_uncertainty = self._compute_cross_scale_uncertainty(structural_metrics)
        
        self.structural_uncertainty = {
            'scale_specific': structural_metrics,
            'cross_scale': cross_scale_uncertainty,
            'timestamp': pd.Timestamp.now(),
            'model_name': 'SALAHKAAR'
        }
        
        logger.info("Structural uncertainty computation complete")
        return self.structural_uncertainty
    
    def _analyze_term_frequency(self, expressions: List[str]) -> Dict:
        """Analyze frequency of mathematical terms across expressions"""
        
        operators = ['add', 'sub', 'mul', 'protected_div', 'sin', 'cos', 'protected_log', 'protected_exp', 'protected_sqrt', 'tanh']
        variables = ['price_return', 'volume_change', 'volatility', 'rsi', 'macd']
        
        term_counts = {term: 0 for term in operators + variables}
        
        for expr in expressions:
            for term in term_counts:
                term_counts[term] += expr.count(term)
        
        # Normalize by number of expressions
        total_expressions = len(expressions)
        term_frequency = {term: count/total_expressions 
                         for term, count in term_counts.items()}
        
        return term_frequency
    
    def _compute_stability_score(self, expressions: List[str]) -> float:
        """Compute stability score based on expression similarity"""
        if len(expressions) <= 1:
            return 0.0
            
        # Jaccard similarity-based stability metric
        unique_expressions = len(set(expressions))
        total_expressions = len(expressions)
        
        # Higher repetition = higher stability
        stability = 1.0 - (unique_expressions / total_expressions)
        return stability
    
    def _compute_performance_uncertainty(self, fitnesses: List[float]) -> Dict:
        """Compute uncertainty metrics based on model performance"""
        if len(fitnesses) <= 1:
            return {'mean': 0.0, 'std': 0.0, 'cv': 0.0}
            
        fitness_array = np.array(fitnesses)
        mean_fitness = np.mean(fitness_array)
        std_fitness = np.std(fitness_array)
        cv_fitness = std_fitness / (abs(mean_fitness) + 1e-8)  # Coefficient of variation
        
        return {
            'mean': mean_fitness,
            'std': std_fitness,
            'cv': cv_fitness,
            'range': np.max(fitness_array) - np.min(fitness_array)
        }
    
    def _compute_cross_scale_uncertainty(self, scale_metrics: Dict) -> Dict:
        """Compute uncertainty metrics across different time scales"""
        
        if len(scale_metrics) <= 1:
            return {'cross_scale_consistency': 0.0, 'stable_terms': []}
        
        # Collect stability scores across scales
        stability_scores = [metrics['stability_score'] 
                           for metrics in scale_metrics.values()]
        
        # Compute cross-scale consistency  
        cross_scale_consistency = 1.0 - np.std(stability_scores) if len(stability_scores) > 1 else 0.0
        
        # Identify most stable components across scales
        stable_terms = self._identify_stable_terms(scale_metrics)
        
        # Performance consistency across scales
        performance_means = [metrics['performance_uncertainty']['mean'] 
                           for metrics in scale_metrics.values()]
        performance_consistency = 1.0 - np.std(performance_means) / (np.mean(performance_means) + 1e-8)
        
        return {
            'cross_scale_consistency': cross_scale_consistency,
            'scale_stability_variance': np.var(stability_scores),
            'stable_terms': stable_terms,
            'performance_consistency': performance_consistency,
            'n_scales': len(scale_metrics)
        }
    
    def _identify_stable_terms(self, scale_metrics: Dict) -> List[str]:
        """Identify mathematical terms that appear consistently across scales"""
        
        # Aggregate term frequencies across scales
        all_terms = {}
        for scale, metrics in scale_metrics.items():
            for term, freq in metrics['term_frequency'].items():
                if term not in all_terms:
                    all_terms[term] = []
                all_terms[term].append(freq)
        
        # Find terms with high frequency across multiple scales
        stable_terms = []
        for term, frequencies in all_terms.items():
            if len(frequencies) < 2:  # Need at least 2 scales
                continue
                
            avg_freq = np.mean(frequencies)
            freq_consistency = 1.0 - np.std(frequencies) / (avg_freq + 1e-8)
            
            # Term is stable if high average frequency and low variance
            if avg_freq > 0.2 and freq_consistency > 0.6:
                stable_terms.append(term)
        
        return stable_terms

    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with SALAHKAAR's structural uncertainty quantification
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Tuple of (predictions, uncertainties)
        """
        scale_predictions = {}
        scale_uncertainties = {}
        
        for scale in self.time_scales:
            if not self.scale_models[scale]:
                continue
                
            # Get predictions from ensemble at this scale
            predictions = []
            for model_info in self.scale_models[scale]:
                model = model_info['model']
                func = self.toolbox.compile(expr=model)
                try:
                    pred = func(*X.T)
                    if not np.any(np.isnan(pred)) and not np.any(np.isinf(pred)):
                        # Weight by model fitness
                        weight = max(0, model_info['fitness'] + 1e6) / 1e6  # Normalize fitness
                        predictions.append((pred, weight))
                except:
                    continue
            
            if predictions:
                # Weighted ensemble prediction
                weighted_preds = np.array([p[0] for p in predictions])
                weights = np.array([p[1] for p in predictions])
                weights = weights / (np.sum(weights) + 1e-8)  # Normalize weights
                
                scale_predictions[scale] = np.average(weighted_preds, axis=0, weights=weights)
                scale_uncertainties[scale] = np.sqrt(np.average((weighted_preds - scale_predictions[scale])**2, 
                                                               axis=0, weights=weights))
        
        # Aggregate across scales with uncertainty weighting
        if scale_predictions:
            # Weight by inverse uncertainty and structural stability for final prediction
            weights = {}
            for scale in scale_predictions:
                if scale in self.structural_uncertainty['scale_specific']:
                    stability = self.structural_uncertainty['scale_specific'][scale]['stability_score']
                    base_weight = stability + 0.1  # Base weight to avoid zeros
                    weights[scale] = base_weight
                else:
                    weights[scale] = 0.1
            
            total_weight = sum(weights.values())
            final_prediction = np.zeros_like(list(scale_predictions.values())[0])
            final_uncertainty = np.zeros_like(list(scale_uncertainties.values())[0])
            
            for scale, pred in scale_predictions.items():
                w = weights[scale] / total_weight
                final_prediction += w * pred
                final_uncertainty += w * scale_uncertainties[scale]
            
            # Add structural uncertainty component
            structural_unc = self._compute_structural_uncertainty_component(scale_predictions)
            final_uncertainty = np.sqrt(final_uncertainty**2 + structural_unc**2)
            
            return final_prediction, final_uncertainty
        else:
            logger.warning("No valid predictions available")
            return np.zeros(X.shape[0]), np.ones(X.shape[0])
    
    def _compute_structural_uncertainty_component(self, scale_predictions: Dict) -> np.ndarray:
        """Compute additional uncertainty from structural disagreement across scales"""
        
        if len(scale_predictions) <= 1:
            return np.zeros_like(list(scale_predictions.values())[0])
        
        # Compute disagreement between scales
        pred_values = list(scale_predictions.values())
        disagreement = np.std(pred_values, axis=0)
        
        return disagreement
    
    def get_model_summary(self) -> Dict:
        """Get comprehensive summary of SALAHKAAR model"""
        
        summary = {
            'model_name': 'SALAHKAAR',
            'time_scales': self.time_scales,
            'total_models_trained': sum(len(models) for models in self.scale_models.values()),
            'structural_uncertainty_computed': bool(self.structural_uncertainty),
        }
        
        if self.structural_uncertainty:
            summary['cross_scale_consistency'] = self.structural_uncertainty['cross_scale']['cross_scale_consistency']
            summary['stable_terms'] = self.structural_uncertainty['cross_scale']['stable_terms']
            
        return summary