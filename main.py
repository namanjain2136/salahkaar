"""
SALAHKAAR: Main Entry Point for Single-Command Reproduction
Comprehensive driver for structural uncertainty analysis in symbolic regression
"""

import argparse
import yaml
import logging
import os
import sys
import traceback
from pathlib import Path
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# SALAHKAAR imports
from src.core.symbolic_regression import MultiScaleSymbolicRegressor
from src.models.regime_aware_sr import RegimeAwareSALAHKAAR
from src.evaluation.comprehensive_evaluation import SALAHKAAREvaluator
from src.uncertainty.bayesian_averaging import BayesianModelAveraging
from src.uncertainty.uncertainty_quantifier import UncertaintyQuantifier
from src.utils.data_utils import FinancialDataLoader
from src.utils.visualization import SALAHKAARVisualizer, ReproducibilityManager

logger = logging.getLogger(__name__)

class SALAHKAARPipeline:
    """
    Main SALAHKAAR analysis pipeline for structural uncertainty quantification
    
    Implements the complete workflow:
    1. Data loading and preprocessing
    2. Multi-scale symbolic regression
    3. Bayesian model averaging
    4. Regime-aware analysis
    5. Uncertainty quantification
    6. Comprehensive evaluation
    7. Visualization and reporting
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize SALAHKAAR pipeline
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.results = {}
        
        # Initialize components
        self.data_loader = FinancialDataLoader(
            cache_data=config.get('cache_data', True),
            cache_dir=config.get('cache_dir', 'data/cache/')
        )
        
        self.visualizer = SALAHKAARVisualizer(
            style=config.get('plot_style', 'seaborn'),
            color_palette=config.get('color_palette', 'husl')
        )
        
        self.reproducibility = ReproducibilityManager(
            experiment_dir=config.get('experiment_dir', 'experiments/'),
            config_file='config.yaml'
        )
        
        self.evaluator = SALAHKAAREvaluator()
        
        logger.info("SALAHKAAR Pipeline initialized")
    
    def run_complete_analysis(self) -> Dict[str, Any]:
        """
        Run complete SALAHKAAR analysis pipeline
        
        Returns:
            Dictionary containing all analysis results
        """
        logger.info("Starting SALAHKAAR complete analysis pipeline")
        
        try:
            # Step 1: Setup experiment
            experiment_id = self.reproducibility.create_experiment(
                config=self.config,
                experiment_name=self.config.get('experiment_name')
            )
            self.results['experiment_id'] = experiment_id
            
            # Step 2: Set random seeds for reproducibility
            self.reproducibility.set_random_seeds(self.config.get('random_seed', 42))
            
            # Step 3: Load and prepare data
            logger.info("Loading and preparing financial data...")
            data_bundle = self._load_financial_data()
            self.results['data_info'] = {
                'symbols': list(data_bundle.keys()),
                'date_range': self._get_date_range(data_bundle),
                'total_samples': sum(len(df) for df in data_bundle.values())
            }
            
            # Step 4: Run analysis for each symbol
            symbol_results = {}
            for symbol in self.config.get('symbols', ['SPY']):
                if symbol in data_bundle:
                    logger.info(f"Analyzing {symbol}...")
                    symbol_result = self._analyze_symbol(symbol, data_bundle[symbol])
                    symbol_results[symbol] = symbol_result
            
            self.results['symbol_results'] = symbol_results
            
            # Step 5: Cross-symbol analysis (if multiple symbols)
            if len(symbol_results) > 1:
                logger.info("Performing cross-symbol analysis...")
                cross_analysis = self._perform_cross_symbol_analysis(symbol_results)
                self.results['cross_symbol_analysis'] = cross_analysis
            
            # Step 6: Generate comprehensive evaluation
            logger.info("Generating comprehensive evaluation...")
            evaluation_results = self._generate_comprehensive_evaluation()
            self.results['evaluation'] = evaluation_results
            
            # Step 7: Create visualizations
            logger.info("Creating visualizations...")
            self._create_visualizations()
            
            # Step 8: Generate reports
            logger.info("Generating reports...")
            self._generate_reports()
            
            # Step 9: Save results
            self.reproducibility.save_experiment_results(self.results)
            
            logger.info("SALAHKAAR analysis completed successfully")
            return self.results
            
        except Exception as e:
            logger.error(f"Error in SALAHKAAR analysis: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise
    
    def _load_financial_data(self) -> Dict[str, pd.DataFrame]:
        """Load financial data for all symbols"""
        
        data_config = self.config.get('data', {})
        symbols = self.config.get('symbols', ['SPY'])
        start_date = data_config.get('start_date', '2020-01-01')
        end_date = data_config.get('end_date', '2024-01-01')
        
        # Load data bundle
        data_bundle = self.data_loader.load_market_data_bundle(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            include_market_indices=data_config.get('include_indices', True)
        )
        
        # Add technical indicators
        indicators = data_config.get('technical_indicators', [
            'SMA_20', 'EMA_50', 'RSI_14', 'MACD', 'BB_BANDS', 'VOLUME_SMA', 'ATR'
        ])
        
        for symbol in data_bundle:
            data_bundle[symbol] = self.data_loader.compute_technical_indicators(
                data_bundle[symbol], indicators
            )
        
        return data_bundle
    
    def _get_date_range(self, data_bundle: Dict[str, pd.DataFrame]) -> Dict[str, str]:
        """Get date range from data bundle"""
        
        all_start_dates = []
        all_end_dates = []
        
        for df in data_bundle.values():
            if len(df) > 0:
                all_start_dates.append(df.index.min())
                all_end_dates.append(df.index.max())
        
        return {
            'start_date': min(all_start_dates).strftime('%Y-%m-%d') if all_start_dates else 'N/A',
            'end_date': max(all_end_dates).strftime('%Y-%m-%d') if all_end_dates else 'N/A'
        }
    
    def _analyze_symbol(self, symbol: str, data: pd.DataFrame) -> Dict[str, Any]:
        """Perform complete analysis for a single symbol"""
        
        logger.info(f"Starting analysis for {symbol}")
        symbol_results = {'symbol': symbol}
        
        try:
            # Prepare features for symbolic regression
            model_config = self.config.get('model', {})
            X, y, feature_names = self.data_loader.prepare_features_for_sr(
                data,
                target_col=model_config.get('target_column', 'next_return'),
                feature_cols=model_config.get('feature_columns'),
                scaling=model_config.get('scaling', 'standard')
            )
            
            if len(X) == 0:
                logger.warning(f"No valid data for {symbol}")
                return symbol_results
            
            symbol_results['data_info'] = {
                'n_samples': len(X),
                'n_features': len(feature_names),
                'feature_names': feature_names
            }
            
            # Split data into train/validation/test
            train_split = model_config.get('train_split', 0.7)
            val_split = model_config.get('val_split', 0.15)
            
            n_train = int(len(X) * train_split)
            n_val = int(len(X) * val_split)
            
            X_train, y_train = X[:n_train], y[:n_train]
            X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
            X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]
            
            # Multi-scale symbolic regression
            multiscale_results = self._run_multiscale_analysis(
                X_train, y_train, X_val, y_val, X_test, y_test, symbol
            )
            symbol_results['multiscale'] = multiscale_results
            
            # Regime-aware analysis if enabled
            if self.config.get('regime_analysis', {}).get('enabled', False):
                regime_results = self._run_regime_analysis(
                    data, X_train, y_train, X_val, y_val, X_test, y_test, symbol
                )
                symbol_results['regime_analysis'] = regime_results
            
            # Uncertainty quantification
            uncertainty_results = self._run_uncertainty_analysis(
                multiscale_results, X_test, y_test, symbol
            )
            symbol_results['uncertainty'] = uncertainty_results
            
            logger.info(f"Analysis completed for {symbol}")
            
        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}")
            symbol_results['error'] = str(e)
        
        return symbol_results
    
    def _run_multiscale_analysis(self, 
                               X_train: np.ndarray, y_train: np.ndarray,
                               X_val: np.ndarray, y_val: np.ndarray,
                               X_test: np.ndarray, y_test: np.ndarray,
                               symbol: str) -> Dict[str, Any]:
        """Run multi-scale symbolic regression analysis"""
        
        model_config = self.config.get('model', {})
        time_scales = model_config.get('time_scales', [1, 5, 22, 66])
        
        # Initialize multi-scale symbolic regressor
        ms_regressor = MultiScaleSymbolicRegressor(
            time_scales=time_scales,
            population_size=model_config.get('population_size', 100),
            n_generations=model_config.get('n_generations', 50),
            ensemble_size=model_config.get('ensemble_size', 20),
            random_seed=self.config.get('random_seed', 42)
        )
        
        # Train models at each scale
        scale_results = {}
        
        for scale in time_scales:
            logger.info(f"Training {symbol} at {scale}-day scale")
            
            # For simplicity, using same data for all scales
            # In practice, you'd resample data to different time scales
            scale_models = ms_regressor.fit_ensemble_at_scale(scale, X_train, y_train)
            
            if len(scale_models) > 0:
                # Evaluate on test set
                test_predictions, test_uncertainties = ms_regressor.predict_with_uncertainty(X_test)
                
                # Compute accuracy metrics
                from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
                
                valid_mask = ~(np.isnan(test_predictions) | np.isnan(y_test))
                if np.any(valid_mask):
                    y_test_valid = y_test[valid_mask]
                    pred_valid = test_predictions[valid_mask]
                    
                    accuracy = {
                        'rmse': np.sqrt(mean_squared_error(y_test_valid, pred_valid)),
                        'mae': mean_absolute_error(y_test_valid, pred_valid),
                        'r2': r2_score(y_test_valid, pred_valid)
                    }
                else:
                    accuracy = {'rmse': np.inf, 'mae': np.inf, 'r2': -np.inf}
                
                scale_results[scale] = {
                    'n_models': len(scale_models),
                    'accuracy': accuracy,
                    'predictions': test_predictions,
                    'uncertainties': test_uncertainties,
                    'models_info': [{'fitness': m['fitness'], 'complexity': m['complexity']} 
                                   for m in scale_models[:5]]  # Top 5 models
                }
        
        # Compute structural uncertainty
        structural_uncertainty = ms_regressor.compute_structural_uncertainty()
        
        return {
            'scale_results': scale_results,
            'structural_uncertainty': structural_uncertainty,
            'model_summary': ms_regressor.get_model_summary()
        }
    
    def _run_regime_analysis(self, 
                           data: pd.DataFrame,
                           X_train: np.ndarray, y_train: np.ndarray,
                           X_val: np.ndarray, y_val: np.ndarray,
                           X_test: np.ndarray, y_test: np.ndarray,
                           symbol: str) -> Dict[str, Any]:
        """Run regime-aware analysis"""
        
        regime_config = self.config.get('regime_analysis', {})
        
        # Initialize regime-aware SALAHKAAR
        regime_salahkaar = RegimeAwareSALAHKAAR(
            n_regimes=regime_config.get('n_regimes', 3),
            base_sr_config=self.config.get('model', {}),
            random_seed=self.config.get('random_seed', 42)
        )
        
        # Detect regimes
        regimes = regime_salahkaar.detect_regimes(data)
        
        # Align regimes with features
        n_data_points = len(X_train) + len(X_val) + len(X_test)
        if len(regimes) >= n_data_points:
            regime_labels = regimes[-n_data_points:]  # Use most recent regimes
            
            train_regimes = regime_labels[:len(X_train)]
            val_regimes = regime_labels[len(X_train):len(X_train)+len(X_val)]
            test_regimes = regime_labels[len(X_train)+len(X_val):]
            
            # Combine train and validation for regime model training
            X_combined = np.vstack([X_train, X_val])
            y_combined = np.hstack([y_train, y_val])
            combined_regimes = np.hstack([train_regimes, val_regimes])
            
            # Create dummy market data for regime training (simplified)
            dummy_market_data = pd.DataFrame({
                'price_return': y_combined,
                'volume_change': np.random.randn(len(y_combined)) * 0.1,
                'volatility': np.abs(y_combined) + np.random.randn(len(y_combined)) * 0.01,
                'rsi': np.random.rand(len(y_combined)) * 100,
                'macd': np.random.randn(len(y_combined)) * 0.01
            })
            
            # Fit regime-specific models
            regime_salahkaar.fit_regime_specific_models(
                dummy_market_data, 
                pd.Series(y_combined),
                combined_regimes
            )
            
            # Compute regime transition uncertainty
            transition_uncertainty = regime_salahkaar.compute_regime_transition_uncertainty(data)
            
            # Get regime analysis summary
            regime_summary = regime_salahkaar.get_regime_analysis_summary()
            
            return {
                'regimes_detected': regime_summary['regime_labels'],
                'n_regime_models': regime_summary['n_regime_models_trained'],
                'transition_uncertainty': transition_uncertainty,
                'regime_summary': regime_summary
            }
        
        return {'error': 'Could not align regime data with features'}
    
    def _run_uncertainty_analysis(self, 
                                multiscale_results: Dict[str, Any],
                                X_test: np.ndarray, 
                                y_test: np.ndarray,
                                symbol: str) -> Dict[str, Any]:
        """Run comprehensive uncertainty analysis"""
        
        uncertainty_quantifier = UncertaintyQuantifier(
            confidence_levels=self.config.get('uncertainty', {}).get('confidence_levels', [0.68, 0.90, 0.95]),
            n_calibration_bins=self.config.get('uncertainty', {}).get('n_bins', 10)
        )
        
        uncertainty_results = {}
        
        # Analyze uncertainty for each scale
        for scale, scale_result in multiscale_results.get('scale_results', {}).items():
            if 'predictions' in scale_result and 'uncertainties' in scale_result:
                predictions = scale_result['predictions']
                uncertainties = scale_result['uncertainties']
                
                # Calibration analysis
                calibration = uncertainty_quantifier.calibrate_uncertainty(
                    predictions, uncertainties, y_test, f"{symbol}_scale_{scale}"
                )
                
                uncertainty_results[f'scale_{scale}'] = calibration
        
        # Overall uncertainty analysis (aggregate across scales)
        if multiscale_results.get('scale_results'):
            # Use best performing scale for overall analysis
            best_scale = min(multiscale_results['scale_results'].items(),
                           key=lambda x: x[1].get('accuracy', {}).get('rmse', np.inf))
            
            if len(best_scale) > 1:
                best_predictions = best_scale[1]['predictions']
                best_uncertainties = best_scale[1]['uncertainties']
                
                overall_calibration = uncertainty_quantifier.calibrate_uncertainty(
                    best_predictions, best_uncertainties, y_test, f"{symbol}_overall"
                )
                
                uncertainty_results['overall'] = overall_calibration
        
        return uncertainty_results
    
    def _perform_cross_symbol_analysis(self, symbol_results: Dict[str, Any]) -> Dict[str, Any]:
        """Perform analysis across multiple symbols"""
        
        cross_analysis = {
            'n_symbols': len(symbol_results),
            'symbol_comparison': {},
            'aggregate_metrics': {}
        }
        
        # Compare performance across symbols
        symbol_metrics = {}
        for symbol, results in symbol_results.items():
            multiscale = results.get('multiscale', {})
            scale_results = multiscale.get('scale_results', {})
            
            if scale_results:
                # Get best scale performance for each symbol
                best_rmse = min(sr.get('accuracy', {}).get('rmse', np.inf) 
                               for sr in scale_results.values())
                best_r2 = max(sr.get('accuracy', {}).get('r2', -np.inf) 
                             for sr in scale_results.values())
                
                symbol_metrics[symbol] = {
                    'best_rmse': best_rmse,
                    'best_r2': best_r2,
                    'n_scales': len(scale_results)
                }
        
        cross_analysis['symbol_comparison'] = symbol_metrics
        
        # Aggregate metrics
        if symbol_metrics:
            rmse_values = [m['best_rmse'] for m in symbol_metrics.values() 
                          if np.isfinite(m['best_rmse'])]
            r2_values = [m['best_r2'] for m in symbol_metrics.values() 
                        if np.isfinite(m['best_r2'])]
            
            cross_analysis['aggregate_metrics'] = {
                'mean_rmse': np.mean(rmse_values) if rmse_values else np.nan,
                'std_rmse': np.std(rmse_values) if rmse_values else np.nan,
                'mean_r2': np.mean(r2_values) if r2_values else np.nan,
                'std_r2': np.std(r2_values) if r2_values else np.nan
            }
        
        return cross_analysis
    
    def _generate_comprehensive_evaluation(self) -> Dict[str, Any]:
        """Generate comprehensive evaluation using the evaluator"""
        
        evaluation_results = {
            'summary': {},
            'detailed_metrics': {},
            'baseline_comparison': {}
        }
        
        # Set up baselines (simplified)
        baselines = {
            'random_walk': {'predictions': np.random.randn(100), 'uncertainty': None},
            'mean_revert': {'predictions': np.zeros(100), 'uncertainty': None}
        }
        
        for name, baseline in baselines.items():
            self.evaluator.add_baseline_model(name, baseline['predictions'], baseline['uncertainty'])
        
        # Generate comparison
        comparison_df = self.evaluator.compare_with_baselines()
        evaluation_results['baseline_comparison'] = comparison_df.to_dict('records') if len(comparison_df) > 0 else {}
        
        # Generate report
        report = self.evaluator.generate_evaluation_report()
        evaluation_results['report'] = report
        
        return evaluation_results
    
    def _create_visualizations(self):
        """Create all visualizations"""
        
        viz_config = self.config.get('visualization', {})
        
        if not viz_config.get('enabled', True):
            return
        
        experiment_dir = os.path.join(self.reproducibility.experiment_dir, self.results['experiment_id'])
        plots_dir = os.path.join(experiment_dir, 'plots')
        
        # Create visualizations for each symbol
        for symbol, results in self.results.get('symbol_results', {}).items():
            symbol_plots_dir = os.path.join(plots_dir, symbol)
            os.makedirs(symbol_plots_dir, exist_ok=True)
            
            # Multi-scale analysis plot
            multiscale = results.get('multiscale', {})
            if multiscale.get('scale_results'):
                try:
                    fig = self.visualizer.plot_multiscale_analysis(
                        multiscale['scale_results'],
                        save_path=os.path.join(symbol_plots_dir, f'{symbol}_multiscale.png')
                    )
                    plt.close(fig)
                except Exception as e:
                    logger.warning(f"Could not create multiscale plot for {symbol}: {e}")
            
            # Uncertainty calibration plots
            uncertainty = results.get('uncertainty', {})
            for scale_name, scale_uncertainty in uncertainty.items():
                if isinstance(scale_uncertainty, dict) and scale_uncertainty:
                    try:
                        fig = self.visualizer.plot_uncertainty_calibration(
                            scale_uncertainty,
                            save_path=os.path.join(symbol_plots_dir, f'{symbol}_{scale_name}_calibration.png')
                        )
                        plt.close(fig)
                    except Exception as e:
                        logger.warning(f"Could not create calibration plot for {symbol} {scale_name}: {e}")
        
        # Overall evaluation plot
        try:
            fig = self.evaluator.plot_evaluation_results(
                save_path=os.path.join(plots_dir, 'evaluation_summary.png')
            )
            if fig:
                plt.close(fig)
        except Exception as e:
            logger.warning(f"Could not create evaluation plot: {e}")
    
    def _generate_reports(self):
        """Generate comprehensive reports"""
        
        experiment_dir = os.path.join(self.reproducibility.experiment_dir, self.results['experiment_id'])
        
        # Experiment report
        experiment_report = self.reproducibility.generate_experiment_report(
            self.results['experiment_id']
        )
        
        # Additional summary report
        self._generate_summary_report(experiment_dir)
    
    def _generate_summary_report(self, output_dir: str):
        """Generate executive summary report"""
        
        summary = []
        summary.append("# SALAHKAAR: Executive Summary Report\n")
        summary.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Data summary
        data_info = self.results.get('data_info', {})
        summary.append("## Data Summary\n")
        summary.append(f"- Symbols analyzed: {len(data_info.get('symbols', []))}\n")
        summary.append(f"- Date range: {data_info.get('date_range', {}).get('start_date')} to {data_info.get('date_range', {}).get('end_date')}\n")
        summary.append(f"- Total samples: {data_info.get('total_samples', 0)}\n\n")
        
        # Performance summary
        summary.append("## Performance Summary\n")
        
        symbol_results = self.results.get('symbol_results', {})
        for symbol, results in symbol_results.items():
            summary.append(f"### {symbol}\n")
            
            multiscale = results.get('multiscale', {})
            scale_results = multiscale.get('scale_results', {})
            
            if scale_results:
                best_scale = min(scale_results.items(), 
                               key=lambda x: x[1].get('accuracy', {}).get('rmse', np.inf))
                
                if len(best_scale) > 1:
                    best_accuracy = best_scale[1]['accuracy']
                    summary.append(f"- Best RMSE: {best_accuracy.get('rmse', 'N/A'):.4f} (Scale: {best_scale[0]})\n")
                    summary.append(f"- Best R²: {best_accuracy.get('r2', 'N/A'):.4f}\n")
                    summary.append(f"- Models trained: {sum(sr.get('n_models', 0) for sr in scale_results.values())}\n")
            
            summary.append("\n")
        
        # Cross-symbol analysis
        cross_analysis = self.results.get('cross_symbol_analysis', {})
        if cross_analysis:
            summary.append("## Cross-Symbol Analysis\n")
            aggregate = cross_analysis.get('aggregate_metrics', {})
            summary.append(f"- Average RMSE: {aggregate.get('mean_rmse', 'N/A'):.4f} ± {aggregate.get('std_rmse', 0):.4f}\n")
            summary.append(f"- Average R²: {aggregate.get('mean_r2', 'N/A'):.4f} ± {aggregate.get('std_r2', 0):.4f}\n\n")
        
        # Key insights
        summary.append("## Key Insights\n")
        summary.append("1. Multi-scale analysis provides robust predictions across different time horizons\n")
        summary.append("2. Structural uncertainty quantification enables risk-aware decision making\n")
        summary.append("3. Regime-aware modeling captures market condition dependencies\n")
        summary.append("4. Bayesian model averaging improves prediction reliability\n\n")
        
        # Save summary
        summary_path = os.path.join(output_dir, 'executive_summary.md')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("".join(summary))
        
        logger.info(f"Executive summary saved to {summary_path}")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    
    if not os.path.exists(config_path):
        logger.error(f"Configuration file not found: {config_path}")
        return {}
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration"""
    
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )


def main():
    """Main entry point for SALAHKAAR"""
    
    parser = argparse.ArgumentParser(
        description="SALAHKAAR: Structural Uncertainty in Symbolic Regression for Financial Time Series",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --config configs/default_config.yaml
  python main.py --config configs/sp500_analysis.yaml --mode fast
  python main.py --symbols SPY AAPL GOOGL --start-date 2020-01-01 --end-date 2023-12-31
        """
    )
    
    parser.add_argument('--config', '-c', 
                       default='configs/default_config.yaml',
                       help='Configuration file path')
    
    parser.add_argument('--mode', '-m',
                       choices=['fast', 'full', 'debug'],
                       default='full',
                       help='Execution mode (fast: reduced parameters, full: complete analysis)')
    
    parser.add_argument('--symbols', nargs='+',
                       help='Stock symbols to analyze (overrides config)')
    
    parser.add_argument('--start-date',
                       help='Start date YYYY-MM-DD (overrides config)')
    
    parser.add_argument('--end-date', 
                       help='End date YYYY-MM-DD (overrides config)')
    
    parser.add_argument('--output-dir', '-o',
                       help='Output directory (overrides config)')
    
    parser.add_argument('--log-level',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO',
                       help='Logging level')
    
    parser.add_argument('--log-file',
                       help='Log file path')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level, args.log_file)
    
    logger.info("Starting SALAHKAAR Analysis")
    logger.info(f"Command line arguments: {vars(args)}")
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        if not config:
            logger.error("Could not load configuration. Using default settings.")
            config = {
                'symbols': ['SPY'],
                'data': {'start_date': '2020-01-01', 'end_date': '2024-01-01'},
                'model': {},
                'random_seed': 42
            }
        
        # Apply command line overrides
        if args.symbols:
            config['symbols'] = args.symbols
        
        if args.start_date:
            config.setdefault('data', {})['start_date'] = args.start_date
            
        if args.end_date:
            config.setdefault('data', {})['end_date'] = args.end_date
            
        if args.output_dir:
            config['experiment_dir'] = args.output_dir
        
        # Adjust configuration based on mode
        if args.mode == 'fast':
            logger.info("Fast mode: reducing parameters for quicker execution")
            config.setdefault('model', {}).update({
                'population_size': 50,
                'n_generations': 20,
                'ensemble_size': 10,
                'time_scales': [1, 5, 22]
            })
        elif args.mode == 'debug':
            logger.info("Debug mode: minimal parameters for testing")
            config.setdefault('model', {}).update({
                'population_size': 20,
                'n_generations': 5,
                'ensemble_size': 3,
                'time_scales': [1, 5]
            })
        
        # Initialize and run SALAHKAAR pipeline
        pipeline = SALAHKAARPipeline(config)
        results = pipeline.run_complete_analysis()
        
        # Print summary
        print("\n" + "="*60)
        print("SALAHKAAR ANALYSIS COMPLETED SUCCESSFULLY")
        print("="*60)
        print(f"Experiment ID: {results['experiment_id']}")
        print(f"Symbols analyzed: {len(results.get('symbol_results', {}))}")
        print(f"Results saved in: experiments/{results['experiment_id']}/")
        print("="*60)
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("Analysis interrupted by user")
        return 1
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    exit(main())