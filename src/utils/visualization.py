"""
SALAHKAAR: Visualization and Reproducibility Utilities
Implements plotting functions and reproducibility tools
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import random
import os
import yaml
import pickle
import json
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class SALAHKAARVisualizer:
    """
    Comprehensive visualization tools for SALAHKAAR analysis
    
    Features:
    - Financial time series plotting
    - Uncertainty visualization
    - Model comparison charts
    - Interactive dashboards
    - Multi-scale analysis plots
    - Regime analysis visualization
    """
    
    def __init__(self, 
                 style: str = "seaborn",
                 color_palette: str = "husl",
                 figure_size: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer
        
        Args:
            style: Matplotlib style
            color_palette: Color palette for plots
            figure_size: Default figure size
        """
        self.style = style
        self.color_palette = color_palette
        self.figure_size = figure_size
        
        # Set style
        plt.style.use(style)
        sns.set_palette(color_palette)
        
        logger.info("SALAHKAARVisualizer initialized")
    
    def plot_price_with_uncertainty(self, 
                                   dates: pd.DatetimeIndex,
                                   prices: np.ndarray,
                                   predictions: np.ndarray,
                                   uncertainties: np.ndarray,
                                   title: str = "SALAHKAAR Price Predictions with Uncertainty",
                                   save_path: str = None) -> go.Figure:
        """
        Plot price predictions with uncertainty bands
        
        Args:
            dates: Date index
            prices: Actual prices
            predictions: Model predictions
            uncertainties: Prediction uncertainties
            title: Plot title
            save_path: Path to save the plot
            
        Returns:
            Plotly figure object
        """
        fig = go.Figure()
        
        # Actual prices
        fig.add_trace(go.Scatter(
            x=dates,
            y=prices,
            mode='lines',
            name='Actual Price',
            line=dict(color='blue', width=2)
        ))
        
        # Predictions
        fig.add_trace(go.Scatter(
            x=dates,
            y=predictions,
            mode='lines',
            name='SALAHKAAR Prediction',
            line=dict(color='red', width=2)
        ))
        
        # Uncertainty bands (confidence intervals)
        confidence_levels = [0.68, 0.95]
        colors = ['rgba(255,0,0,0.2)', 'rgba(255,0,0,0.1)']
        
        for i, (confidence, color) in enumerate(zip(confidence_levels, colors)):
            z_score = 1.0 if confidence == 0.68 else 1.96  # Approximate z-scores
            
            upper_bound = predictions + z_score * uncertainties
            lower_bound = predictions - z_score * uncertainties
            
            fig.add_trace(go.Scatter(
                x=np.concatenate([dates, dates[::-1]]),
                y=np.concatenate([upper_bound, lower_bound[::-1]]),
                fill='toself',
                fillcolor=color,
                line=dict(color='rgba(255,255,255,0)'),
                name=f'{int(confidence*100)}% Confidence',
                showlegend=(i == 0)
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Price",
            template="plotly_white",
            hovermode='x unified'
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Price uncertainty plot saved to {save_path}")
        
        return fig
    
    def plot_multiscale_analysis(self, 
                                multiscale_results: Dict[int, Dict],
                                save_path: str = None) -> plt.Figure:
        """
        Plot multi-scale analysis results
        
        Args:
            multiscale_results: Results from different time scales
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        n_scales = len(multiscale_results)
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('SALAHKAAR Multi-Scale Analysis', fontsize=16)
        
        scales = list(multiscale_results.keys())
        
        # 1. Prediction accuracy across scales
        accuracies = [multiscale_results[scale].get('accuracy', {}).get('r2', 0) 
                     for scale in scales]
        
        axes[0, 0].plot(scales, accuracies, 'bo-', linewidth=2, markersize=8)
        axes[0, 0].set_xlabel('Time Scale (days)')
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].set_title('Prediction Accuracy Across Scales')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Structural stability across scales
        stability_scores = [multiscale_results[scale].get('structural_uncertainty', {}).get('stability_score', 0)
                           for scale in scales]
        
        axes[0, 1].plot(scales, stability_scores, 'go-', linewidth=2, markersize=8)
        axes[0, 1].set_xlabel('Time Scale (days)')
        axes[0, 1].set_ylabel('Structural Stability')
        axes[0, 1].set_title('Structural Stability Across Scales')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Model complexity across scales
        complexities = [multiscale_results[scale].get('avg_complexity', 10) 
                       for scale in scales]
        
        axes[1, 0].bar(range(len(scales)), complexities, color='orange', alpha=0.7)
        axes[1, 0].set_xlabel('Time Scale (days)')
        axes[1, 0].set_ylabel('Average Model Complexity')
        axes[1, 0].set_title('Model Complexity Across Scales')
        axes[1, 0].set_xticks(range(len(scales)))
        axes[1, 0].set_xticklabels([f'{s}d' for s in scales])
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Uncertainty levels across scales
        uncertainties = [multiscale_results[scale].get('avg_uncertainty', 0.1)
                        for scale in scales]
        
        axes[1, 1].plot(scales, uncertainties, 'mo-', linewidth=2, markersize=8)
        axes[1, 1].set_xlabel('Time Scale (days)')  
        axes[1, 1].set_ylabel('Average Uncertainty')
        axes[1, 1].set_title('Prediction Uncertainty Across Scales')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Multi-scale analysis plot saved to {save_path}")
        
        return fig
    
    def plot_regime_analysis(self, 
                           dates: pd.DatetimeIndex,
                           prices: np.ndarray,
                           regimes: np.ndarray,
                           predictions: np.ndarray = None,
                           uncertainties: np.ndarray = None,
                           regime_labels: Dict = None,
                           save_path: str = None) -> go.Figure:
        """
        Plot regime analysis with price data
        
        Args:
            dates: Date index
            prices: Price data
            regimes: Regime classifications
            predictions: Optional predictions
            uncertainties: Optional uncertainties
            regime_labels: Mapping of regime IDs to labels
            save_path: Path to save the plot
            
        Returns:
            Plotly figure
        """
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Price with Regimes', 'Regime Classification', 'Prediction Performance'),
            vertical_spacing=0.08,
            row_heights=[0.5, 0.2, 0.3]
        )
        
        # Color mapping for regimes
        unique_regimes = np.unique(regimes[~np.isnan(regimes.astype(float))])
        colors = px.colors.qualitative.Set1[:len(unique_regimes)]
        regime_colors = dict(zip(unique_regimes, colors))
        
        # Plot 1: Price with regime background
        fig.add_trace(go.Scatter(
            x=dates, y=prices,
            mode='lines',
            name='Price',
            line=dict(color='black', width=2)
        ), row=1, col=1)
        
        # Add regime backgrounds
        for i, regime in enumerate(unique_regimes):
            regime_mask = regimes == regime
            if np.any(regime_mask):
                regime_dates = dates[regime_mask]
                regime_prices = prices[regime_mask]
                
                label = regime_labels.get(regime, f'Regime {regime}') if regime_labels else f'Regime {regime}'
                
                fig.add_trace(go.Scatter(
                    x=regime_dates,
                    y=regime_prices,
                    mode='markers',
                    marker=dict(
                        color=regime_colors[regime],
                        size=3,
                        opacity=0.6
                    ),
                    name=label,
                    showlegend=(i < 5)  # Limit legend entries
                ), row=1, col=1)
        
        # Plot 2: Regime classification over time
        fig.add_trace(go.Scatter(
            x=dates,
            y=regimes,
            mode='markers',
            marker=dict(
                color=[regime_colors.get(r, 'gray') for r in regimes],
                size=4
            ),
            name='Regimes',
            showlegend=False
        ), row=2, col=1)
        
        # Plot 3: Prediction performance if available
        if predictions is not None:
            # Prediction errors by regime
            errors = np.abs(prices - predictions)
            
            for regime in unique_regimes:
                regime_mask = regimes == regime
                if np.any(regime_mask):
                    regime_errors = errors[regime_mask]
                    regime_dates_subset = dates[regime_mask]
                    
                    fig.add_trace(go.Scatter(
                        x=regime_dates_subset,
                        y=regime_errors,
                        mode='markers',
                        marker=dict(
                            color=regime_colors[regime],
                            size=3,
                            opacity=0.7
                        ),
                        name=f'Errors - {regime_labels.get(regime, f"Regime {regime}") if regime_labels else f"Regime {regime}"}',
                        showlegend=False
                    ), row=3, col=1)
        
        fig.update_layout(
            title="SALAHKAAR Regime Analysis",
            height=800,
            template="plotly_white"
        )
        
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Regime", row=2, col=1)  
        fig.update_yaxes(title_text="Prediction Error", row=3, col=1)
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Regime analysis plot saved to {save_path}")
        
        return fig
    
    def plot_uncertainty_calibration(self, 
                                   calibration_results: Dict,
                                   save_path: str = None) -> plt.Figure:
        """
        Plot uncertainty calibration analysis
        
        Args:
            calibration_results: Results from uncertainty calibration
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('SALAHKAAR Uncertainty Calibration Analysis', fontsize=16)
        
        # 1. Reliability diagram
        reliability = calibration_results.get('reliability_diagram', {})
        if reliability:
            predicted_conf = reliability.get('predicted_confidence', [])
            observed_acc = reliability.get('observed_accuracy', [])
            bin_counts = reliability.get('bin_counts', [])
            
            if predicted_conf and observed_acc:
                scatter = ax1.scatter(predicted_conf, observed_acc, 
                                    s=np.array(bin_counts)*10, 
                                    alpha=0.7, color='blue')
                ax1.plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
                ax1.set_xlabel('Predicted Confidence')
                ax1.set_ylabel('Observed Accuracy')
                ax1.set_title(f'Reliability Diagram (ECE: {reliability.get("ece", 0):.3f})')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
        
        # 2. Coverage probability
        coverage = calibration_results.get('coverage_probabilities', {})
        if coverage:
            confidence_levels = [0.68, 0.90, 0.95, 0.99]
            empirical_coverage = [coverage.get(f'coverage_{level}', level) 
                                 for level in confidence_levels]
            
            ax2.plot(confidence_levels, confidence_levels, 'r--', label='Target Coverage')
            ax2.plot(confidence_levels, empirical_coverage, 'bo-', label='Empirical Coverage')
            ax2.set_xlabel('Target Coverage')
            ax2.set_ylabel('Empirical Coverage')
            ax2.set_title('Coverage Probability')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. Error-uncertainty correlation
        correlation = calibration_results.get('error_uncertainty_correlation', {})
        if correlation:
            correlations = [
                correlation.get('pearson', 0),
                correlation.get('spearman', 0), 
                correlation.get('kendall', 0)
            ]
            methods = ['Pearson', 'Spearman', 'Kendall']
            
            bars = ax3.bar(methods, correlations, color=['skyblue', 'lightgreen', 'salmon'])
            ax3.set_ylabel('Correlation')
            ax3.set_title('Error-Uncertainty Correlation')
            ax3.grid(True, alpha=0.3)
            
            # Add values on bars
            for bar, corr in zip(bars, correlations):
                ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f'{corr:.3f}', ha='center', va='bottom')
        
        # 4. Overconfidence analysis
        overconf = calibration_results.get('overconfidence_analysis', {})
        if overconf:
            categories = ['Overconfident', 'Well Calibrated', 'Underconfident']
            rates = [
                overconf.get('overconfidence_rate', 0),
                overconf.get('well_calibrated_rate', 0),
                overconf.get('underconfidence_rate', 0)
            ]
            colors = ['red', 'green', 'blue']
            
            wedges, texts, autotexts = ax4.pie(rates, labels=categories, colors=colors, 
                                             autopct='%1.1f%%', startangle=90)
            ax4.set_title('Confidence Analysis')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Calibration plot saved to {save_path}")
        
        return fig
    
    def create_interactive_dashboard(self, 
                                   results_data: Dict,
                                   save_path: str = "salahkaar_dashboard.html") -> None:
        """
        Create interactive dashboard for SALAHKAAR results
        
        Args:
            results_data: Comprehensive results from SALAHKAAR analysis
            save_path: Path to save the HTML dashboard
        """
        logger.info("Creating interactive SALAHKAAR dashboard")
        
        # Create dashboard with multiple tabs
        dashboard_html = self._generate_dashboard_html(results_data)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(dashboard_html)
        
        logger.info(f"Interactive dashboard saved to {save_path}")
    
    def _generate_dashboard_html(self, results_data: Dict) -> str:
        """Generate HTML for interactive dashboard"""
        
        # This would be a full HTML dashboard with Plotly.js
        # For brevity, returning a simplified version
        html_template = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>SALAHKAAR Analysis Dashboard</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .tab {{ display: inline-block; padding: 10px 20px; cursor: pointer; 
                       background: #f0f0f0; border: 1px solid #ccc; }}
                .tab.active {{ background: #007acc; color: white; }}
                .tab-content {{ display: none; padding: 20px; border: 1px solid #ccc; }}
                .tab-content.active {{ display: block; }}
                .metric-card {{ background: #f9f9f9; padding: 15px; margin: 10px 0; 
                             border-radius: 5px; display: inline-block; width: 200px; }}
            </style>
        </head>
        <body>
            <h1>SALAHKAAR: Structural Uncertainty Analysis Dashboard</h1>
            <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <div class="tabs">
                <div class="tab active" onclick="showTab('summary')">Summary</div>
                <div class="tab" onclick="showTab('multiscale')">Multi-Scale Analysis</div>
                <div class="tab" onclick="showTab('uncertainty')">Uncertainty Analysis</div>
                <div class="tab" onclick="showTab('regimes')">Regime Analysis</div>
            </div>
            
            <div id="summary" class="tab-content active">
                <h2>Analysis Summary</h2>
                <div class="metric-card">
                    <h3>Overall R² Score</h3>
                    <p style="font-size: 24px; color: #007acc;">{results_data.get('overall_r2', 0):.3f}</p>
                </div>
                <div class="metric-card">
                    <h3>Avg Uncertainty</h3>
                    <p style="font-size: 24px; color: #007acc;">{results_data.get('avg_uncertainty', 0):.3f}</p>
                </div>
                <div class="metric-card">
                    <h3>Cross-Scale Consistency</h3>
                    <p style="font-size: 24px; color: #007acc;">{results_data.get('cross_scale_consistency', 0):.3f}</p>
                </div>
            </div>
            
            <div id="multiscale" class="tab-content">
                <h2>Multi-Scale Analysis</h2>
                <div id="multiscale-plot"></div>
            </div>
            
            <div id="uncertainty" class="tab-content">
                <h2>Uncertainty Quantification</h2>
                <div id="uncertainty-plot"></div>
            </div>
            
            <div id="regimes" class="tab-content">
                <h2>Regime Analysis</h2>
                <div id="regime-plot"></div>
            </div>
            
            <script>
                function showTab(tabName) {{
                    var tabs = document.querySelectorAll('.tab');
                    var contents = document.querySelectorAll('.tab-content');
                    
                    tabs.forEach(function(tab) {{
                        tab.classList.remove('active');
                    }});
                    contents.forEach(function(content) {{
                        content.classList.remove('active');
                    }});
                    
                    document.querySelector('.tab:nth-child(' + 
                        (['summary', 'multiscale', 'uncertainty', 'regimes'].indexOf(tabName) + 1) + 
                        ')').classList.add('active');
                    document.getElementById(tabName).classList.add('active');
                }}
            </script>
        </body>
        </html>
        """
        
        return html_template


class ReproducibilityManager:
    """
    Reproducibility and experiment tracking for SALAHKAAR
    
    Features:
    - Random seed management
    - Experiment configuration saving/loading
    - Results logging and comparison
    - Environment capture
    - Code version tracking
    """
    
    def __init__(self, 
                 experiment_dir: str = "experiments/",
                 config_file: str = "config.yaml"):
        """
        Initialize reproducibility manager
        
        Args:
            experiment_dir: Directory for experiment artifacts
            config_file: Configuration file name
        """
        self.experiment_dir = experiment_dir
        self.config_file = config_file
        self.experiment_id = None
        
        # Create experiment directory
        os.makedirs(experiment_dir, exist_ok=True)
        
        logger.info("ReproducibilityManager initialized")
    
    def set_random_seeds(self, seed: int = 42) -> None:
        """
        Set random seeds for reproducibility
        
        Args:
            seed: Random seed value
        """
        np.random.seed(seed)
        random.seed(seed)
        
        # Set seeds for other libraries if available
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass
        
        logger.info(f"Random seeds set to {seed}")
    
    def create_experiment(self, 
                         config: Dict[str, Any],
                         experiment_name: str = None) -> str:
        """
        Create new experiment with configuration
        
        Args:
            config: Experiment configuration dictionary
            experiment_name: Optional experiment name
            
        Returns:
            Experiment ID
        """
        if experiment_name is None:
            experiment_name = f"salahkaar_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.experiment_id = experiment_name
        experiment_path = os.path.join(self.experiment_dir, experiment_name)
        os.makedirs(experiment_path, exist_ok=True)
        
        # Save configuration
        config_path = os.path.join(experiment_path, self.config_file)
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        # Save environment information
        env_info = self._capture_environment()
        env_path = os.path.join(experiment_path, "environment.json")
        with open(env_path, 'w') as f:
            json.dump(env_info, f, indent=2)
        
        # Create subdirectories
        for subdir in ['results', 'plots', 'models', 'logs']:
            os.makedirs(os.path.join(experiment_path, subdir), exist_ok=True)
        
        logger.info(f"Experiment '{experiment_name}' created at {experiment_path}")
        return experiment_name
    
    def _capture_environment(self) -> Dict[str, Any]:
        """Capture current environment information"""
        
        env_info = {
            'timestamp': datetime.now().isoformat(),
            'python_version': f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            'platform': os.name,
            'working_directory': os.getcwd(),
            'environment_variables': dict(os.environ),
            'installed_packages': self._get_installed_packages()
        }
        
        # Git information if available
        try:
            import subprocess
            git_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
            git_branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD']).decode('ascii').strip()
            env_info['git'] = {
                'commit_hash': git_hash,
                'branch': git_branch
            }
        except:
            env_info['git'] = None
        
        return env_info
    
    def _get_installed_packages(self) -> Dict[str, str]:
        """Get installed Python packages"""
        
        try:
            import pkg_resources
            packages = {}
            for package in pkg_resources.working_set:
                packages[package.project_name] = package.version
            return packages
        except Exception as e:
            logger.warning(f"Could not capture package information: {e}")
            return {}
    
    def save_experiment_results(self, 
                              results: Dict[str, Any],
                              filename: str = "results.pkl") -> None:
        """
        Save experiment results
        
        Args:
            results: Results dictionary to save
            filename: Filename for results
        """
        if not self.experiment_id:
            logger.error("No active experiment. Call create_experiment first.")
            return
        
        results_path = os.path.join(self.experiment_dir, self.experiment_id, "results", filename)
        
        # Save as pickle
        with open(results_path, 'wb') as f:
            pickle.dump(results, f)
        
        # Also save as JSON if possible (for human readability)
        json_path = results_path.replace('.pkl', '.json')
        try:
            # Convert numpy arrays to lists for JSON serialization
            json_results = self._convert_for_json(results)
            with open(json_path, 'w') as f:
                json.dump(json_results, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save JSON results: {e}")
        
        logger.info(f"Results saved to {results_path}")
    
    def _convert_for_json(self, obj: Any) -> Any:
        """Convert objects for JSON serialization"""
        
        if isinstance(obj, dict):
            return {k: self._convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_for_json(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict('records')
        elif isinstance(obj, pd.Series):
            return obj.to_list()
        else:
            return obj
    
    def load_experiment_config(self, experiment_id: str) -> Dict[str, Any]:
        """
        Load experiment configuration
        
        Args:
            experiment_id: Experiment identifier
            
        Returns:
            Configuration dictionary
        """
        config_path = os.path.join(self.experiment_dir, experiment_id, self.config_file)
        
        if not os.path.exists(config_path):
            logger.error(f"Configuration not found for experiment {experiment_id}")
            return {}
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def load_experiment_results(self, 
                              experiment_id: str,
                              filename: str = "results.pkl") -> Dict[str, Any]:
        """
        Load experiment results
        
        Args:
            experiment_id: Experiment identifier
            filename: Results filename
            
        Returns:
            Results dictionary
        """
        results_path = os.path.join(self.experiment_dir, experiment_id, "results", filename)
        
        if not os.path.exists(results_path):
            logger.error(f"Results not found: {results_path}")
            return {}
        
        with open(results_path, 'rb') as f:
            results = pickle.load(f)
        
        return results
    
    def compare_experiments(self, 
                          experiment_ids: List[str],
                          metrics: List[str] = None) -> pd.DataFrame:
        """
        Compare multiple experiments
        
        Args:
            experiment_ids: List of experiment IDs to compare
            metrics: List of metrics to compare
            
        Returns:
            Comparison DataFrame
        """
        if metrics is None:
            metrics = ['accuracy_rmse', 'accuracy_r2', 'uncertainty_calibration_error']
        
        comparison_data = []
        
        for exp_id in experiment_ids:
            try:
                results = self.load_experiment_results(exp_id)
                config = self.load_experiment_config(exp_id)
                
                row = {'experiment_id': exp_id}
                
                # Extract metrics from results
                for metric in metrics:
                    value = self._extract_nested_metric(results, metric)
                    row[metric] = value
                
                # Add key configuration parameters
                row.update({
                    'random_seed': config.get('random_seed', None),
                    'ensemble_size': config.get('ensemble_size', None),
                    'time_scales': str(config.get('time_scales', None))
                })
                
                comparison_data.append(row)
                
            except Exception as e:
                logger.warning(f"Could not load experiment {exp_id}: {e}")
                continue
        
        comparison_df = pd.DataFrame(comparison_data)
        
        if len(comparison_df) > 0:
            logger.info(f"Successfully compared {len(comparison_df)} experiments")
        
        return comparison_df
    
    def _extract_nested_metric(self, results: Dict, metric_path: str) -> Any:
        """Extract metric from nested dictionary using dot notation"""
        
        keys = metric_path.split('_')
        value = results
        
        try:
            for key in keys:
                if isinstance(value, dict) and key in value:
                    value = value[key]
                else:
                    return None
            return value
        except:
            return None
    
    def generate_experiment_report(self, 
                                 experiment_id: str,
                                 save_path: str = None) -> str:
        """
        Generate comprehensive experiment report
        
        Args:
            experiment_id: Experiment identifier
            save_path: Optional path to save the report
            
        Returns:
            Report string
        """
        config = self.load_experiment_config(experiment_id)
        results = self.load_experiment_results(experiment_id)
        
        if not config or not results:
            logger.error(f"Could not generate report for experiment {experiment_id}")
            return ""
        
        report = []
        report.append(f"# SALAHKAAR Experiment Report: {experiment_id}\n")
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Configuration section
        report.append("## Experiment Configuration\n")
        report.append("```yaml\n")
        report.append(yaml.dump(config, default_flow_style=False))
        report.append("```\n\n")
        
        # Results summary
        report.append("## Results Summary\n")
        
        # Extract key metrics
        key_metrics = {
            'Prediction RMSE': results.get('accuracy', {}).get('rmse', 'N/A'),
            'Prediction R²': results.get('accuracy', {}).get('r2', 'N/A'),
            'Uncertainty Calibration Error': results.get('uncertainty', {}).get('calibration_error', 'N/A'),
            'Cross-Scale Consistency': results.get('structural_uncertainty', {}).get('cross_scale_consistency', 'N/A')
        }
        
        for metric, value in key_metrics.items():
            if isinstance(value, (int, float)):
                report.append(f"- **{metric}**: {value:.4f}\n")
            else:
                report.append(f"- **{metric}**: {value}\n")
        
        report.append("\n")
        
        # Additional analysis
        if 'multiscale_results' in results:
            report.append("## Multi-Scale Analysis\n")
            multiscale = results['multiscale_results']
            for scale, scale_results in multiscale.items():
                report.append(f"### {scale}-Day Scale\n")
                accuracy = scale_results.get('accuracy', {})
                if accuracy:
                    report.append(f"- RMSE: {accuracy.get('rmse', 'N/A'):.4f}\n")
                    report.append(f"- R²: {accuracy.get('r2', 'N/A'):.4f}\n")
                report.append("\n")
        
        report_text = "".join(report)
        
        if save_path is None:
            save_path = os.path.join(self.experiment_dir, experiment_id, f"{experiment_id}_report.md")
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        logger.info(f"Experiment report saved to {save_path}")
        return report_text
    
    def cleanup_old_experiments(self, keep_recent: int = 10) -> None:
        """
        Clean up old experiments, keeping only the most recent ones
        
        Args:
            keep_recent: Number of recent experiments to keep
        """
        experiment_dirs = []
        
        for item in os.listdir(self.experiment_dir):
            item_path = os.path.join(self.experiment_dir, item)
            if os.path.isdir(item_path):
                experiment_dirs.append((item, os.path.getmtime(item_path)))
        
        # Sort by modification time, newest first
        experiment_dirs.sort(key=lambda x: x[1], reverse=True)
        
        # Remove old experiments
        for exp_name, _ in experiment_dirs[keep_recent:]:
            exp_path = os.path.join(self.experiment_dir, exp_name)
            try:
                import shutil
                shutil.rmtree(exp_path)
                logger.info(f"Removed old experiment: {exp_name}")
            except Exception as e:
                logger.warning(f"Could not remove experiment {exp_name}: {e}")
        
        logger.info(f"Cleanup complete. Kept {min(len(experiment_dirs), keep_recent)} recent experiments.")