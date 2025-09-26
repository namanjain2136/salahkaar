# SALAHKAAR: Structural Uncertainty in Symbolic Regression for Financial Time Series

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

SALAHKAAR is a comprehensive framework for quantifying structural uncertainty in symbolic regression applied to financial time series analysis. The system implements multi-scale symbolic regression, Bayesian model averaging, regime-aware analysis, and advanced uncertainty quantification techniques.

## 🚀 Quick Start

### Single-Command Reproduction

```bash
# For Unix/Linux/MacOS
bash reproduce_results.sh

# For Windows
reproduce_results.bat
```

### Manual Execution

```bash
# Install dependencies
pip install -r requirements.txt

# Run with default configuration
python main.py --config configs/default_config.yaml

# Run with custom symbols and date range
python main.py --symbols SPY AAPL GOOGL --start-date 2020-01-01 --end-date 2024-01-01

# Quick analysis (reduced parameters for faster execution)
python main.py --mode fast --symbols SPY

# Debug mode (minimal parameters for testing)
python main.py --mode debug --symbols SPY --start-date 2023-10-01 --end-date 2023-12-31
```

## 📋 Features

### Core Components

- **Multi-Scale Symbolic Regression**: Genetic programming-based symbolic regression across multiple time scales (1-day, 1-week, 1-month, 3-month)
- **Bayesian Model Averaging**: Probabilistic ensemble weighting with posterior computation and multiple likelihood methods
- **Regime-Aware Analysis**: Hidden Markov Model-based market regime detection with regime-specific modeling
- **Uncertainty Quantification**: Calibration assessment, reliability diagrams, conformal prediction intervals
- **Comprehensive Evaluation**: Statistical testing, baseline comparisons, and performance metrics

### Advanced Features

- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR, Moving Averages
- **Interactive Visualizations**: Plotly-based dashboards with multi-scale analysis plots
- **Reproducibility Management**: Complete experiment tracking with configuration versioning
- **Cross-Asset Analysis**: Multi-symbol analysis with cross-correlation insights
- **Financial Metrics**: Sharpe ratio, maximum drawdown, directional accuracy

## 🏗️ Architecture

```
SALAHKAAR/
├── src/
│   ├── core/
│   │   └── symbolic_regression.py    # Multi-scale symbolic regression
│   ├── models/
│   │   └── regime_aware_sr.py        # Regime-aware SALAHKAAR
│   ├── evaluation/
│   │   └── comprehensive_evaluation.py # Evaluation framework
│   ├── uncertainty/
│   │   ├── bayesian_averaging.py     # Bayesian model averaging
│   │   └── uncertainty_quantifier.py # Uncertainty quantification
│   └── utils/
│       ├── data_utils.py             # Financial data utilities
│       └── visualization.py          # Visualization tools
├── configs/
│   └── default_config.yaml          # Default configuration
├── experiments/                     # Experiment results
├── data/                           # Data cache
├── main.py                         # Main entry point
└── reproduce_results.sh            # Single-command reproduction
```

## 🔧 Configuration

The system uses YAML configuration files for comprehensive customization:

```yaml
# Data configuration
symbols: ["SPY", "QQQ", "IWM"]
data:
  start_date: "2020-01-01"
  end_date: "2024-01-01"
  technical_indicators: ["SMA_20", "EMA_50", "RSI_14", "MACD", "BB_BANDS"]

# Model configuration
model:
  time_scales: [1, 5, 22, 66]
  population_size: 100
  n_generations: 50
  ensemble_size: 20

# Analysis options
regime_analysis:
  enabled: true
  n_regimes: 3

uncertainty:
  confidence_levels: [0.68, 0.90, 0.95]
  conformal_prediction: true
```

## 📊 Output

SALAHKAAR generates comprehensive analysis results:

### Generated Files

- **Executive Summary** (`executive_summary.md`): Key findings and performance metrics
- **Experiment Report** (`experiment_report.md`): Detailed analysis documentation
- **Interactive Plots**: Multi-scale analysis, uncertainty calibration, regime analysis
- **Configuration Backup**: Complete reproducibility information
- **Raw Results**: Predictions, uncertainties, and model parameters

### Visualization Dashboard

- Multi-scale prediction analysis
- Uncertainty calibration plots
- Regime transition analysis
- Performance comparison charts
- Interactive financial dashboards

## 🧪 Testing

Run the test suite to validate functionality:

```bash
# Run all tests
python -m pytest tests/

# Run specific test module
python -m pytest tests/test_symbolic_regression.py

# Run with coverage
python -m pytest --cov=src tests/
```

## 📈 Use Cases

### Financial Applications

- **Risk Management**: Quantify model uncertainty for risk-adjusted returns
- **Portfolio Optimization**: Multi-scale analysis for different investment horizons  
- **Regime Detection**: Identify market conditions and adapt strategies
- **Stress Testing**: Evaluate model performance across market regimes

### Research Applications

- **Model Selection**: Compare symbolic regression models with uncertainty quantification
- **Feature Analysis**: Understand importance of technical indicators across time scales
- **Methodology Validation**: Reproduce results and validate methodology robustness

## 🔬 Methodology

SALAHKAAR implements state-of-the-art techniques:

1. **Multi-Scale Analysis**: Captures temporal dependencies across different horizons
2. **Genetic Programming**: Discovers optimal mathematical relationships automatically
3. **Bayesian Framework**: Provides principled uncertainty quantification
4. **Regime Detection**: Adapts to changing market conditions
5. **Calibration Assessment**: Ensures reliable uncertainty estimates

## 📦 Dependencies

### Core Dependencies
- `numpy>=1.21.0` - Numerical computing
- `pandas>=1.3.0` - Data manipulation
- `scikit-learn>=1.0.0` - Machine learning utilities
- `torch>=1.10.0` - Deep learning framework
- `deap>=1.3.1` - Genetic programming

### Financial & Analysis
- `yfinance>=0.1.87` - Financial data
- `ta>=0.10.2` - Technical analysis
- `statsmodels>=0.13.0` - Statistical modeling
- `hmmlearn>=0.2.7` - Hidden Markov models

### Visualization
- `matplotlib>=3.4.0` - Static plots
- `seaborn>=0.11.0` - Statistical visualization  
- `plotly>=5.3.0` - Interactive dashboards

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Clone the repository
git clone https://github.com/your-username/salahkaar.git
cd salahkaar

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Run tests
python -m pytest
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Support

- **Issues**: Report bugs or request features via [GitHub Issues](https://github.com/your-username/salahkaar/issues)
- **Documentation**: Detailed documentation available in `docs/`
- **Examples**: Jupyter notebooks in `notebooks/` directory

## 📚 Citation

If you use SALAHKAAR in your research, please cite:

```bibtex
@software{salahkaar2024,
  title={SALAHKAAR: Structural Uncertainty in Symbolic Regression for Financial Time Series},
  author={[Your Name]},
  year={2024},
  url={https://github.com/your-username/salahkaar}
}
```

## 🏆 Acknowledgments

- Genetic programming implementation based on DEAP library
- Financial data provided by Yahoo Finance
- Inspired by research in symbolic regression and uncertainty quantification
- Built with modern Python scientific computing stack

---

**SALAHKAAR** - *Enabling risk-aware financial analysis through structural uncertainty quantification*