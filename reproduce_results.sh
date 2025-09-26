#!/bin/bash

# SALAHKAAR Reproduction Script
# Single-command reproduction of all analysis results
# As specified in Deliverable F: Code & Reproducibility Deliverables

echo "============================================"
echo "SALAHKAAR: Single-Command Reproduction"
echo "Structural Uncertainty in Financial SR"
echo "============================================"
echo ""

# Function to check command success
check_success() {
    if [ $? -ne 0 ]; then
        echo "ERROR: $1 failed"
        exit 1
    fi
}

# Function to check if Python package is installed
check_python_package() {
    python -c "import $1" 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "Installing $1..."
        pip install $2
        check_success "Installing $2"
    fi
}

# Set script directory as working directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Working directory: $SCRIPT_DIR"
echo ""

# Step 1: Check Python environment
echo "Step 1: Checking Python environment..."
python --version
check_success "Python check"

# Check if pip is available
which pip > /dev/null
if [ $? -ne 0 ]; then
    echo "ERROR: pip not found. Please install pip."
    exit 1
fi

# Step 2: Install dependencies
echo ""
echo "Step 2: Installing/checking dependencies..."

# Check for requirements.txt
if [ -f "requirements.txt" ]; then
    echo "Installing from requirements.txt..."
    pip install -r requirements.txt
    check_success "Installing requirements"
else
    echo "No requirements.txt found. Installing core dependencies..."
    
    # Core scientific computing
    check_python_package "numpy" "numpy>=1.21.0"
    check_python_package "pandas" "pandas>=1.3.0"
    check_python_package "scipy" "scipy>=1.7.0"
    check_python_package "scikit_learn" "scikit-learn>=1.0.0"
    
    # Financial data
    check_python_package "yfinance" "yfinance>=0.1.87"
    check_python_package "ta" "ta>=0.10.2"
    
    # Machine learning
    check_python_package "torch" "torch>=1.10.0"
    check_python_package "deap" "deap>=1.3.1"
    
    # Visualization
    check_python_package "matplotlib" "matplotlib>=3.4.0"
    check_python_package "seaborn" "seaborn>=0.11.0"
    check_python_package "plotly" "plotly>=5.3.0"
    
    # Statistical analysis
    check_python_package "statsmodels" "statsmodels>=0.13.0"
    
    # Configuration and utilities
    check_python_package "yaml" "PyYAML>=6.0"
    check_python_package "tqdm" "tqdm>=4.62.0"
fi

echo "Dependencies installation completed."

# Step 3: Create necessary directories
echo ""
echo "Step 3: Creating directory structure..."
mkdir -p experiments
mkdir -p data/cache
mkdir -p configs
mkdir -p results
mkdir -p logs
echo "Directories created."

# Step 4: Check configuration file
echo ""
echo "Step 4: Checking configuration..."
CONFIG_FILE="configs/default_config.yaml"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "WARNING: Default configuration not found at $CONFIG_FILE"
    echo "The main script will use minimal default settings."
else
    echo "Configuration file found: $CONFIG_FILE"
fi

# Step 5: Run quick validation
echo ""
echo "Step 5: Running system validation..."

# Test basic imports
python -c "
import sys
sys.path.insert(0, 'src')

try:
    from src.core.symbolic_regression import MultiScaleSymbolicRegressor
    from src.models.regime_aware_sr import RegimeAwareSALAHKAAR
    from src.evaluation.comprehensive_evaluation import SALAHKAAREvaluator
    from src.uncertainty.bayesian_averaging import BayesianModelAveraging
    from src.uncertainty.uncertainty_quantifier import UncertaintyQuantifier
    from src.utils.data_utils import FinancialDataLoader
    from src.utils.visualization import SALAHKAARVisualizer
    print('✓ All SALAHKAAR modules imported successfully')
except ImportError as e:
    print(f'✗ Import error: {e}')
    sys.exit(1)
" 2>/dev/null

check_success "Module import validation"

# Step 6: Run main analysis
echo ""
echo "Step 6: Running SALAHKAAR analysis..."
echo "This may take several minutes depending on configuration..."
echo ""

# Default analysis with standard configuration
LOG_FILE="logs/salahkaar_$(date +%Y%m%d_%H%M%S).log"
echo "Logging to: $LOG_FILE"
echo ""

python main.py \
    --config "$CONFIG_FILE" \
    --mode full \
    --log-level INFO \
    --log-file "$LOG_FILE"

MAIN_EXIT_CODE=$?

echo ""
if [ $MAIN_EXIT_CODE -eq 0 ]; then
    echo "✓ SALAHKAAR analysis completed successfully!"
    echo ""
    echo "Results location:"
    LATEST_EXPERIMENT=$(ls -t experiments/ | head -n 1 2>/dev/null)
    if [ -n "$LATEST_EXPERIMENT" ]; then
        echo "  Experiment: experiments/$LATEST_EXPERIMENT/"
        echo "  Plots: experiments/$LATEST_EXPERIMENT/plots/"
        echo "  Data: experiments/$LATEST_EXPERIMENT/data/"
        echo "  Report: experiments/$LATEST_EXPERIMENT/experiment_report.md"
    fi
    echo "  Log: $LOG_FILE"
    
    # Step 7: Generate summary
    echo ""
    echo "Step 7: Generating reproduction summary..."
    
    SUMMARY_FILE="results/reproduction_summary_$(date +%Y%m%d_%H%M%S).md"
    cat > "$SUMMARY_FILE" << EOF
# SALAHKAAR Reproduction Summary

**Date:** $(date)
**Working Directory:** $SCRIPT_DIR
**Configuration:** $CONFIG_FILE
**Log File:** $LOG_FILE

## Environment Information
- **Python Version:** $(python --version)
- **Operating System:** $(uname -s) $(uname -r)
- **Architecture:** $(uname -m)

## Analysis Results
- **Status:** ✓ SUCCESS
- **Experiment Directory:** experiments/$LATEST_EXPERIMENT/
- **Analysis Mode:** Full analysis with default configuration

## Key Files Generated
- Configuration used: $CONFIG_FILE
- Execution log: $LOG_FILE
- Results directory: experiments/$LATEST_EXPERIMENT/
- Summary report: experiments/$LATEST_EXPERIMENT/executive_summary.md
- Detailed report: experiments/$LATEST_EXPERIMENT/experiment_report.md

## Reproduction Instructions
To reproduce these exact results:

1. Use the same configuration file: $CONFIG_FILE
2. Run with the same random seed (specified in config)
3. Use the same data date range (specified in config)
4. Execute: \`bash reproduce_results.sh\`

## Next Steps
- Review results in experiments/$LATEST_EXPERIMENT/
- Examine plots in experiments/$LATEST_EXPERIMENT/plots/
- Check executive_summary.md for key findings
- Consult experiment_report.md for detailed analysis

---
Generated by SALAHKAAR reproduction script
EOF

    echo "Reproduction summary saved to: $SUMMARY_FILE"
    
else
    echo "✗ SALAHKAAR analysis failed with exit code $MAIN_EXIT_CODE"
    echo "Check log file for details: $LOG_FILE"
    echo ""
    echo "Common issues:"
    echo "- Missing dependencies (check requirements.txt)"
    echo "- Insufficient memory for large datasets"
    echo "- Network issues downloading financial data"
    echo "- Invalid configuration parameters"
    exit $MAIN_EXIT_CODE
fi

echo ""
echo "============================================"
echo "SALAHKAAR Reproduction Completed"
echo "============================================"

# Optional: Quick mode reproduction example
echo ""
echo "For faster reproduction (reduced parameters), run:"
echo "  python main.py --mode fast --symbols SPY --start-date 2023-01-01 --end-date 2023-12-31"
echo ""
echo "For debugging/testing (minimal parameters), run:"
echo "  python main.py --mode debug --symbols SPY --start-date 2023-10-01 --end-date 2023-12-31"
echo ""