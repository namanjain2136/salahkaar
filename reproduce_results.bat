@echo off
REM SALAHKAAR Reproduction Script for Windows
REM Single-command reproduction of all analysis results

echo ============================================
echo SALAHKAAR: Single-Command Reproduction
echo Structural Uncertainty in Financial SR
echo ============================================
echo.

REM Set working directory to script location
cd /d "%~dp0"
set SCRIPT_DIR=%CD%

echo Working directory: %SCRIPT_DIR%
echo.

REM Step 1: Check Python environment
echo Step 1: Checking Python environment...
python --version
if %errorlevel% neq 0 (
    echo ERROR: Python not found or not in PATH
    pause
    exit /b 1
)

REM Check pip
pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: pip not found. Please install pip.
    pause
    exit /b 1
)

REM Step 2: Install dependencies
echo.
echo Step 2: Installing/checking dependencies...

if exist "requirements.txt" (
    echo Installing from requirements.txt...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo ERROR: Failed to install requirements
        pause
        exit /b 1
    )
) else (
    echo No requirements.txt found. Installing core dependencies...
    pip install numpy>=1.21.0 pandas>=1.3.0 scipy>=1.7.0 scikit-learn>=1.0.0 yfinance>=0.1.87 ta>=0.10.2 torch>=1.10.0 deap>=1.3.1 matplotlib>=3.4.0 seaborn>=0.11.0 plotly>=5.3.0 statsmodels>=0.13.0 PyYAML>=6.0 tqdm>=4.62.0
    if %errorlevel% neq 0 (
        echo ERROR: Failed to install dependencies
        pause
        exit /b 1
    )
)

echo Dependencies installation completed.

REM Step 3: Create necessary directories
echo.
echo Step 3: Creating directory structure...
if not exist "experiments" mkdir experiments
if not exist "data" mkdir data
if not exist "data\cache" mkdir data\cache
if not exist "configs" mkdir configs
if not exist "results" mkdir results
if not exist "logs" mkdir logs
echo Directories created.

REM Step 4: Check configuration file
echo.
echo Step 4: Checking configuration...
set CONFIG_FILE=configs\default_config.yaml

if not exist "%CONFIG_FILE%" (
    echo WARNING: Default configuration not found at %CONFIG_FILE%
    echo The main script will use minimal default settings.
) else (
    echo Configuration file found: %CONFIG_FILE%
)

REM Step 5: Run validation
echo.
echo Step 5: Running system validation...

python -c "import sys; sys.path.insert(0, 'src'); from src.core.symbolic_regression import MultiScaleSymbolicRegressor; from src.models.regime_aware_sr import RegimeAwareSALAHKAAR; from src.evaluation.comprehensive_evaluation import SALAHKAAREvaluator; from src.uncertainty.bayesian_averaging import BayesianModelAveraging; from src.uncertainty.uncertainty_quantifier import UncertaintyQuantifier; from src.utils.data_utils import FinancialDataLoader; from src.utils.visualization import SALAHKAARVisualizer; print('✓ All SALAHKAAR modules imported successfully')" 2>nul

if %errorlevel% neq 0 (
    echo ✗ Module import validation failed
    pause
    exit /b 1
)

echo ✓ Module import validation successful

REM Step 6: Run main analysis
echo.
echo Step 6: Running SALAHKAAR analysis...
echo This may take several minutes depending on configuration...
echo.

REM Generate timestamp for log file
for /f "tokens=2 delims==" %%a in ('wmic OS Get localdatetime /value') do set "dt=%%a"
set "YY=%dt:~2,2%" & set "YYYY=%dt:~0,4%" & set "MM=%dt:~4,2%" & set "DD=%dt:~6,2%"
set "HH=%dt:~8,2%" & set "Min=%dt:~10,2%" & set "Sec=%dt:~12,2%"
set "timestamp=%YYYY%%MM%%DD%_%HH%%Min%%Sec%"

set LOG_FILE=logs\salahkaar_%timestamp%.log
echo Logging to: %LOG_FILE%
echo.

python main.py --config "%CONFIG_FILE%" --mode full --log-level INFO --log-file "%LOG_FILE%"

set MAIN_EXIT_CODE=%errorlevel%

echo.
if %MAIN_EXIT_CODE% equ 0 (
    echo ✓ SALAHKAAR analysis completed successfully!
    echo.
    echo Results location:
    
    REM Find latest experiment directory
    for /f "delims=" %%i in ('dir /b /od experiments 2^>nul ^| findstr /v "^$"') do set "LATEST_EXPERIMENT=%%i"
    
    if defined LATEST_EXPERIMENT (
        echo   Experiment: experiments\%LATEST_EXPERIMENT%\
        echo   Plots: experiments\%LATEST_EXPERIMENT%\plots\
        echo   Data: experiments\%LATEST_EXPERIMENT%\data\
        echo   Report: experiments\%LATEST_EXPERIMENT%\experiment_report.md
    )
    echo   Log: %LOG_FILE%
    
    REM Generate summary
    echo.
    echo Step 7: Generating reproduction summary...
    set SUMMARY_FILE=results\reproduction_summary_%timestamp%.md
    
    (
        echo # SALAHKAAR Reproduction Summary
        echo.
        echo **Date:** %date% %time%
        echo **Working Directory:** %SCRIPT_DIR%
        echo **Configuration:** %CONFIG_FILE%
        echo **Log File:** %LOG_FILE%
        echo.
        echo ## Environment Information
        echo - **Python Version:** 
        python --version
        echo - **Operating System:** %OS%
        echo - **Computer:** %COMPUTERNAME%
        echo.
        echo ## Analysis Results
        echo - **Status:** ✓ SUCCESS
        if defined LATEST_EXPERIMENT echo - **Experiment Directory:** experiments\%LATEST_EXPERIMENT%\
        echo - **Analysis Mode:** Full analysis with default configuration
        echo.
        echo ## Key Files Generated
        echo - Configuration used: %CONFIG_FILE%
        echo - Execution log: %LOG_FILE%
        if defined LATEST_EXPERIMENT (
            echo - Results directory: experiments\%LATEST_EXPERIMENT%\
            echo - Summary report: experiments\%LATEST_EXPERIMENT%\executive_summary.md
            echo - Detailed report: experiments\%LATEST_EXPERIMENT%\experiment_report.md
        )
        echo.
        echo ## Reproduction Instructions
        echo To reproduce these exact results:
        echo.
        echo 1. Use the same configuration file: %CONFIG_FILE%
        echo 2. Run with the same random seed ^(specified in config^)
        echo 3. Use the same data date range ^(specified in config^)
        echo 4. Execute: `reproduce_results.bat`
        echo.
        echo ## Next Steps
        if defined LATEST_EXPERIMENT (
            echo - Review results in experiments\%LATEST_EXPERIMENT%\
            echo - Examine plots in experiments\%LATEST_EXPERIMENT%\plots\
            echo - Check executive_summary.md for key findings
            echo - Consult experiment_report.md for detailed analysis
        )
        echo.
        echo ---
        echo Generated by SALAHKAAR reproduction script
    ) > "%SUMMARY_FILE%"
    
    echo Reproduction summary saved to: %SUMMARY_FILE%
    
) else (
    echo ✗ SALAHKAAR analysis failed with exit code %MAIN_EXIT_CODE%
    echo Check log file for details: %LOG_FILE%
    echo.
    echo Common issues:
    echo - Missing dependencies ^(check requirements.txt^)
    echo - Insufficient memory for large datasets
    echo - Network issues downloading financial data
    echo - Invalid configuration parameters
    pause
    exit /b %MAIN_EXIT_CODE%
)

echo.
echo ============================================
echo SALAHKAAR Reproduction Completed
echo ============================================

REM Optional usage examples
echo.
echo For faster reproduction ^(reduced parameters^), run:
echo   python main.py --mode fast --symbols SPY --start-date 2023-01-01 --end-date 2023-12-31
echo.
echo For debugging/testing ^(minimal parameters^), run:
echo   python main.py --mode debug --symbols SPY --start-date 2023-10-01 --end-date 2023-12-31
echo.

pause