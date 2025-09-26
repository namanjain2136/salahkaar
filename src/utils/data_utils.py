"""
SALAHKAAR: Data Handling and Preprocessing Utilities
Implements financial data handling, technical indicators, and preprocessing
"""

import pandas as pd
import numpy as np
import yfinance as yf
import warnings
from typing import Dict, List, Optional, Tuple, Union
import logging
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler

warnings.filterwarnings('ignore', category=FutureWarning)
logger = logging.getLogger(__name__)

class FinancialDataLoader:
    """
    Financial data loading and preprocessing for SALAHKAAR
    
    Features:
    - Multi-source data loading (Yahoo Finance, CSV, APIs)
    - Technical indicators computation
    - Multi-scale data preparation
    - Missing data handling
    - Feature engineering for symbolic regression
    """
    
    def __init__(self, 
                 cache_data: bool = True,
                 cache_dir: str = "data/cache/"):
        """
        Initialize financial data loader
        
        Args:
            cache_data: Whether to cache downloaded data
            cache_dir: Directory for cached data
        """
        self.cache_data = cache_data
        self.cache_dir = cache_dir
        self.data_cache = {}
        
        logger.info("FinancialDataLoader initialized")
    
    def load_stock_data(self, 
                       symbol: str, 
                       start_date: str, 
                       end_date: str,
                       source: str = "yahoo") -> pd.DataFrame:
        """
        Load stock price data from various sources
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL', 'SPY')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format  
            source: Data source ('yahoo', 'csv', 'alpha_vantage')
            
        Returns:
            DataFrame with OHLCV data
        """
        cache_key = f"{symbol}_{start_date}_{end_date}_{source}"
        
        # Check cache first
        if cache_key in self.data_cache:
            logger.info(f"Loading {symbol} from cache")
            return self.data_cache[cache_key].copy()
        
        logger.info(f"Loading {symbol} data from {source} ({start_date} to {end_date})")
        
        try:
            if source.lower() == "yahoo":
                data = self._load_yahoo_data(symbol, start_date, end_date)
            elif source.lower() == "csv":
                data = self._load_csv_data(symbol, start_date, end_date)
            else:
                raise ValueError(f"Unsupported data source: {source}")
            
            if data.empty:
                logger.warning(f"No data retrieved for {symbol}")
                return pd.DataFrame()
            
            # Cache the data
            if self.cache_data:
                self.data_cache[cache_key] = data.copy()
            
            logger.info(f"Successfully loaded {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            logger.error(f"Error loading data for {symbol}: {e}")
            return pd.DataFrame()
    
    def _load_yahoo_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load data from Yahoo Finance"""
        
        ticker = yf.Ticker(symbol)
        data = ticker.history(start=start_date, end=end_date, auto_adjust=True)
        
        if data.empty:
            return pd.DataFrame()
        
        # Standardize column names
        data = data.rename(columns={
            'Open': 'Open',
            'High': 'High', 
            'Low': 'Low',
            'Close': 'Close',
            'Volume': 'Volume'
        })
        
        # Ensure we have the required columns
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_columns:
            if col not in data.columns:
                logger.warning(f"Missing column {col} for {symbol}")
                data[col] = np.nan
        
        return data[required_columns]
    
    def _load_csv_data(self, filepath: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load data from CSV file"""
        
        try:
            data = pd.read_csv(filepath, index_col=0, parse_dates=True)
            
            # Filter by date range
            mask = (data.index >= start_date) & (data.index <= end_date)
            data = data.loc[mask]
            
            return data
            
        except Exception as e:
            logger.error(f"Error loading CSV data from {filepath}: {e}")
            return pd.DataFrame()
    
    def compute_technical_indicators(self, 
                                   data: pd.DataFrame,
                                   indicators: List[str] = None) -> pd.DataFrame:
        """
        Compute technical indicators for financial analysis
        
        Args:
            data: OHLCV DataFrame
            indicators: List of indicators to compute
            
        Returns:
            DataFrame with technical indicators added
        """
        if indicators is None:
            indicators = ['SMA_20', 'EMA_50', 'RSI_14', 'MACD', 'BB_BANDS', 'VOLUME_SMA', 'ATR']
        
        logger.info(f"Computing technical indicators: {indicators}")
        
        result = data.copy()
        
        try:
            # Simple Moving Averages
            if 'SMA_20' in indicators:
                result['SMA_20'] = data['Close'].rolling(window=20).mean()
            if 'SMA_50' in indicators:
                result['SMA_50'] = data['Close'].rolling(window=50).mean()
            
            # Exponential Moving Averages  
            if 'EMA_50' in indicators:
                result['EMA_50'] = data['Close'].ewm(span=50).mean()
            if 'EMA_12' in indicators:
                result['EMA_12'] = data['Close'].ewm(span=12).mean()
            if 'EMA_26' in indicators:
                result['EMA_26'] = data['Close'].ewm(span=26).mean()
            
            # RSI (Relative Strength Index)
            if 'RSI_14' in indicators:
                result['RSI_14'] = self._compute_rsi(data['Close'], window=14)
            
            # MACD (Moving Average Convergence Divergence)
            if 'MACD' in indicators:
                macd_data = self._compute_macd(data['Close'])
                result = pd.concat([result, macd_data], axis=1)
            
            # Bollinger Bands
            if 'BB_BANDS' in indicators:
                bb_data = self._compute_bollinger_bands(data['Close'])
                result = pd.concat([result, bb_data], axis=1)
            
            # Volume indicators
            if 'VOLUME_SMA' in indicators:
                result['Volume_SMA_20'] = data['Volume'].rolling(window=20).mean()
                result['Volume_Ratio'] = data['Volume'] / result['Volume_SMA_20']
            
            # Average True Range (Volatility measure)
            if 'ATR' in indicators:
                result['ATR_14'] = self._compute_atr(data, window=14)
            
            # Price-based features
            result['Price_Change'] = data['Close'].pct_change()
            result['Log_Return'] = np.log(data['Close'] / data['Close'].shift(1))
            result['High_Low_Ratio'] = data['High'] / data['Low']
            result['Close_Open_Ratio'] = data['Close'] / data['Open']
            
            # Volatility measures
            result['Volatility_5d'] = result['Price_Change'].rolling(window=5).std()
            result['Volatility_20d'] = result['Price_Change'].rolling(window=20).std()
            
            logger.info(f"Successfully computed {len(indicators)} technical indicators")
            
        except Exception as e:
            logger.error(f"Error computing technical indicators: {e}")
        
        return result
    
    def _compute_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Compute Relative Strength Index"""
        
        delta = prices.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _compute_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """Compute MACD indicator"""
        
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        
        return pd.DataFrame({
            'MACD': macd_line,
            'MACD_Signal': signal_line,
            'MACD_Histogram': histogram
        })
    
    def _compute_bollinger_bands(self, prices: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
        """Compute Bollinger Bands"""
        
        sma = prices.rolling(window=window).mean()
        std = prices.rolling(window=window).std()
        
        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)
        
        # Band position (where current price is relative to bands)
        band_position = (prices - lower_band) / (upper_band - lower_band)
        
        return pd.DataFrame({
            'BB_Upper': upper_band,
            'BB_Lower': lower_band,
            'BB_Middle': sma,
            'BB_Width': upper_band - lower_band,
            'BB_Position': band_position
        })
    
    def _compute_atr(self, data: pd.DataFrame, window: int = 14) -> pd.Series:
        """Compute Average True Range"""
        
        high_low = data['High'] - data['Low']
        high_close = np.abs(data['High'] - data['Close'].shift())
        low_close = np.abs(data['Low'] - data['Close'].shift())
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=window).mean()
        
        return atr
    
    def prepare_features_for_sr(self, 
                               data: pd.DataFrame,
                               target_col: str = 'Close',
                               feature_cols: List[str] = None,
                               scaling: str = 'standard') -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features for symbolic regression
        
        Args:
            data: DataFrame with technical indicators
            target_col: Name of target column
            feature_cols: List of feature columns to use
            scaling: Scaling method ('standard', 'minmax', 'none')
            
        Returns:
            Tuple of (features, target, feature_names)
        """
        logger.info("Preparing features for symbolic regression")
        
        if feature_cols is None:
            # Default feature set for financial SR
            feature_cols = [
                'Price_Change', 'Log_Return', 'Volatility_5d', 'Volatility_20d',
                'RSI_14', 'MACD', 'BB_Position', 'Volume_Ratio', 'ATR_14'
            ]
        
        # Filter available columns
        available_features = [col for col in feature_cols if col in data.columns]
        
        if len(available_features) == 0:
            logger.error("No valid feature columns found")
            return np.array([]), np.array([]), []
        
        logger.info(f"Using features: {available_features}")
        
        # Extract features and target
        feature_data = data[available_features].copy()
        
        # Handle target (next period return or price change)
        if target_col == 'next_return':
            target_data = data['Price_Change'].shift(-1)  # Next period return
        elif target_col == 'next_close':
            target_data = data['Close'].shift(-1)  # Next period close price
        else:
            target_data = data[target_col]
        
        # Remove rows with NaN values
        combined_data = pd.concat([feature_data, target_data.rename('target')], axis=1)
        clean_data = combined_data.dropna()
        
        if len(clean_data) == 0:
            logger.error("No valid samples after removing NaN values")
            return np.array([]), np.array([]), []
        
        X = clean_data[available_features].values
        y = clean_data['target'].values
        
        # Feature scaling
        if scaling == 'standard':
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        elif scaling == 'minmax':
            scaler = MinMaxScaler()
            X = scaler.fit_transform(X)
        elif scaling == 'none':
            pass  # No scaling
        else:
            logger.warning(f"Unknown scaling method: {scaling}, using no scaling")
        
        logger.info(f"Prepared {X.shape[0]} samples with {X.shape[1]} features")
        return X, y, available_features
    
    def create_multiscale_dataset(self, 
                                 data: pd.DataFrame, 
                                 scales: List[int] = [1, 5, 22, 66]) -> Dict[int, pd.DataFrame]:
        """
        Create multi-scale versions of the dataset
        
        Args:
            data: Original daily data
            scales: List of time scales (in days)
            
        Returns:
            Dictionary mapping scales to resampled dataframes
        """
        logger.info(f"Creating multi-scale dataset with scales: {scales}")
        
        multiscale_data = {}
        
        for scale in scales:
            if scale == 1:
                # Daily data (no resampling)
                multiscale_data[scale] = data.copy()
            else:
                # Resample to larger time scale
                logger.info(f"Resampling to {scale}-day scale")
                
                # Aggregation rules for different column types
                agg_rules = {
                    'Open': 'first',
                    'High': 'max',
                    'Low': 'min', 
                    'Close': 'last',
                    'Volume': 'mean'
                }
                
                # For technical indicators, use appropriate aggregation
                for col in data.columns:
                    if col not in agg_rules:
                        if 'Price_Change' in col or 'Return' in col:
                            agg_rules[col] = 'sum'  # Cumulative returns
                        elif 'RSI' in col or 'MACD' in col or 'BB' in col:
                            agg_rules[col] = 'last'  # Use last value in period
                        elif 'Volume' in col:
                            agg_rules[col] = 'mean'
                        elif 'Volatility' in col or 'ATR' in col:
                            agg_rules[col] = 'mean'
                        else:
                            agg_rules[col] = 'last'
                
                try:
                    # Resample using business days
                    resampled = data.resample(f'{scale}D').agg(agg_rules)
                    resampled = resampled.dropna()
                    
                    if len(resampled) < 20:
                        logger.warning(f"Insufficient data for {scale}-day scale ({len(resampled)} samples)")
                        continue
                    
                    # Recompute some indicators that don't aggregate well
                    resampled = self._recompute_scale_indicators(resampled, scale)
                    
                    multiscale_data[scale] = resampled
                    logger.info(f"Created {scale}-day dataset with {len(resampled)} samples")
                    
                except Exception as e:
                    logger.warning(f"Failed to create {scale}-day scale: {e}")
                    continue
        
        return multiscale_data
    
    def _recompute_scale_indicators(self, data: pd.DataFrame, scale: int) -> pd.DataFrame:
        """Recompute indicators that don't aggregate well across time scales"""
        
        result = data.copy()
        
        # Recompute price change and returns for the new time scale
        if 'Close' in data.columns:
            result['Price_Change'] = data['Close'].pct_change()
            result['Log_Return'] = np.log(data['Close'] / data['Close'].shift(1))
        
        # Recompute volatility measures
        if 'Price_Change' in result.columns:
            # Adjust window sizes for different scales
            vol_window = max(2, 5 // scale)
            result['Volatility_5d'] = result['Price_Change'].rolling(window=vol_window).std()
            
            vol_window_long = max(3, 20 // scale)  
            result['Volatility_20d'] = result['Price_Change'].rolling(window=vol_window_long).std()
        
        return result
    
    def load_market_data_bundle(self, 
                              symbols: List[str],
                              start_date: str,
                              end_date: str,
                              include_market_indices: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Load data for multiple symbols and market indices
        
        Args:
            symbols: List of stock symbols
            start_date: Start date
            end_date: End date
            include_market_indices: Whether to include market indices (SPY, VIX, etc.)
            
        Returns:
            Dictionary mapping symbols to their data
        """
        logger.info(f"Loading data bundle for {len(symbols)} symbols")
        
        data_bundle = {}
        
        # Add market indices
        market_symbols = symbols.copy()
        if include_market_indices:
            market_indices = ['SPY', '^VIX', '^TNX', 'GLD', 'TLT']  # S&P 500, VIX, 10Y Treasury, Gold, Long-term Treasury
            market_symbols.extend(market_indices)
        
        for symbol in market_symbols:
            try:
                data = self.load_stock_data(symbol, start_date, end_date)
                if not data.empty:
                    # Add technical indicators
                    data_with_indicators = self.compute_technical_indicators(data)
                    data_bundle[symbol] = data_with_indicators
                    
                else:
                    logger.warning(f"No data loaded for {symbol}")
                    
            except Exception as e:
                logger.error(f"Failed to load data for {symbol}: {e}")
                continue
        
        logger.info(f"Successfully loaded data for {len(data_bundle)} symbols")
        return data_bundle
    
    def compute_cross_asset_features(self, 
                                   data_bundle: Dict[str, pd.DataFrame],
                                   base_symbol: str) -> pd.DataFrame:
        """
        Compute cross-asset features (correlations, ratios, etc.)
        
        Args:
            data_bundle: Dictionary of symbol -> DataFrame
            base_symbol: Base symbol to compute relative features
            
        Returns:
            DataFrame with cross-asset features
        """
        logger.info(f"Computing cross-asset features relative to {base_symbol}")
        
        if base_symbol not in data_bundle:
            logger.error(f"Base symbol {base_symbol} not found in data bundle")
            return pd.DataFrame()
        
        base_data = data_bundle[base_symbol].copy()
        
        # Add market-relative features
        if 'SPY' in data_bundle:
            spy_data = data_bundle['SPY']
            # Align dates
            common_dates = base_data.index.intersection(spy_data.index)
            if len(common_dates) > 0:
                base_aligned = base_data.loc[common_dates]
                spy_aligned = spy_data.loc[common_dates]
                
                # Relative performance metrics
                base_data.loc[common_dates, 'Beta_SPY'] = self._compute_rolling_beta(
                    base_aligned['Price_Change'], spy_aligned['Price_Change']
                )
                base_data.loc[common_dates, 'Alpha_SPY'] = (
                    base_aligned['Price_Change'] - base_data.loc[common_dates, 'Beta_SPY'] * spy_aligned['Price_Change']
                ).rolling(window=20).mean()
        
        # Add VIX features if available
        if '^VIX' in data_bundle:
            vix_data = data_bundle['^VIX']
            common_dates = base_data.index.intersection(vix_data.index)
            if len(common_dates) > 0:
                vix_aligned = vix_data.loc[common_dates]
                base_data.loc[common_dates, 'VIX_Level'] = vix_aligned['Close']
                base_data.loc[common_dates, 'VIX_Change'] = vix_aligned['Price_Change']
        
        # Sector rotation features (if multiple stocks)
        stock_symbols = [s for s in data_bundle.keys() if not s.startswith('^') and s not in ['SPY', 'GLD', 'TLT']]
        if len(stock_symbols) > 1:
            # Compute relative strength vs peers
            price_changes = pd.DataFrame({
                symbol: data_bundle[symbol]['Price_Change'] 
                for symbol in stock_symbols if symbol in data_bundle
            })
            
            if base_symbol in price_changes.columns:
                # Relative performance ranking
                peer_ranking = price_changes.rank(axis=1, pct=True)
                if base_symbol in peer_ranking.columns:
                    common_dates = base_data.index.intersection(peer_ranking.index)
                    base_data.loc[common_dates, 'Peer_Ranking'] = peer_ranking.loc[common_dates, base_symbol]
        
        return base_data
    
    def _compute_rolling_beta(self, 
                             stock_returns: pd.Series, 
                             market_returns: pd.Series, 
                             window: int = 20) -> pd.Series:
        """Compute rolling beta coefficient"""
        
        def beta_calc(x, y):
            if len(x) < 2 or len(y) < 2:
                return np.nan
            try:
                covariance = np.cov(x, y)[0, 1]
                market_variance = np.var(y)
                return covariance / market_variance if market_variance > 0 else np.nan
            except:
                return np.nan
        
        # Rolling window calculation
        rolling_beta = pd.Series(index=stock_returns.index, dtype=float)
        
        for i in range(window, len(stock_returns)):
            stock_window = stock_returns.iloc[i-window:i]
            market_window = market_returns.iloc[i-window:i]
            
            # Remove NaN values
            valid_data = pd.concat([stock_window, market_window], axis=1).dropna()
            if len(valid_data) >= window // 2:  # Need at least half the window
                beta = beta_calc(valid_data.iloc[:, 0], valid_data.iloc[:, 1])
                rolling_beta.iloc[i] = beta
        
        return rolling_beta
    
    def detect_market_regimes(self, 
                            data: pd.DataFrame,
                            method: str = 'volatility_threshold',
                            **kwargs) -> pd.Series:
        """
        Simple market regime detection
        
        Args:
            data: DataFrame with price data
            method: Detection method ('volatility_threshold', 'trend_based')
            
        Returns:
            Series with regime labels
        """
        logger.info(f"Detecting market regimes using {method} method")
        
        if 'Volatility_20d' not in data.columns:
            # Compute volatility if not available
            if 'Price_Change' in data.columns:
                data = data.copy()
                data['Volatility_20d'] = data['Price_Change'].rolling(20).std()
            else:
                logger.error("Cannot detect regimes: no volatility data available")
                return pd.Series(index=data.index, dtype=str)
        
        regimes = pd.Series(index=data.index, dtype=str)
        
        if method == 'volatility_threshold':
            # Simple volatility-based regime detection
            vol_threshold_high = kwargs.get('vol_high', 0.02)  # 2% daily volatility
            vol_threshold_low = kwargs.get('vol_low', 0.008)   # 0.8% daily volatility
            
            high_vol = data['Volatility_20d'] > vol_threshold_high
            low_vol = data['Volatility_20d'] < vol_threshold_low
            
            regimes[high_vol] = 'High_Volatility'
            regimes[low_vol] = 'Low_Volatility'  
            regimes[~(high_vol | low_vol)] = 'Medium_Volatility'
            
        elif method == 'trend_based':
            # Trend-based regime detection
            if 'SMA_20' in data.columns and 'SMA_50' in data.columns:
                bullish = (data['Close'] > data['SMA_20']) & (data['SMA_20'] > data['SMA_50'])
                bearish = (data['Close'] < data['SMA_20']) & (data['SMA_20'] < data['SMA_50'])
                
                regimes[bullish] = 'Bull_Market'
                regimes[bearish] = 'Bear_Market'
                regimes[~(bullish | bearish)] = 'Sideways_Market'
            else:
                logger.warning("Cannot use trend_based method: missing SMA indicators")
                regimes[:] = 'Unknown'
        
        return regimes
    
    def validate_data_quality(self, data: pd.DataFrame) -> Dict[str, any]:
        """
        Validate data quality and report issues
        
        Args:
            data: DataFrame to validate
            
        Returns:
            Dictionary with validation results
        """
        logger.info("Validating data quality")
        
        validation_report = {
            'total_rows': len(data),
            'total_columns': len(data.columns),
            'missing_data': {},
            'data_quality_issues': [],
            'statistics': {}
        }
        
        # Check for missing data
        for col in data.columns:
            missing_count = data[col].isna().sum()
            missing_pct = (missing_count / len(data)) * 100
            validation_report['missing_data'][col] = {
                'count': missing_count,
                'percentage': missing_pct
            }
            
            if missing_pct > 50:
                validation_report['data_quality_issues'].append(
                    f"Column '{col}' has {missing_pct:.1f}% missing values"
                )
        
        # Check for data anomalies
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            col_data = data[col].dropna()
            if len(col_data) == 0:
                continue
                
            # Basic statistics
            validation_report['statistics'][col] = {
                'mean': float(col_data.mean()),
                'std': float(col_data.std()),
                'min': float(col_data.min()),
                'max': float(col_data.max()),
                'skewness': float(stats.skew(col_data)),
                'kurtosis': float(stats.kurtosis(col_data))
            }
            
            # Outlier detection (simple z-score method)
            z_scores = np.abs(stats.zscore(col_data))
            outliers = np.sum(z_scores > 3)
            outlier_pct = (outliers / len(col_data)) * 100
            
            if outlier_pct > 5:
                validation_report['data_quality_issues'].append(
                    f"Column '{col}' has {outlier_pct:.1f}% outliers (|z-score| > 3)"
                )
        
        # Check date continuity for time series
        if isinstance(data.index, pd.DatetimeIndex):
            date_gaps = pd.date_range(
                start=data.index.min(), 
                end=data.index.max(), 
                freq='D'
            ).difference(data.index)
            
            if len(date_gaps) > 0:
                gap_pct = (len(date_gaps) / len(pd.date_range(data.index.min(), data.index.max(), freq='D'))) * 100
                validation_report['data_quality_issues'].append(
                    f"Found {len(date_gaps)} missing dates ({gap_pct:.1f}% of expected range)"
                )
        
        if validation_report['data_quality_issues']:
            logger.warning(f"Found {len(validation_report['data_quality_issues'])} data quality issues")
        else:
            logger.info("Data quality validation passed")
        
        return validation_report