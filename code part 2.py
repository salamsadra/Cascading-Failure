import yfinance as yf
import pandas as pd
import numpy as np
import time
import json
import os
from datetime import datetime, timedelta
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import random
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
from scipy import stats

# ==================== CONFIGURATION ====================
BASE_DIR = r"D:\Sadra Foroutan\Cascading Failures in DeFi Liquidity"
CRYPTO_NAMES_FILE = os.path.join(BASE_DIR, "crypto_names.csv")
DATA_DIR = os.path.join(BASE_DIR, "crypto_historical_data")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Create directories
for directory in [DATA_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# ==================== FEATURE ENGINEERING CLASS ====================
class CryptoFeatureEngineer:
    """Calculate all features from yFinance data"""
    
    @staticmethod
    def calculate_daily_log_returns(price_series):
        """Calculate daily log returns: log(P_t / P_{t-1})"""
        return np.log(price_series / price_series.shift(1))
    
    @staticmethod
    def calculate_momentum_measures(price_series, windows=[5, 10, 15, 20, 40, 80, 250, 500]):
        """Calculate momentum over various horizons (in days)"""
        momentum_features = {}
        
        # Convert weekly windows to daily (approximate)
        # 1 week = 5 trading days, 2 weeks = 10 days, etc.
        for window in windows:
            # Cumulative return over window
            momentum = (price_series / price_series.shift(window)) - 1
            momentum_features[f'MOMENTUM_{window}D'] = momentum
        
        return momentum_features
    
    @staticmethod
    def calculate_higher_moments(returns_series, window=20):
        """Calculate rolling skewness and kurtosis"""
        skewness = returns_series.rolling(window=window).skew()
        kurtosis = returns_series.rolling(window=window).kurt()
        
        return {
            'RETSKEW': skewness,
            'RETKURT': kurtosis
        }
    
    @staticmethod
    def calculate_volatility_measures(returns_series, windows=[5, 10, 20, 60]):
        """Calculate return volatility over different windows"""
        volatility_features = {}
        
        for window in windows:
            volatility = returns_series.rolling(window=window).std() * np.sqrt(252)  # Annualized
            volatility_features[f'RETVOL_{window}D'] = volatility
        
        return volatility_features
    
    @staticmethod
    def calculate_nvt_ratio(market_cap_series, volume_series, window=30):
        """Calculate NVT Ratio: Market Cap / Transaction Volume"""
        # Use rolling average for volume to smooth
        avg_volume = volume_series.rolling(window=window).mean()
        nvt_ratio = market_cap_series / (avg_volume * 30)  # Approximate monthly volume
        
        return nvt_ratio
    
    @staticmethod
    def calculate_illiquidity_index(volume_series, window=20):
        """Calculate illiquidity index: % of zero-volume days"""
        zero_volume = (volume_series == 0).rolling(window=window).mean()
        return zero_volume * 100  # As percentage
    
    @staticmethod
    def calculate_asset_age(date_series):
        """Calculate age in weeks since inception"""
        if len(date_series) > 0:
            first_date = date_series.min()
            age_in_days = (date_series - first_date).dt.days
            age_in_weeks = age_in_days / 7
            return age_in_weeks
        return pd.Series([0] * len(date_series))
    
    @staticmethod
    def calculate_liquidity_metrics(close_series, volume_series):
        """Calculate various liquidity metrics"""
        # Amihud illiquidity ratio
        returns = close_series.pct_change()
        amihud_ratio = abs(returns) / (volume_series * close_series)
        amihud_ratio.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # Roll's measure (bid-ask spread proxy)
        price_changes = close_series.diff()
        roll_measure = 2 * np.sqrt(-price_changes.autocorr(lag=1)) if len(price_changes) > 1 else 0
        
        return {
            'AMIHUD_RATIO': amihud_ratio,
            'ROLL_MEASURE': roll_measure
        }

# ==================== MAIN DOWNLOADER CLASS ====================
class EnhancedCryptoDataDownloader:
    def __init__(self, years_back=6, max_workers=3, request_delay=2.5):
        """
        Enhanced downloader with all yFinance features
        
        Args:
            years_back: Number of years of historical data
            max_workers: Concurrent downloads
            request_delay: Delay between requests
        """
        self.years_back = years_back
        self.max_workers = max_workers
        self.request_delay = request_delay
        
        # Calculate date range
        self.end_date = datetime.now()
        self.start_date = self.end_date - timedelta(days=years_back*365)
        
        # Initialize feature engineer
        self.feature_engineer = CryptoFeatureEngineer()
        
        # Progress tracking
        self.successful_downloads = []
        self.failed_downloads = []
        self.lock = threading.Lock()
        
        # User agents for rotation
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36'
        ]
        
        # Storage paths
        self.data_dir = DATA_DIR
        self.progress_file = os.path.join(DATA_DIR, "enhanced_download_progress.json")
        
        # Load existing progress
        self._load_progress()
        
        logger.info(f"Will download {years_back} years of data with all available features")
    
    def _load_progress(self):
        """Load existing progress"""
        try:
            with open(self.progress_file, 'r') as f:
                progress = json.load(f)
            
            self.successful_downloads = progress.get('successful', [])
            self.failed_downloads = progress.get('failed', [])
            
            logger.info(f"Loaded progress: {len(self.successful_downloads)} successful, {len(self.failed_downloads)} failed")
            
        except FileNotFoundError:
            logger.info("No previous progress found")
    
    def _save_progress(self):
        """Save download progress"""
        progress = {
            'successful': self.successful_downloads,
            'failed': self.failed_downloads,
            'last_updated': datetime.now().isoformat(),
            'total_successful': len(self.successful_downloads),
            'total_failed': len(self.failed_downloads),
            'start_date': self.start_date.strftime('%Y-%m-%d'),
            'end_date': self.end_date.strftime('%Y-%m-%d')
        }
        
        with open(self.progress_file, 'w') as f:
            json.dump(progress, f, indent=2)
    
    def _get_crypto_symbols(self):
        """Load crypto names and convert to symbols"""
        logger.info(f"Loading crypto names from {CRYPTO_NAMES_FILE}")
        
        try:
            df = pd.read_csv(CRYPTO_NAMES_FILE)
            
            # Get crypto names (assuming first column)
            if len(df.columns) > 0:
                crypto_names = df.iloc[:, 0].tolist()
                logger.info(f"Loaded {len(crypto_names)} crypto names")
                
                # Convert to symbols (simplified)
                symbols = []
                for name in crypto_names[:8786]:  # First 100 for testing
                    # Simple conversion logic
                    words = str(name).split()
                    if words and len(words[0]) > 2:
                        symbol_base = words[0].upper()[:4]
                        symbols.append(f"{symbol_base}-USD")
                
                logger.info(f"Converted to {len(symbols)} symbols")
                return symbols
                
        except Exception as e:
            logger.error(f"Error loading crypto names: {e}")
        
        return []
    
    def _download_with_retry(self, symbol, max_retries=3):
        """Download data with retry logic"""
        for attempt in range(max_retries):
            try:
                # Rate limiting
                time.sleep(self.request_delay + random.uniform(0, 0.5))
                
                logger.debug(f"Downloading {symbol} (attempt {attempt+1}/{max_retries})")
                
                # Download data
                ticker = yf.Ticker(symbol)
                
                # Get historical data
                df = ticker.history(
                    start=self.start_date,
                    end=self.end_date,
                    interval='1d'
                )
                
                if df.empty:
                    logger.warning(f"No data for {symbol}")
                    continue
                
                # Get info for additional features
                try:
                    info = ticker.info
                except:
                    info = {}
                
                # Process and enhance data
                enhanced_df = self._enhance_data(df, symbol, info)
                
                # Save data
                self._save_crypto_data(enhanced_df, symbol, info)
                
                # Create summary
                summary = self._create_summary(enhanced_df, symbol, info)
                
                logger.info(f"✓ {symbol}: {len(enhanced_df)} records, {summary['features']} features")
                
                return summary
                
            except Exception as e:
                logger.error(f"Attempt {attempt+1} failed for {symbol}: {e}")
                if attempt < max_retries - 1:
                    wait_time = self.request_delay * (attempt + 2)
                    time.sleep(wait_time)
                else:
                    return None
        
        return None
    
    def _enhance_data(self, df, symbol, info):
        """
        Add all features to the raw data
        """
        df = df.copy()
        
        # ==================== I. MARKET-BASED DATA ====================
        
        # 1. Basic OHLC (already in df)
        
        # 2. Daily Log-Returns
        df['LOG_RETURN'] = self.feature_engineer.calculate_daily_log_returns(df['Close'])
        
        # 3. Market Capitalization (from info, create time series)
        market_cap = info.get('marketCap', np.nan)
        if not np.isnan(market_cap):
            # Create time series by scaling with price changes
            base_mcap = market_cap
            base_price = df['Close'].iloc[-1] if len(df) > 0 else 1
            df['MARKET_CAP'] = base_mcap * (df['Close'] / base_price)
        else:
            df['MARKET_CAP'] = np.nan
        
        # 4. Trading Volume (already in df as 'Volume')
        df['VOLUME'] = df['Volume']
        
        # 5. Dollar Volume
        df['DOLLAR_VOLUME'] = df['Close'] * df['Volume']
        
        # 6. Illiquidity Index
        df['ILLIQUIDITY_INDEX'] = self.feature_engineer.calculate_illiquidity_index(df['Volume'])
        
        # 7. Return Volatility (4-week = 20 trading days)
        df['RETVOL_20D'] = df['LOG_RETURN'].rolling(window=20).std() * np.sqrt(252)
        
        # 8. Momentum Measures
        momentum_windows = [5, 10, 20, 40, 60, 120, 250]  # Days
        momentum_features = self.feature_engineer.calculate_momentum_measures(
            df['Close'], 
            windows=momentum_windows
        )
        for name, series in momentum_features.items():
            df[name] = series
        
        # 9. Higher Moments
        higher_moments = self.feature_engineer.calculate_higher_moments(
            df['LOG_RETURN'], 
            window=20
        )
        df['RETSKEW'] = higher_moments['RETSKEW']
        df['RETKURT'] = higher_moments['RETKURT']
        
        # 10. NVT Ratio
        df['NVT_RATIO'] = self.feature_engineer.calculate_nvt_ratio(
            df['MARKET_CAP'],
            df['Volume']
        )
        
        # 11. Circulating Supply (from info)
        circ_supply = info.get('circulatingSupply', np.nan)
        if not np.isnan(circ_supply):
            df['CIRCULATING_SUPPLY'] = circ_supply
        else:
            df['CIRCULATING_SUPPLY'] = np.nan
        
        # ==================== II. PROTOCOL CHARACTERISTICS ====================
        
        # 12. Age in weeks
        df['DATE'] = df.index
        df['AGE_WEEKS'] = self.feature_engineer.calculate_asset_age(df['DATE'])
        
        # 13. Industry Classification
        sector = info.get('sector', 'Unknown')
        industry = info.get('industry', 'Unknown')
        df['SECTOR'] = sector
        df['INDUSTRY'] = industry
        
        # ==================== ADDITIONAL CALCULATED FEATURES ====================
        
        # Liquidity metrics
        liquidity_metrics = self.feature_engineer.calculate_liquidity_metrics(
            df['Close'], 
            df['Volume']
        )
        df['AMIHUD_RATIO'] = liquidity_metrics['AMIHUD_RATIO']
        
        # Additional volatility windows
        volatility_features = self.feature_engineer.calculate_volatility_measures(
            df['LOG_RETURN'],
            windows=[5, 10, 60]
        )
        for name, series in volatility_features.items():
            df[name] = series
        
        # Price-based features
        df['HIGH_LOW_RATIO'] = df['High'] / df['Low']
        df['CLOSE_OPEN_RATIO'] = df['Close'] / df['Open']
        
        # Volume-based features
        df['VOLUME_SMA_10'] = df['Volume'].rolling(window=10).mean()
        df['VOLUME_SMA_30'] = df['Volume'].rolling(window=30).mean()
        df['VOLUME_RATIO'] = df['Volume'] / df['VOLUME_SMA_30']
        
        # Market cap features
        df['MCAP_LOG'] = np.log(df['MARKET_CAP'].replace(0, np.nan))
        
        # Fill NaN values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
        
        # Add symbol identifier
        df['SYMBOL'] = symbol
        
        # Reset index
        df = df.reset_index(drop=True)
        
        return df
    
    def _save_crypto_data(self, df, symbol, info):
        """Save enhanced data to disk"""
        safe_symbol = symbol.replace('-', '_')
        
        # Save enhanced data as Parquet
        data_file = os.path.join(self.data_dir, "enhanced_data", f"{safe_symbol}.parquet")
        os.makedirs(os.path.dirname(data_file), exist_ok=True)
        df.to_parquet(data_file, index=False)
        
        # Save info separately
        info_file = os.path.join(self.data_dir, "crypto_info", f"{safe_symbol}_info.json")
        os.makedirs(os.path.dirname(info_file), exist_ok=True)
        with open(info_file, 'w') as f:
            json.dump(info, f, indent=2, default=str)
        
        # Also save as CSV for quick inspection
        csv_file = os.path.join(self.data_dir, "enhanced_csv", f"{safe_symbol}.csv")
        os.makedirs(os.path.dirname(csv_file), exist_ok=True)
        df.to_csv(csv_file, index=False)
    
    def _create_summary(self, df, symbol, info):
        """Create summary of downloaded data"""
        summary = {
            'symbol': symbol,
            'records': len(df),
            'start_date': df['DATE'].min() if 'DATE' in df.columns else None,
            'end_date': df['DATE'].max() if 'DATE' in df.columns else None,
            'features': len(df.columns),
            'avg_price': df['Close'].mean() if 'Close' in df.columns else None,
            'avg_volume': df['Volume'].mean() if 'Volume' in df.columns else None,
            'avg_market_cap': df['MARKET_CAP'].mean() if 'MARKET_CAP' in df.columns else None,
            'sector': info.get('sector', 'Unknown'),
            'industry': info.get('industry', 'Unknown'),
            'market_cap': info.get('marketCap', None),
            'circulating_supply': info.get('circulatingSupply', None),
            'download_time': datetime.now().isoformat()
        }
        
        # Calculate additional statistics
        if 'LOG_RETURN' in df.columns:
            returns = df['LOG_RETURN'].dropna()
            if len(returns) > 0:
                summary['return_mean'] = returns.mean()
                summary['return_std'] = returns.std()
                summary['return_skew'] = returns.skew()
                summary['return_kurtosis'] = returns.kurtosis()
        
        return summary
    
    def download_all_cryptos(self, limit=None):
        """Download enhanced data for all cryptocurrencies"""
        # Get all symbols
        symbols = self._get_crypto_symbols()
        
        if limit:
            symbols = symbols[:limit]
        
        if not symbols:
            logger.error("No symbols to download")
            return
        
        # Remove already downloaded
        remaining_symbols = [s for s in symbols if s not in self.successful_downloads]
        
        logger.info(f"Total symbols: {len(symbols)}")
        logger.info(f"Already downloaded: {len(self.successful_downloads)}")
        logger.info(f"Remaining to download: {len(remaining_symbols)}")
        
        if not remaining_symbols:
            logger.info("All cryptocurrencies already downloaded!")
            return
        
        # Process with progress bar
        with tqdm(total=len(remaining_symbols), desc="Downloading cryptos") as pbar:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Submit all tasks
                future_to_symbol = {
                    executor.submit(self._download_with_retry, symbol): symbol 
                    for symbol in remaining_symbols
                }
                
                # Process results
                for future in as_completed(future_to_symbol):
                    symbol = future_to_symbol[future]
                    try:
                        result = future.result(timeout=300)
                        
                        with self.lock:
                            if result:
                                self.successful_downloads.append(symbol)
                                
                                # Save individual summary
                                summary_file = os.path.join(
                                    self.data_dir, 
                                    "summaries", 
                                    f"{symbol.replace('-', '_')}_summary.json"
                                )
                                os.makedirs(os.path.dirname(summary_file), exist_ok=True)
                                with open(summary_file, 'w') as f:
                                    json.dump(result, f, indent=2)
                            else:
                                self.failed_downloads.append(symbol)
                        
                    except Exception as e:
                        logger.error(f"Error processing {symbol}: {e}")
                        with self.lock:
                            self.failed_downloads.append(symbol)
                    
                    pbar.update(1)
                    
                    # Save progress periodically
                    if pbar.n % 10 == 0:
                        self._save_progress()
        
        # Final progress save
        self._save_progress()
        
        logger.info(f"Download complete: {len(self.successful_downloads)} successful, {len(self.failed_downloads)} failed")
    
    def create_feature_summary(self):
        """Create comprehensive summary of all features"""
        logger.info("Creating feature summary...")
        
        # Directory containing enhanced data
        data_dir = os.path.join(self.data_dir, "enhanced_data")
        
        if not os.path.exists(data_dir):
            logger.error("No enhanced data found")
            return
        
        # Get all files
        files = [f for f in os.listdir(data_dir) if f.endswith('.parquet')]
        
        if not files:
            logger.error("No data files found")
            return
        
        # Sample first file to get features
        sample_file = os.path.join(data_dir, files[0])
        sample_df = pd.read_parquet(sample_file)
        
        # Create feature documentation
        features = {}
        
        for col in sample_df.columns:
            features[col] = {
                'dtype': str(sample_df[col].dtype),
                'non_null_count': sample_df[col].notna().sum(),
                'description': self._get_feature_description(col)
            }
        
        # Save feature documentation
        features_file = os.path.join(self.data_dir, "feature_documentation.json")
        with open(features_file, 'w') as f:
            json.dump(features, f, indent=2)
        
        logger.info(f"Feature documentation saved to {features_file}")
        
        # Print feature categories
        print("\n" + "="*60)
        print("FEATURE CATEGORIES EXTRACTED:")
        print("="*60)
        
        categories = {
            "I. MARKET-BASED DATA": [
                'Open', 'High', 'Low', 'Close', 'Volume',
                'LOG_RETURN', 'MARKET_CAP', 'DOLLAR_VOLUME',
                'ILLIQUIDITY_INDEX', 'RETVOL_*', 'MOMENTUM_*',
                'RETSKEW', 'RETKURT', 'NVT_RATIO', 'CIRCULATING_SUPPLY',
                'AMIHUD_RATIO', 'VOLUME_SMA_*', 'VOLUME_RATIO'
            ],
            "II. PROTOCOL CHARACTERISTICS": [
                'AGE_WEEKS', 'SECTOR', 'INDUSTRY', 'SYMBOL'
            ],
            "III. DERIVED METRICS": [
                'HIGH_LOW_RATIO', 'CLOSE_OPEN_RATIO',
                'MCAP_LOG', 'DATE'
            ]
        }
        
        for category, feature_list in categories.items():
            print(f"\n{category}:")
            actual_features = []
            for pattern in feature_list:
                if '*' in pattern:
                    # Pattern match
                    pattern_base = pattern.replace('*', '')
                    matched = [f for f in sample_df.columns if pattern_base in f]
                    actual_features.extend(matched)
                elif pattern in sample_df.columns:
                    actual_features.append(pattern)
            
            for feat in sorted(actual_features):
                print(f"  • {feat}")
        
        print("\n" + "="*60)
        print(f"Total features extracted: {len(sample_df.columns)}")
        print("="*60)
        
        return features
    
    def _get_feature_description(self, feature_name):
        """Get description for a feature"""
        descriptions = {
            # Market-based data
            'Open': 'Opening price for the day',
            'High': 'Highest price during the day',
            'Low': 'Lowest price during the day',
            'Close': 'Closing price for the day',
            'Volume': 'Trading volume for the day',
            'LOG_RETURN': 'Daily log return: log(P_t / P_{t-1})',
            'MARKET_CAP': 'Market capitalization (estimated)',
            'DOLLAR_VOLUME': 'Dollar trading volume (Close * Volume)',
            'ILLIQUIDITY_INDEX': 'Percentage of zero-volume days in rolling window',
            'RETSKEW': 'Skewness of daily log returns (20-day rolling)',
            'RETKURT': 'Kurtosis of daily log returns (20-day rolling)',
            'NVT_RATIO': 'Network Value to Transaction ratio',
            'CIRCULATING_SUPPLY': 'Number of coins in circulation',
            'AMIHUD_RATIO': 'Amihud illiquidity ratio',
            'AGE_WEEKS': 'Age of cryptocurrency in weeks',
            'SECTOR': 'Industry sector classification',
            'INDUSTRY': 'Industry classification',
            'SYMBOL': 'Cryptocurrency symbol',
            'DATE': 'Date of observation',
            'MCAP_LOG': 'Logarithm of market capitalization'
        }
        
        # Check for pattern matches
        if 'RETVOL_' in feature_name:
            days = feature_name.split('_')[-1].replace('D', '')
            return f'{days}-day rolling return volatility (annualized)'
        elif 'MOMENTUM_' in feature_name:
            days = feature_name.split('_')[-1].replace('D', '')
            return f'{days}-day momentum (cumulative return)'
        elif 'VOLUME_SMA_' in feature_name:
            days = feature_name.split('_')[-1]
            return f'{days}-day simple moving average of volume'
        
        return descriptions.get(feature_name, 'Derived feature')

# ==================== MAIN EXECUTION ====================
def main():
    """Main execution function"""
    
    print("\n" + "="*70)
    print("ENHANCED CRYPTOCURRENCY DATA DOWNLOADER")
    print("="*70)
    print("Features included:")
    print("✓ Daily log returns (stationary)")
    print("✓ Market capitalization")
    print("✓ Volume & dollar volume")
    print("✓ Illiquidity index")
    print("✓ Return volatility (multiple windows)")
    print("✓ Momentum measures (5D to 250D)")
    print("✓ Skewness & kurtosis of returns")
    print("✓ NVT ratio")
    print("✓ Circulating supply")
    print("✓ Age in weeks")
    print("✓ Industry classification")
    print("✓ Additional liquidity metrics")
    print("="*70)
    
    # Initialize downloader
    downloader = EnhancedCryptoDataDownloader(
        years_back=6,
        max_workers=2,      # Conservative
        request_delay=2.5   # Safe delay
    )
    
    print("\nOptions:")
    print("1. Download all data (full enhanced features)")
    print("2. Download test batch (first 50 cryptos)")
    print("3. Create feature summary")
    print("4. All of the above")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == '1':
        print("\nDownloading ALL cryptocurrencies with enhanced features...")
        print("This will take several hours. Consider running overnight.")
        confirm = input("Proceed? (y/n): ").lower()
        if confirm == 'y':
            downloader.download_all_cryptos()
        else:
            print("Download cancelled.")
    
    elif choice == '2':
        print("\nDownloading test batch (first 50 cryptos)...")
        downloader.download_all_cryptos(limit=50)
    
    elif choice == '3':
        print("\nCreating feature summary...")
        downloader.create_feature_summary()
    
    elif choice == '4':
        print("\nRunning complete pipeline...")
        print("1. Downloading test batch...")
        downloader.download_all_cryptos(limit=50)
        
        print("\n2. Creating feature summary...")
        downloader.create_feature_summary()
        
        print("\nPipeline complete!")
    
    else:
        print("Invalid choice. Exiting...")

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    main()