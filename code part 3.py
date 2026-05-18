import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats, optimize, sparse
from scipy.special import expit
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime, timedelta
import json
import os

# ==================== PHASE 1: DYNAMIC LOGIT MODEL ====================
class DynamicLogitFailureModel:
    """
    Phase 1: Dynamic Logit Model for Individual Failure Probability (FP)
    P(Failure_i | X) = 1 / (1 + exp(-(β₀ + Σ β_j X_{j,i,t})))
    """
    
    def __init__(self):
        self.coefficients = {}
        self.feature_names = []
        self.scaler = StandardScaler()
        
    def prepare_features(self, df):
        """
        Prepare features for dynamic logit model with robust handling for NaN/Inf values.
        """
        features = pd.DataFrame()
        
        # Helper for safe log
        def safe_log(series):
            # Replace 0 or negative with a small epsilon before log
            return np.log(series.replace(0, np.nan).fillna(1e-9).abs())

        # Market-based features with robust handling of extreme values
        if 'MARKET_CAP' in df.columns:
            features['LOG_MCAP'] = safe_log(df['MARKET_CAP'])
            
        if 'Close' in df.columns:
            features['LOG_PRICE'] = safe_log(df['Close'])
            
        if 'AGE_WEEKS' in df.columns:
            features['AGE'] = df['AGE_WEEKS'].clip(lower=0, upper=1000).fillna(0)
        
        # Risk/Liquidity features
        if 'RETVOL_20D' in df.columns:
            features['RETURN_VOLATILITY'] = df['RETVOL_20D'].clip(lower=0, upper=50).fillna(0)
        
        # Illiquidity index (ZERO%)
        if 'ILLIQUIDITY_INDEX' in df.columns:
            features['ILLIQUIDITY'] = (df['ILLIQUIDITY_INDEX'] / 100).clip(lower=0, upper=1).fillna(0)
        
        # Maximum weekly price
        if 'High' in df.columns and 'Close' in df.columns:
            close_clean = df['Close'].replace(0, np.nan).fillna(method='ffill').fillna(1e-9)
            high_ratio = df['High'].rolling(7, min_periods=1).max() / close_clean
            features['MAX_WEEKLY_PRICE'] = high_ratio.fillna(1).clip(lower=0.1, upper=100)
        
        # Fill missing values
        features = features.ffill().bfill().fillna(0)
        
        # Final safety check: replace any remaining inf/nan
        features = features.replace([np.inf, -np.inf], 0)
        
        # Additional safety: clip all features to reasonable ranges (winsorization)
        for col in features.columns:
            mean_val = features[col].mean()
            std_val = features[col].std()
            if std_val > 0:
                lower_bound = mean_val - 5 * std_val
                upper_bound = mean_val + 5 * std_val
                features[col] = features[col].clip(lower=lower_bound, upper=upper_bound)
        
        return features
    
    def define_failure_event(self, df, window=26*7):
        """
        Define failure: zero trading activity for 26 weeks OR massive price crash (>99%)
        """
        if 'Close' not in df.columns or 'Volume' not in df.columns:
            return np.zeros(len(df))
        
        # 1. Price Crash Condition (Price < 1% of All Time High)
        max_price = df['Close'].expanding().max().replace(0, 1)
        price_collapse = (df['Close'] / max_price) < 0.01

        # 2. Volume Dead Condition (Volume < 1% of Mean Volume)
        mean_volume = df['Volume'].expanding().mean().replace(0, 1)
        volume_dead = df['Volume'].rolling(window=30, min_periods=1).mean() < (mean_volume * 0.01)
        
        failure = price_collapse & volume_dead
        return failure.astype(int)
    
    def fit_dynamic_logit(self, X, y, method='sklearn'):
        """
        Fit dynamic logit model. 
        Changed default to 'sklearn' for robustness on large datasets, 
        but kept structure for statsmodels if needed.
        """
        print("Fitting Dynamic Logit Model...")
        print(f"  Features shape: {X.shape}")
        print(f"  Target shape: {y.shape}")
        
        # Remove any lingering NaNs
        valid_mask = ~X.isna().any(axis=1) & ~np.isnan(y)
        X = X[valid_mask]
        y = y[valid_mask]
        
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"  Scaled features - Min: {X_scaled.min():.4f}, Max: {X_scaled.max():.4f}")
        
        if method == 'statsmodels':
            try:
                X_with_const = sm.add_constant(X_scaled)
                model = sm.Logit(y, X_with_const)
                print("  Running logistic regression (statsmodels)...")
                result = model.fit(disp=0, maxiter=1000)
                
                self.coefficients = {
                    'intercept': result.params[0],
                    'features': result.params[1:].tolist()
                }
                print(f"Log-Likelihood: {result.llf:.2f}")
            except Exception as e:
                print(f"Statsmodels failed ({e}), falling back to sklearn...")
                method = 'sklearn'

        if method == 'sklearn':
            model = LogisticRegression(fit_intercept=True, penalty=None, 
                                     max_iter=1000, solver='lbfgs')
            print("  Running logistic regression (sklearn)...")
            model.fit(X_scaled, y)
            
            self.coefficients = {
                'intercept': model.intercept_[0],
                'features': model.coef_[0].tolist()
            }
        
        self.feature_names = X.columns.tolist()
        return self.coefficients
    
    def predict_failure_probability(self, X):
        """Predict failure probability using fitted model"""
        if not self.coefficients:
            return np.zeros(len(X))
            
        X_clean = X.fillna(0).replace([np.inf, -np.inf], 0)
        X_scaled = self.scaler.transform(X_clean)
        
        # Calculate manually to match coefficients structure
        z = self.coefficients['intercept']
        for i, coef in enumerate(self.coefficients['features']):
            if i < X_scaled.shape[1]:
                z += coef * X_scaled[:, i]
                
        probabilities = expit(z)
        return probabilities

# ==================== PHASE 2: DISCRETE-TIME DYNAMICAL SYSTEM ====================
class EisenbergNoeDynamicalSystem:
    """
    Phase 2: Discrete-time dynamical system for direct contagion
    V_i(t+1) = Σ_j C_ij V_j(t) + Σ_k D_ik p_k(t) - β_i φ(V_i(t) - V̄_i)
    """
    
    def __init__(self):
        self.C = None
        self.D = None
        self.beta = None
        self.V_bar = None
        self.valid_symbols = []
        
    def build_cross_holding_matrix(self, df, correlation_threshold=0.7):
        """
        Build cross-holding/composability matrix C_ij
        """
        print("Building cross-holding matrix...")
        
        if 'LOG_RETURN' not in df.columns:
            return None
            
        returns_pivot = df.pivot_table(
            index='DATE',
            columns='SYMBOL',
            values='LOG_RETURN'
        ).dropna()
        
        # Store the actual symbols that have data
        self.valid_symbols = returns_pivot.columns.tolist()
        
        corr_matrix = returns_pivot.corr().values
        n = corr_matrix.shape[0]
        C = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j and corr_matrix[i, j] > correlation_threshold:
                    # Normalize row sum impact
                    denom = np.sum(corr_matrix[:, j]) + 1
                    C[i, j] = corr_matrix[i, j] / denom if denom != 0 else 0
        
        # Stability check
        eigvals = np.linalg.eigvals(C)
        max_eig = np.max(np.abs(eigvals))
        if max_eig >= 1:
            print(f"Warning: C matrix unstable (Eigenvalue={max_eig:.2f}). Scaling...")
            C = C * (0.9 / max_eig)
        
        self.C = C
        print(f"Built C matrix for {n} symbols with complete data")
        return C
    
    def build_asset_holding_matrix(self, symbols, primitive_assets=['BTC', 'ETH', 'USDT', 'USDC']):
        """
        Build asset-holding matrix D_ik
        """
        n = len(symbols)
        m = len(primitive_assets)
        D = np.zeros((n, m))
        
        # Mocking asset holdings using Dirichlet distribution (sums to 1)
        for i in range(n):
            D[i] = np.random.dirichlet(np.ones(m))
        
        self.D = D
        return D
    
    def simulate_dynamical_system(self, V0, p_t, T=50, beta=0.217, V_bar_ratio=0.8):
        """
        Simulate dynamical system
        """
        n = len(V0)
        T_sim = min(T, len(p_t))
        
        V = np.zeros((T_sim, n))
        V[0] = V0.copy()
        failures = np.zeros((T_sim, n), dtype=bool)
        
        V_bar = V0 * V_bar_ratio
        
        def phi(x):
            return (x < 0).astype(float)
        
        for t in range(T_sim - 1):
            for i in range(n):
                cross_holding = np.dot(self.C[i], V[t])
                asset_holding = np.dot(self.D[i], p_t[t])
                
                # Default cost if below threshold
                failure_cost = beta * phi(V[t, i] - V_bar[i])
                
                V[t + 1, i] = (0.8 * V[t, i]) + (0.2 * (cross_holding + asset_holding)) - failure_cost
                
                if V[t + 1, i] < V_bar[i]:
                    failures[t + 1, i] = True
        
        cascade_size = np.sum(failures, axis=1) / n
        
        return V, failures, cascade_size

# ==================== PHASE 3: FIRE SALE SPIRAL ====================
class FireSaleSpiralModel:
    """
    Phase 3: Bi-partite graph simulation for fire sale spiral
    """
    
    def __init__(self):
        self.a = None
        self.g = None
        self.initial_shock = None
        
    def estimate_price_impact_coefficient(self, df, illiquidity_window=20):
        """
        Estimate price impact coefficient a from Amihud illiquidity ratio
        """
        print("Estimating price impact coefficients...")
        
        if all(col in df.columns for col in ['LOG_RETURN', 'Close', 'Volume']):
            returns = df['LOG_RETURN'].abs()
            dollar_volume = df['Close'] * df['Volume']
            
            amihud = returns / dollar_volume.replace(0, 1)
            amihud = amihud.replace([np.inf, -np.inf], np.nan).fillna(0)
            
            a = amihud.rolling(illiquidity_window).mean().ffill().fillna(0)
            
            # Normalize to avoid explosions
            a_normalized = 0.001 + 0.009 * (a - a.min()) / (a.max() - a.min() + 1e-10)
            
            self.a = a_normalized.values
            return a_normalized
        
        return None
    
    def calculate_collateral_metrics(self, df):
        """
        Calculate collateral ratios R_C = c/d and utilization rates R_U = l/c
        """
        metrics = pd.DataFrame()
        
        if 'MARKET_CAP' in df.columns:
            debt_ratio = 0.3
            metrics['DEBT'] = df['MARKET_CAP'] * debt_ratio
            metrics['COLLATERAL'] = df['MARKET_CAP']
            metrics['LOANS'] = df['MARKET_CAP'] * 0.2
            
            metrics['R_C'] = metrics['COLLATERAL'] / metrics['DEBT'].replace(0, 1)
            metrics['R_U'] = metrics['LOANS'] / metrics['COLLATERAL'].replace(0, 1)
        
        return metrics
    
    def simulate_fire_sale_spiral(self, B, p0, shocks, g=0.2, lambda_val=0.5, w=1e9):
        """
        Simulate fire sale spiral.
        FIXED: Now properly uses 'shocks' to trigger the initial failure state.
        """
        n, m = B.shape
        T = 20
        
        p = np.zeros((T, m))
        p[0] = p0.copy()
        
        # Track failures (cumulative)
        failed = np.zeros(n, dtype=bool)
        failed = failed | (shocks > 0) # Trigger initial shocks
        
        failed_history = np.zeros((T, n), dtype=int)
        failed_history[0] = failed.astype(int)
        
        l = np.ones(m) * 0.01
        
        # Use mean of self.a if available, else default
        a_mean = np.mean(self.a) if hasattr(self, 'a') and self.a is not None and len(self.a) > 0 else 0.001
        
        for t in range(T - 1):
            # 1. Calculate Asset Values
            asset_value = np.dot(B, p[t])
            
            # 2. Define Liabilities (constant based on t=0)
            if t == 0:
                liabilities = asset_value * (1 - g) # Equity buffer g
            
            # 3. Check Solvency
            # Distress if Assets < Liabilities
            distress = (asset_value < liabilities)
            
            new_failures = distress & (~failed)
            failed = failed | new_failures
            failed_history[t+1] = failed.astype(int)
            
            # 4. Calculate Forced Sales from FAILED nodes only
            forced_sales = np.zeros(m)
            if np.sum(failed) > 0:
                # Sum asset holdings of all failed nodes scaled by liquidation factor
                # B[failed] selects rows of failed institutions
                forced_sales = np.sum(B[failed], axis=0) * lambda_val
            
            # 5. Price Impact
            price_impact = (l / w) * forced_sales * a_mean * 1000 # Scaling factor for visibility
            
            # Cap impact to prevent prices going negative or NaN
            price_impact = np.clip(price_impact, 0, 0.2)
            
            p[t + 1] = p[t] * (1 - price_impact)
            
            # Convergence check
            if np.all(price_impact < 1e-5) and not np.any(new_failures):
                # Fill remaining steps
                p[t+1:] = p[t+1]
                failed_history[t+1:] = failed_history[t+1]
                break
        
        cascade_size = np.sum(failed_history, axis=1) / n
        price_decline = 1 - p[-1] / p0
        
        return p, failed_history, cascade_size, price_decline

# ==================== PHASE 4: STATISTICAL VALIDATION ====================
class SimplifiedGARCH:
    """
    Simplified GARCH(1,1) implementation
    σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}
    RESTORED: Missing class added back.
    """
    
    def __init__(self):
        self.params = None
        
    def fit(self, returns, max_iter=100):
        """
        Fit GARCH(1,1) using maximum likelihood
        """
        returns = np.array(returns)
        # Remove NaNs
        returns = returns[~np.isnan(returns)]
        if len(returns) == 0: return None

        T = len(returns)
        var_init = np.var(returns)
        
        def negative_log_likelihood(params):
            omega, alpha, beta = params
            if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
                return 1e10
            
            sigma2 = np.zeros(T)
            sigma2[0] = var_init
            
            for t in range(1, T):
                sigma2[t] = omega + alpha * returns[t-1]**2 + beta * sigma2[t-1]
                
            # Log-likelihood
            sigma2 = np.maximum(sigma2, 1e-9) # Safety
            ll = -0.5 * np.sum(np.log(2 * np.pi * sigma2) + returns**2 / sigma2)
            return -ll
        
        # Optimize
        x0 = [var_init * 0.01, 0.1, 0.85]
        bounds = [(1e-6, None), (0, 1), (0, 1)]
        
        try:
            result = optimize.minimize(negative_log_likelihood, x0, method='L-BFGS-B', bounds=bounds)
            self.params = {'omega': result.x[0], 'alpha': result.x[1], 'beta': result.x[2]}
            return self.params
        except:
            return None

class StatisticalValidation:
    """
    Phase 4: Statistical validation using CoVaR and simplified GARCH
    """
    
    def __init__(self):
        self.covar_results = {}
        self.garch_results = {}
        
    def calculate_covar(self, X_returns, Y_returns, alpha=0.05, q=0.05):
        """
        Calculate Conditional Value-at-Risk (CoVaR)
        """
        print("Calculating CoVaR...")
        
        # Align data
        valid_mask = ~np.isnan(X_returns) & ~np.isnan(Y_returns)
        X = X_returns[valid_mask]
        Y = Y_returns[valid_mask]
        
        if len(X) < 10: return None
        
        var_X = np.percentile(X, alpha * 100)
        
        mask = X <= var_X
        Y_conditional = Y[mask]
        
        if len(Y_conditional) > 0:
            covar = np.percentile(Y_conditional, q * 100)
            var_Y = np.percentile(Y, q * 100)
            delta_covar = covar - var_Y
            
            self.covar_results = {
                'VaR_X': var_X,
                'CoVaR': covar,
                'ΔCoVaR': delta_covar,
                'condition_samples': len(Y_conditional)
            }
            
            print(f"VaR_X (α={alpha}): {var_X:.4f}")
            print(f"CoVaR (q={q}): {covar:.4f}")
            print(f"ΔCoVaR: {delta_covar:.4f}")
            
            return self.covar_results
        
        return None
    
    def estimate_multivariate_garch(self, returns_df, p=1, q=1):
        """
        Estimate simplified multivariate GARCH
        """
        print("Estimating Multivariate GARCH model...")
        
        n_assets = min(5, returns_df.shape[1])
        returns_subset = returns_df.iloc[:, :n_assets].dropna()
        
        if len(returns_subset) > 100:
            try:
                garch_params = {}
                
                for asset in returns_subset.columns[:3]:
                    print(f"  Fitting GARCH for {asset}...")
                    model = SimplifiedGARCH()
                    params = model.fit(returns_subset[asset].values)
                    garch_params[asset] = params
                
                # Simplified multivariate structure
                cov_matrix = returns_subset.cov().values
                n = cov_matrix.shape[0]
                
                C = np.linalg.cholesky(cov_matrix * 0.01 + np.eye(n)*1e-9)
                A = np.eye(n) * 0.1
                B = np.eye(n) * 0.85
                
                self.garch_results = {
                    'C_matrix': C.tolist(),
                    'A_matrix': A.tolist(),
                    'B_matrix': B.tolist(),
                    'univariate_params': garch_params
                }
                
                print("Multivariate GARCH parameters estimated")
                return self.garch_results
                
            except Exception as e:
                print(f"GARCH estimation failed: {e}")
                return None
        
        return None
    
    def calculate_tail_dependence(self, returns_df, quantile=0.05):
        """
        Calculate tail dependence coefficients
        """
        print("Calculating tail dependence...")
        
        n = min(10, returns_df.shape[1])
        tail_dep_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    X = returns_df.iloc[:, i]
                    Y = returns_df.iloc[:, j]
                    
                    mask = ~np.isnan(X) & ~np.isnan(Y)
                    X = X[mask]
                    Y = Y[mask]
                    
                    if len(X) > 100:
                        q_X = np.percentile(X, quantile * 100)
                        q_Y = np.percentile(Y, quantile * 100)
                        
                        # Pr(Y <= q_Y | X <= q_X)
                        mask_cond = X <= q_X
                        if np.sum(mask_cond) > 0:
                            tail_dep = np.mean(Y[mask_cond] <= q_Y)
                            tail_dep_matrix[i, j] = tail_dep
        
        return tail_dep_matrix

# ==================== PHASE 5: NETWORK PHYSICS ====================
class NetworkPhysicsResilience:
    """
    Phase 5: Advanced network physics for resilience optimization
    """
    
    def __init__(self):
        self.centrality_measures = {}
        self.resilience_metrics = {}
        
    def calculate_load_capacity_metrics(self, adjacency_matrix, alpha=0.25):
        """
        Load-Capacity Framework: C_i = (1 + α)L_i(0)
        """
        print("Calculating load-capacity metrics...")
        
        G = nx.from_numpy_array(adjacency_matrix)
        n = len(G.nodes())
        
        betweenness = nx.betweenness_centrality(G)
        L0 = np.array([betweenness[i] for i in range(n)])
        
        C = (1 + alpha) * L0
        
        # Handle divide by zero
        load_ratio = np.divide(L0, C, out=np.zeros_like(L0), where=C!=0)
        critical_nodes = np.where(load_ratio > 0.9)[0]
        
        self.resilience_metrics['betweenness'] = L0
        self.resilience_metrics['capacity'] = C
        self.resilience_metrics['load_ratio'] = load_ratio
        self.resilience_metrics['critical_nodes'] = critical_nodes
        
        print(f"Critical nodes (load > 90% capacity): {len(critical_nodes)}")
        print(f"Max load ratio: {np.max(load_ratio) if len(load_ratio) > 0 else 0:.3f}")
        
        return self.resilience_metrics
    
    def calculate_eigenvector_centrality(self, adjacency_matrix):
        """
        Calculate Eigenvector Centrality
        """
        print("Calculating eigenvector centrality...")
        
        try:
            eigenvalues, eigenvectors = np.linalg.eig(adjacency_matrix)
            max_idx = np.argmax(eigenvalues)
            eig_cent = np.abs(eigenvectors[:, max_idx])
            if np.sum(eig_cent) > 0:
                eig_cent = eig_cent / np.sum(eig_cent)
            
            super_spreader_threshold = np.percentile(eig_cent, 90)
            super_spreaders = np.where(eig_cent >= super_spreader_threshold)[0]
            
            self.centrality_measures['eigenvector'] = eig_cent
            self.centrality_measures['super_spreaders'] = super_spreaders
            
            print(f"Super-spreaders (top 10% EVC): {len(super_spreaders)} nodes")
            
            return eig_cent, super_spreaders
        except:
            return np.zeros(adjacency_matrix.shape[0]), []
    
    def calculate_network_efficiency(self, adjacency_matrix):
        """
        Calculate network efficiency E(G) = 1/(n(n-1)) Σ_i≠j 1/d_ij
        """
        print("Calculating network efficiency...")
        
        G = nx.from_numpy_array(adjacency_matrix)
        n = len(G.nodes())
        
        if n < 2: return 0
        
        try:
            E = nx.global_efficiency(G)
        except:
            E = 0
        
        self.resilience_metrics['network_efficiency'] = E
        print(f"Network Efficiency E(G): {E:.4f}")
        return E
    
    def optimize_interventions(self, adjacency_matrix, initial_shocks, budget=0.1):
        """
        Optimization using greedy approach
        """
        print("Running optimization for interventions...")
        
        n = adjacency_matrix.shape[0]
        max_interventions = int(budget * n)
        
        # Use greedy approach: intervene on highest cascade nodes
        cascade_scores = adjacency_matrix @ initial_shocks
        top_nodes = np.argsort(cascade_scores)[-max_interventions:]
        
        optimal_interventions = np.zeros(n)
        optimal_interventions[top_nodes] = 1
        
        # Calculate resulting cascade
        cascade = initial_shocks.copy()
        for _ in range(5):
            new_cascade = adjacency_matrix @ cascade
            cascade = np.maximum(cascade, new_cascade * (1 - optimal_interventions))
        
        self.resilience_metrics['optimal_interventions'] = optimal_interventions
        self.resilience_metrics['optimal_cascade'] = cascade
        
        print(f"Optimal interventions: {int(np.sum(optimal_interventions))} nodes")
        
        return optimal_interventions, cascade

# ==================== COMPLETE FRAMEWORK INTEGRATION ====================
class CompleteCascadeFramework:
    """
    Complete integration of all 5 phases
    """
    
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.phase1 = DynamicLogitFailureModel()
        self.phase2 = EisenbergNoeDynamicalSystem()
        self.phase3 = FireSaleSpiralModel()
        self.phase4 = StatisticalValidation()
        self.phase5 = NetworkPhysicsResilience()
        self.results = {}
        
    def load_and_prepare_data(self, n_cryptos=50):
        """Load data for all phases"""
        print("="*70)
        print("LOADING DATA FOR COMPLETE CASCADE FRAMEWORK")
        print("="*70)
        
        csv_dir = os.path.join(self.data_dir, "enhanced_csv")
        
        if not os.path.exists(csv_dir):
            raise ValueError(f"Directory not found: {csv_dir}")
        
        files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
        symbols = [f.replace('.csv', '').replace('_', '-') for f in files[:n_cryptos]]
        
        all_data = []
        for symbol in tqdm(symbols, desc="Loading crypto data"):
            try:
                # Use robust reading
                path = os.path.join(csv_dir, f"{symbol.replace('-', '_')}.csv")
                if not os.path.exists(path):
                     path = os.path.join(csv_dir, f"{symbol}.csv")
                
                df = pd.read_csv(path)
                df['SYMBOL'] = symbol
                all_data.append(df)
            except:
                continue
        
        if not all_data:
            raise ValueError("No data loaded!")
        
        self.df = pd.concat(all_data, ignore_index=True)
        
        if 'DATE' in self.df.columns:
            self.df['DATE'] = pd.to_datetime(self.df['DATE'])
        
        # Create LOG_RETURN if not present
        if 'LOG_RETURN' not in self.df.columns and 'Close' in self.df.columns:
            print("Creating LOG_RETURN column from Close prices...")
            self.df = self.df.sort_values(['SYMBOL', 'DATE'])
            self.df['LOG_RETURN'] = self.df.groupby('SYMBOL')['Close'].transform(
                lambda x: np.log(x / x.shift(1))
            )
            self.df['LOG_RETURN'] = self.df['LOG_RETURN'].fillna(0)
        
        print(f"Loaded {len(self.df):,} records for {self.df['SYMBOL'].nunique():,} cryptos")
        print(f"Date range: {self.df['DATE'].min()} to {self.df['DATE'].max()}")
        print(f"Columns available: {', '.join(self.df.columns.tolist())}")
        
        return self.df
    
    def execute_phase1(self):
        """Execute Phase 1: Dynamic Logit Model"""
        print("\n" + "="*70)
        print("PHASE 1: DYNAMIC LOGIT MODEL (Individual Failure Probability)")
        print("="*70)
        
        X = self.phase1.prepare_features(self.df)
        y = self.phase1.define_failure_event(self.df)
        
        coefficients = self.phase1.fit_dynamic_logit(X, y)
        failure_probs = self.phase1.predict_failure_probability(X)
        
        self.results['phase1'] = {
            'coefficients': coefficients,
            'failure_probabilities': failure_probs.tolist(),
            'feature_names': X.columns.tolist(),
            'failure_events': y.tolist()
        }
        
        high_risk_threshold = 0.3
        high_risk = failure_probs > high_risk_threshold
        self.df['FAILURE_PROB'] = failure_probs
        self.df['HIGH_RISK'] = high_risk
        
        # Count UNIQUE high risk cryptos
        unique_risky_df = self.df[self.df['HIGH_RISK'] == True]
        unique_risky_count = unique_risky_df['SYMBOL'].nunique()
        print(f"\nHigh-risk cryptos (P(failure) > {high_risk_threshold}): {unique_risky_count} unique assets")
        
        return self.results['phase1']
    
    def execute_phase2(self, symbols=None):
        """Execute Phase 2: Direct Contagion Modeling"""
        print("\n" + "="*70)
        print("PHASE 2: DISCRETE-TIME DYNAMICAL SYSTEM (Direct Contagion)")
        print("="*70)
        
        if symbols is None:
            symbols = self.df['SYMBOL'].unique()[:20]
        
        df_subset = self.df[self.df['SYMBOL'].isin(symbols)]
        
        # Build C matrix - this will set valid_symbols internally
        C = self.phase2.build_cross_holding_matrix(df_subset)
        if C is None: return None

        # Use only symbols that have complete return data
        valid_symbols = self.phase2.valid_symbols
        n_valid = len(valid_symbols)
        
        print(f"Using {n_valid} symbols with complete data: {valid_symbols}")
        
        # Build asset holding matrix with correct dimensions
        primitive_assets = ['BTC', 'ETH', 'USDT', 'USDC']
        D = self.phase2.build_asset_holding_matrix(valid_symbols, primitive_assets)
        
        # Get initial equity values for valid symbols only
        initial_mcaps = df_subset[df_subset['SYMBOL'].isin(valid_symbols)].groupby('SYMBOL')['MARKET_CAP'].mean()
        initial_mcaps = initial_mcaps.reindex(valid_symbols).fillna(1e6)
        V0 = initial_mcaps.values
        
        T = 50
        p_t = np.random.lognormal(0, 0.02, (T, len(primitive_assets)))
        
        V, failures, cascade_size = self.phase2.simulate_dynamical_system(
            V0, p_t, T=T, beta=0.217, V_bar_ratio=0.8
        )
        
        self.results['phase2'] = {
            'C_matrix': C.tolist(),
            'D_matrix': D.tolist(),
            'equity_trajectories': V.tolist(),
            'failures': failures.astype(int).tolist(),
            'cascade_size': cascade_size.tolist(),
            'symbols': valid_symbols
        }
        
        print(f"Final cascade size: {cascade_size[-1]:.1%}")
        print(f"Total failures: {np.sum(failures[-1])}/{n_valid}")
        
        return self.results['phase2']
    
    def execute_phase3(self, symbols=None):
        """Execute Phase 3: Fire Sale Spiral"""
        print("\n" + "="*70)
        print("PHASE 3: FIRE SALE SPIRAL (Indirect Contagion)")
        print("="*70)
        
        if symbols is None:
            symbols = self.df['SYMBOL'].unique()[:15]
        
        df_subset = self.df[self.df['SYMBOL'].isin(symbols)]
        
        a = self.phase3.estimate_price_impact_coefficient(df_subset)
        collateral_metrics = self.phase3.calculate_collateral_metrics(df_subset)
        
        n = len(symbols)
        m = 4
        
        B = np.random.rand(n, m)
        B = B / (B.sum(axis=1, keepdims=True) + 1e-10) # Normalize
        
        p0 = np.ones(m) * 100
        
        # Generate shocks and PASS THEM CORRECTLY
        shocks = np.random.choice([0, 1], size=n, p=[0.9, 0.1])
        print(f"Initial shocks applied to {np.sum(shocks)} entities")
        
        p, failed, cascade_size, price_decline = self.phase3.simulate_fire_sale_spiral(
            B, p0, shocks, g=0.2, lambda_val=0.5, w=1e7
        )
        
        self.results['phase3'] = {
            'price_impact_coefficient': a.tolist() if a is not None else None,
            'collateral_metrics': collateral_metrics.to_dict() if collateral_metrics is not None else None,
            'price_trajectories': p.tolist(),
            'failures': failed.astype(int).tolist(),
            'cascade_size': cascade_size.tolist(),
            'price_decline': price_decline.tolist()
        }
        
        print(f"Maximum price decline: {np.max(price_decline):.1%}")
        print(f"Final cascade size: {cascade_size[-1]:.1%}")
        
        return self.results['phase3']
    
    def execute_phase4(self):
        """Execute Phase 4: Statistical Validation"""
        print("\n" + "="*70)
        print("PHASE 4: STATISTICAL VALIDATION (CoVaR & GARCH)")
        print("="*70)
        
        if 'LOG_RETURN' not in self.df.columns:
            print("LOG_RETURN column not found. Skipping Phase 4.")
            return None
        
        returns_pivot = self.df.pivot_table(
            index='DATE',
            columns='SYMBOL',
            values='LOG_RETURN'
        ).dropna(how='all').fillna(0)
        
        if returns_pivot.empty or returns_pivot.shape[1] < 2:
            print("Insufficient return data for statistical validation")
            return None
        
        print(f"Analyzing returns for {returns_pivot.shape[1]} symbols over {returns_pivot.shape[0]} periods")
        
        symbols = returns_pivot.columns[:min(2, len(returns_pivot.columns))]
        X_returns = returns_pivot[symbols[0]].values
        Y_returns = returns_pivot[symbols[1]].values if len(symbols) > 1 else returns_pivot[symbols[0]].values
        
        covar_results = self.phase4.calculate_covar(X_returns, Y_returns)
        garch_results = self.phase4.estimate_multivariate_garch(returns_pivot)
        tail_dep_matrix = self.phase4.calculate_tail_dependence(returns_pivot.iloc[:, :min(10, returns_pivot.shape[1])])
        
        self.results['phase4'] = {
            'covar': covar_results,
            'garch': garch_results,
            'tail_dependence': tail_dep_matrix.tolist() if tail_dep_matrix is not None else None
        }
        
        return self.results['phase4']
    
    def execute_phase5(self, adjacency_matrix=None):
        """Execute Phase 5: Network Physics & Resilience"""
        print("\n" + "="*70)
        print("PHASE 5: NETWORK PHYSICS (Resilience Optimization)")
        print("="*70)
        
        if adjacency_matrix is None:
            if 'LOG_RETURN' not in self.df.columns:
                print("LOG_RETURN column not found. Skipping Phase 5.")
                return None
            
            returns_pivot = self.df.pivot_table(
                index='DATE',
                columns='SYMBOL',
                values='LOG_RETURN'
            ).dropna(how='all').fillna(0)
            
            if returns_pivot.empty or returns_pivot.shape[1] < 3:
                print("Insufficient data for network analysis")
                return None
            
            print(f"Building network from {returns_pivot.shape[1]} symbols")
            
            corr_matrix = returns_pivot.corr().values
            adjacency_matrix = (np.abs(corr_matrix) > 0.6).astype(float)
            np.fill_diagonal(adjacency_matrix, 0)
        
        load_metrics = self.phase5.calculate_load_capacity_metrics(adjacency_matrix, alpha=0.25)
        eig_cent, super_spreaders = self.phase5.calculate_eigenvector_centrality(adjacency_matrix)
        efficiency = self.phase5.calculate_network_efficiency(adjacency_matrix)
        
        initial_shocks = np.random.random(adjacency_matrix.shape[0]) * 0.3
        optimal_interventions, optimal_cascade = self.phase5.optimize_interventions(
            adjacency_matrix, initial_shocks, budget=0.1
        )
        
        self.results['phase5'] = {
            'load_capacity_metrics': {k: v.tolist() if isinstance(v, np.ndarray) else v 
                                     for k, v in load_metrics.items()},
            'eigenvector_centrality': eig_cent.tolist(),
            'super_spreaders': super_spreaders.tolist(),
            'network_efficiency': efficiency,
            'optimal_interventions': optimal_interventions.tolist() if optimal_interventions is not None else None,
            'optimal_cascade': optimal_cascade.tolist() if optimal_cascade is not None else None
        }
        
        return self.results['phase5']
    
    def run_complete_analysis(self, n_cryptos=30):
        """Run complete 5-phase analysis"""
        print("\n" + "="*70)
        print("COMPLETE CASCADE FAILURE FRAMEWORK")
        print("="*70)
        print("Executing all 5 phases...")
        
        try:
            self.load_and_prepare_data(n_cryptos=n_cryptos)
            
            self.execute_phase1()
            self.execute_phase2()
            self.execute_phase3()
            self.execute_phase4()
            self.execute_phase5()
            
            report = self._generate_report()
            self._save_results()
            
            return report
            
        except Exception as e:
            print(f"Analysis failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _generate_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "="*70)
        print("ANALYSIS REPORT")
        print("="*70)
        
        report = {
            'summary': {},
            'key_findings': [],
            'recommendations': []
        }
        
        # Unique high risk count
        high_risk_unique = self.df[self.df['HIGH_RISK'] == True]['SYMBOL'].nunique()
        report['summary']['high_risk_cryptos'] = high_risk_unique
        
        if 'phase2' in self.results:
            cascade_final = self.results['phase2']['cascade_size'][-1]
            report['summary']['direct_contagion_size'] = float(cascade_final)
        
        if 'phase3' in self.results:
            price_decline = np.max(self.results['phase3']['price_decline'])
            report['summary']['max_price_decline'] = float(price_decline)
        
        if 'phase5' in self.results:
            efficiency = self.results['phase5']['network_efficiency']
            report['summary']['network_efficiency'] = float(efficiency)
            
            super_spreaders = len(self.results['phase5']['super_spreaders'])
            report['summary']['super_spreader_count'] = int(super_spreaders)
        
        report['key_findings'] = [
            f"High-risk cryptos identified: {report['summary'].get('high_risk_cryptos', 0)} unique assets",
            f"Direct contagion potential: {report['summary'].get('direct_contagion_size', 0):.1%}",
            f"Maximum price decline in fire sale: {report['summary'].get('max_price_decline', 0):.1%}",
            f"Network efficiency: {report['summary'].get('network_efficiency', 0):.3f}",
            f"Super-spreaders identified: {report['summary'].get('super_spreader_count', 0)}"
        ]
        
        report['recommendations'] = [
            "Monitor high-risk cryptos identified in Phase 1",
            "Implement circuit breakers for super-spreader protocols",
            "Diversify away from highly correlated assets",
            "Maintain liquidity buffers for fire sale scenarios",
            "Consider network optimization interventions from Phase 5"
        ]
        
        print("\nSUMMARY:")
        for key, value in report['summary'].items():
            print(f"  {key}: {value}")
        
        print("\nKEY FINDINGS:")
        for finding in report['key_findings']:
            print(f"  • {finding}")
        
        print("\nRECOMMENDATIONS:")
        for rec in report['recommendations']:
            print(f"  • {rec}")
        
        return report
    
    def calculate_contagion_impact_scores(self):
        """
        Calculate the impact each cryptocurrency would have if it failed.
        FIXED: Robust handling of NaN to avoid alphabetical sorting.
        """
        print("\nCalculating contagion impact scores...")
        
        if 'LOG_RETURN' not in self.df.columns:
            return None
        
        # Build correlation network
        returns_pivot = self.df.pivot_table(
            index='DATE',
            columns='SYMBOL',
            values='LOG_RETURN'
        ).dropna(how='all').fillna(0)
        
        if returns_pivot.shape[1] < 3:
            return None
        
        symbols = returns_pivot.columns.tolist()
        corr_matrix = returns_pivot.corr().fillna(0).values
        
        # Get Median Market Caps (fill missing with 0)
        mcaps = self.df.groupby('SYMBOL')['MARKET_CAP'].median().fillna(0)
        
        impact_scores = []
        
        for i, symbol in enumerate(symbols):
            # 1. Correlation-based impact (Sum of Abs Correlations)
            # Higher correlation = more impact
            weighted_impact = np.sum(np.abs(corr_matrix[i, :]))
            
            # 2. Get market cap
            avg_mcap = mcaps.get(symbol, 0)
            
            # 3. Combined impact score
            # Log transform mcap to prevent one massive coin from breaking the scale completely
            # but preserve order.
            log_mcap = np.log10(avg_mcap + 1)
            
            combined_impact = (weighted_impact * 0.5) + (log_mcap * 0.5)
            
            impact_scores.append({
                'SYMBOL': symbol,
                'CONTAGION_IMPACT_SCORE': combined_impact,
                'WEIGHTED_CORRELATION': weighted_impact,
                'AVG_MARKET_CAP': avg_mcap
            })
        
        impact_df = pd.DataFrame(impact_scores)
        
        # Robust Sorting
        impact_df = impact_df.sort_values('CONTAGION_IMPACT_SCORE', ascending=False)
        impact_df['IMPACT_RANK'] = range(1, len(impact_df) + 1)
        
        print(f"Calculated impact scores for {len(impact_df)} cryptocurrencies")
        if not impact_df.empty:
            print(f"Top impactor: {impact_df.iloc[0]['SYMBOL']} (score: {impact_df.iloc[0]['CONTAGION_IMPACT_SCORE']:.4f})")
        
        return impact_df
    
    def _save_results(self):
        """Save all results to files - 8 different files RESTORED"""
        output_dir = os.path.join(self.data_dir, "cascade_framework_results")
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n" + "="*70)
        print("SAVING RESULTS (8 FILES)")
        print("="*70)
        
        # 1. Save COMPLETE results dictionary (JSON)
        results_file = os.path.join(output_dir, "complete_results.json")
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=self._numpy_serializer)
        print(f"✓ complete_results.json - All technical results")
        
        if 'FAILURE_PROB' not in self.df.columns:
            return
        
        # 2. Save COMPLETE predictions
        predictions_file = os.path.join(output_dir, "predictions_complete.csv")
        cols = ['DATE', 'SYMBOL', 'FAILURE_PROB', 'HIGH_RISK', 'Close', 'Volume', 'MARKET_CAP']
        self.df[ [c for c in cols if c in self.df.columns] ].to_csv(predictions_file, index=False)
        print(f"✓ predictions_complete.csv - Complete dataset")
        
        # 3. Calculate impact scores
        impact_df = self.calculate_contagion_impact_scores()
        
        # 4. Save RISK SUMMARY
        summary_df = self.df.groupby('SYMBOL').agg({
            'FAILURE_PROB': 'mean',
            'HIGH_RISK': 'max',
            'MARKET_CAP': 'last',
            'Close': 'last'
        }).reset_index()
        
        if impact_df is not None:
            summary_df = pd.merge(summary_df, impact_df[['SYMBOL', 'CONTAGION_IMPACT_SCORE']], on='SYMBOL', how='left')
        
        summary_df = summary_df.sort_values('FAILURE_PROB', ascending=False)
        summary_df.to_csv(os.path.join(output_dir, "risk_summary.csv"), index=False)
        print(f"✓ risk_summary.csv - One row per crypto")
        
        # 5. Save TOP 200 RISK
        summary_df.head(200).to_csv(os.path.join(output_dir, "top_200_highest_failure_risk.csv"), index=False)
        print(f"✓ top_200_highest_failure_risk.csv")
        
        # 6. Save TOP 100 IMPACT
        if impact_df is not None:
            impact_df.head(100).to_csv(os.path.join(output_dir, "top_100_highest_contagion_impact.csv"), index=False)
            print(f"✓ top_100_highest_contagion_impact.csv")
            
            # 7. Save FULL IMPACT
            impact_df.to_csv(os.path.join(output_dir, "full_impact_scores.csv"), index=False)
            print(f"✓ full_impact_scores.csv")
        
        # 8. Save DANGER ZONE (High Risk + High Impact)
        if impact_df is not None:
            danger_df = summary_df[
                (summary_df['FAILURE_PROB'] > 0.3) & 
                (summary_df['CONTAGION_IMPACT_SCORE'] > summary_df['CONTAGION_IMPACT_SCORE'].median())
            ]
            danger_df.to_csv(os.path.join(output_dir, "critical_high_risk_high_impact.csv"), index=False)
            print(f"✓ critical_high_risk_high_impact.csv - {len(danger_df)} assets")
            
        # 9. Top 10 Details
        top_10 = summary_df.head(10)['SYMBOL'].tolist()
        top_10_df = self.df[self.df['SYMBOL'].isin(top_10)]
        top_10_df.to_csv(os.path.join(output_dir, "top_10_high_risk_details.csv"), index=False)
        print(f"✓ top_10_high_risk_details.csv")

    def _numpy_serializer(self, obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, (np.int64, np.int32)): return int(obj)
        if isinstance(obj, (np.float64, np.float32)): return float(obj)
        return str(obj)

# ==================== MAIN EXECUTION ====================
def main():
    """Execute complete cascade framework"""
    
    BASE_DIR = r"D:\Sadra Foroutan\Cascading Failures in DeFi Liquidity"
    DATA_DIR = os.path.join(BASE_DIR, "crypto_historical_data")
    
    print("\n" + "="*70)
    print("ECONOPHYSICS CASCADE FAILURE FRAMEWORK")
    print("="*70)
    print("Implementing all 5 phases of the theoretical framework:")
    print("1. Dynamic Logit Model (Individual Failure Probability)")
    print("2. Discrete-time Dynamical System (Direct Contagion)")
    print("3. Fire Sale Spiral (Indirect Contagion)")
    print("4. Statistical Validation (CoVaR & GARCH)")
    print("5. Network Physics (Resilience Optimization)")
    print("="*70)
    
    n_cryptos = int(input("\nNumber of cryptocurrencies to analyze (20-50 recommended): ") or "30")
    
    framework = CompleteCascadeFramework(DATA_DIR)
    
    try:
        report = framework.run_complete_analysis(n_cryptos=n_cryptos)
        
        if report:
            print("\n" + "="*70)
            print("FRAMEWORK EXECUTION COMPLETE")
            print("="*70)
            print("\nThe complete econophysics cascade framework has been executed.")
            print("Results include:")
            print("  • Individual failure probabilities (Phase 1)")
            print("  • Direct contagion simulations (Phase 2)")
            print("  • Fire sale spiral analysis (Phase 3)")
            print("  • Statistical validation metrics (Phase 4)")
            print("  • Network resilience optimization (Phase 5)")
            
    except Exception as e:
        print(f"\nFramework execution failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()