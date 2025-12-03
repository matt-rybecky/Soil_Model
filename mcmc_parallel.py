"""
Parallel MCMC Parameter Fitting with Integrated Uncertainty Quantification
=========================================================================

Parallelized Markov Chain Monte Carlo implementation for simultaneous parameter
estimation and uncertainty quantification. Replaces differential evolution and
separate uncertainty analysis with a single, efficient approach.

Features:
- Multiple parallel chains for robust sampling
- Adaptive Metropolis-Hastings algorithm
- Convergence diagnostics (Gelman-Rubin, ESS, autocorrelation)
- Model caching for efficiency
- Choice of uniform or Gaussian priors
- Integrated uncertainty quantification

Author: MCMC Implementation for Soil Evaporation Research
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Callable, Union
from pathlib import Path
import time
from dataclasses import dataclass, field
from scipy import stats
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from collections import OrderedDict
import hashlib
import pickle
import warnings

from config_manager import ModelConfiguration, ParameterFittingConfig
from soil_model import SoilEvaporationModel
from fitting_utils import (
    load_target_data, 
    interpolate_target_to_model_grid,
    interpolate_model_to_target_depths,
    create_parameter_mapping,
    validate_parameter_bounds,
    calculate_residual_statistics
)


@dataclass
class MCMCResults:
    """Container for MCMC results with convergence diagnostics and complete model outputs"""
    chains: np.ndarray  # All chains (n_chains x n_samples x n_params)
    log_likelihoods: np.ndarray  # Log-likelihood values (n_chains x n_samples)
    acceptance_rates: Dict[int, float]  # Per-chain acceptance rates
    best_params: Dict[str, float]  # MAP or posterior median
    param_stats: Dict[str, Dict[str, float]]  # Parameter statistics
    param_intervals: Dict[str, Tuple[float, float]]  # 95% credible intervals
    convergence_diagnostics: Dict[str, Any]  # R-hat, ESS, etc.
    prediction_envelope: Dict[str, np.ndarray]  # Model prediction bands
    effective_sample_sizes: Dict[str, float]  # ESS per parameter
    autocorr_times: Dict[str, float]  # Autocorrelation times
    runtime_seconds: float
    n_chains: int
    n_warmup: int
    n_samples: int
    prior_type: str  # 'uniform' or 'gaussian'
    
    # Complete model outputs stored during MCMC
    model_outputs: Dict[str, Any] = field(default_factory=dict)  # Stored model results
    target_depths: np.ndarray = field(default_factory=lambda: np.array([]))  # Target data depths
    chi_squared_components: Dict[str, np.ndarray] = field(default_factory=dict)  # Chi-squared breakdown
    residual_statistics: Dict[str, Any] = field(default_factory=dict)  # Comprehensive residual stats
    
    def get_posterior_samples(self) -> np.ndarray:
        """Get flattened posterior samples from all chains"""
        return self.chains.reshape(-1, self.chains.shape[-1])
    
    def get_best_fit_model_output(self) -> Dict[str, Any]:
        """Get the model output corresponding to the best (MAP) parameter set"""
        if not self.model_outputs:
            return {}
        
        # Find the stored output with highest log-posterior (MAP estimate)
        best_output = None
        best_log_post = -np.inf
        
        for output in self.model_outputs:
            if output.get('log_posterior', -np.inf) > best_log_post:
                best_log_post = output['log_posterior']
                best_output = output
        
        return best_output.get('model_results', {}) if best_output else {}


class ModelCache:
    """LRU cache for model evaluations to avoid redundant calculations"""
    
    def __init__(self, max_size: int = 1000):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.hits = 0
        self.misses = 0
        
    def _hash_params(self, params: np.ndarray) -> str:
        """Create hash key from parameters"""
        # Round to reasonable precision to allow near-matches
        rounded = np.round(params, decimals=8)
        return hashlib.md5(rounded.tobytes()).hexdigest()
    
    def get(self, params: np.ndarray) -> Optional[Dict]:
        """Get cached result if available"""
        key = self._hash_params(params)
        if key in self.cache:
            self.hits += 1
            # Move to end (most recently used)
            self.cache.move_to_end(key)
            return self.cache[key]
        self.misses += 1
        return None
    
    def set(self, params: np.ndarray, result: Dict):
        """Store result in cache"""
        key = self._hash_params(params)
        self.cache[key] = result
        self.cache.move_to_end(key)
        
        # Remove oldest if cache is full
        if len(self.cache) > self.max_size:
            self.cache.popitem(last=False)
    
    def get_stats(self) -> Dict[str, float]:
        """Get cache statistics"""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0
        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'size': len(self.cache)
        }


class ParallelMCMC:
    """
    Parallel MCMC implementation with multiple chains and convergence diagnostics
    """
    
    def __init__(self, base_config: ModelConfiguration,
                 target_data_file: Path,
                 fitting_config: ParameterFittingConfig = None):
        """
        Initialize Parallel MCMC fitter
        
        Args:
            base_config: Base model configuration
            target_data_file: Path to experimental target data CSV
            fitting_config: Parameter fitting configuration
        """
        self.base_config = base_config
        self.fitting_config = fitting_config or ParameterFittingConfig()
        
        # Load target data with uncertainties
        self.original_target_data = load_target_data(target_data_file)
        self.target_data_file = target_data_file
        
        # Interpolate target data to model depth grid for smoother fitting
        print("Interpolating target data to model grid...")
        self.target_data = interpolate_target_to_model_grid(
            self.original_target_data, 
            base_config.numerical.depth_step,
            base_config.soil.depth
        )
        
        # Setup parameters
        self.param_mapping = create_parameter_mapping()
        self.active_params = self._get_active_parameters()
        self.bounds = self._get_parameter_bounds()
        self.n_params = len(self.active_params)
        
        # Validate bounds
        bounds_dict = {param: bounds for param, bounds in zip(self.active_params, self.bounds)}
        validate_parameter_bounds(bounds_dict)
        
        # MCMC settings
        self.n_chains = 4  # Number of parallel chains
        self.n_warmup = 2000  # Warmup iterations per chain
        self.n_samples = 5000  # Production samples per chain
        self.thin = 1  # Thinning interval
        self.adaptation_interval = 100  # Update proposal every N steps during warmup
        self.target_acceptance = 0.234  # Optimal for multi-dimensional
        
        # Prior distribution settings
        self.prior_type = 'uniform'  # Can be 'uniform' or 'gaussian'
        self.prior_params = {}  # Will store mean/std for Gaussian priors
        
        # Convergence settings
        self.check_convergence_every = 500  # Check convergence during sampling
        self.r_hat_threshold = 1.01  # Gelman-Rubin threshold
        self.min_ess = 100  # Minimum effective sample size per parameter
        self.auto_stop = True  # Stop when converged
        
        # Model cache (will be per-process in parallel execution)
        self.cache_size = 1000
        
        # Progress tracking
        self.progress_callback = None
        self.stop_requested = False
        
        print(f"✓ Parallel MCMC Fitter initialized")
        print(f"  Parameters: {len(self.active_params)} - {', '.join(self.active_params)}")
        print(f"  Target data: {len(self.target_data)} depth points")
        print(f"  Chains: {self.n_chains} parallel chains")
        print(f"  Samples: {self.n_warmup} warmup + {self.n_samples} production per chain")
        
    def set_prior_type(self, prior_type: str = 'uniform'):
        """
        Set the prior distribution type
        
        Args:
            prior_type: 'uniform' or 'gaussian'
        """
        if prior_type not in ['uniform', 'gaussian']:
            raise ValueError("prior_type must be 'uniform' or 'gaussian'")
        
        self.prior_type = prior_type
        
        if prior_type == 'gaussian':
            # Set up Gaussian prior parameters (centered at midpoint of bounds)
            self.prior_params = {}
            for i, param in enumerate(self.active_params):
                low, high = self.bounds[i]
                mean = (low + high) / 2
                # Standard deviation is 1/6 of range (99.7% within bounds)
                std = (high - low) / 6
                self.prior_params[param] = {'mean': mean, 'std': std}
                
        print(f"  Prior type set to: {prior_type}")
    
    def _get_active_parameters(self) -> List[str]:
        """Get list of parameters to be fitted"""
        active = []
        param_flags = {
            # Atmospheric parameters
            'relative_humidity': self.fitting_config.fit_relative_humidity,
            'temperature': self.fitting_config.fit_temperature,
            'wind_speed': self.fitting_config.fit_wind_speed,
            'd18O_rain': self.fitting_config.fit_d18O_rain,
            'D_prime_17O_rain': self.fitting_config.fit_D_prime_17O_rain,
            'd18O_vapor': self.fitting_config.fit_d18O_vapor,
            'D_prime_17O_vapor': self.fitting_config.fit_D_prime_17O_vapor,
            
            # Physical parameters
            'porosity': self.fitting_config.fit_porosity,
            'tortuosity': self.fitting_config.fit_tortuosity,
            'theta_diff': getattr(self.fitting_config, 'fit_theta_diff', False),
            'water_threshold': getattr(self.fitting_config, 'fit_water_threshold', False),
            
            # Numerical parameters
            'depth': getattr(self.fitting_config, 'fit_depth', False),
            'depth_step': getattr(self.fitting_config, 'fit_depth_step', False),
            'timestep_seconds': getattr(self.fitting_config, 'fit_timestep_seconds', False),
            'timestep_multiplier': getattr(self.fitting_config, 'fit_timestep_multiplier', False)
        }
        
        for param, should_fit in param_flags.items():
            if should_fit:
                active.append(param)
        
        if not active:
            raise ValueError("No parameters selected for fitting")
        
        # Check for conflicting timestep parameters
        if 'timestep_seconds' in active and 'timestep_multiplier' in active:
            raise ValueError("Cannot fit both timestep_seconds and timestep_multiplier simultaneously")
        
        return active
    
    def _get_parameter_bounds(self) -> List[Tuple[float, float]]:
        """Get bounds for active parameters"""
        bounds_map = {
            # Atmospheric parameters
            'relative_humidity': self.fitting_config.bounds_relative_humidity,
            'temperature': self.fitting_config.bounds_temperature,
            'wind_speed': self.fitting_config.bounds_wind_speed,
            'd18O_rain': self.fitting_config.bounds_d18O_rain,
            'D_prime_17O_rain': self.fitting_config.bounds_D_prime_17O_rain,
            'd18O_vapor': self.fitting_config.bounds_d18O_vapor,
            'D_prime_17O_vapor': self.fitting_config.bounds_D_prime_17O_vapor,
            
            # Physical parameters
            'porosity': self.fitting_config.bounds_porosity,
            'tortuosity': self.fitting_config.bounds_tortuosity,
            'theta_diff': getattr(self.fitting_config, 'bounds_theta_diff', (0.500, 0.520)),
            'water_threshold': getattr(self.fitting_config, 'bounds_water_threshold', (1e-6, 1e-3)),
            
            # Numerical parameters
            'depth': getattr(self.fitting_config, 'bounds_depth', (20.0, 200.0)),
            'depth_step': getattr(self.fitting_config, 'bounds_depth_step', (0.5, 5.0)),
            'timestep_seconds': getattr(self.fitting_config, 'bounds_timestep_seconds', (10.0, 300.0)),
            'timestep_multiplier': getattr(self.fitting_config, 'bounds_timestep_multiplier', (0.5, 10.0))
        }
        
        return [bounds_map[param] for param in self.active_params]
    
    def calculate_log_prior(self, params: np.ndarray) -> float:
        """
        Calculate log prior probability
        
        Args:
            params: Parameter values
            
        Returns:
            Log prior probability
        """
        # Check bounds first
        for i, (low, high) in enumerate(self.bounds):
            if params[i] < low or params[i] > high:
                return -np.inf
        
        if self.prior_type == 'uniform':
            # Uniform prior within bounds (constant, so log(1) = 0)
            return 0.0
        
        elif self.prior_type == 'gaussian':
            # Gaussian prior centered at midpoint of bounds
            log_prior = 0.0
            for i, param_name in enumerate(self.active_params):
                prior_info = self.prior_params[param_name]
                # Normal log PDF
                log_prior += stats.norm.logpdf(
                    params[i], 
                    loc=prior_info['mean'], 
                    scale=prior_info['std']
                )
            return log_prior
        
        else:
            raise ValueError(f"Unknown prior type: {self.prior_type}")
    
    def calculate_log_likelihood(self, params: np.ndarray, cache: ModelCache = None) -> float:
        """
        Calculate log likelihood using chi-squared with measurement uncertainties
        
        Args:
            params: Parameter values
            cache: Optional model cache
            
        Returns:
            Log likelihood value
        """
        try:
            # Check cache first
            if cache:
                cached_result = cache.get(params)
                if cached_result is not None:
                    return cached_result['log_likelihood']
            
            # Update configuration with parameters
            config = self._update_config_with_parameters(params)
            
            # Run model
            model = SoilEvaporationModel(config)
            results = model.run_simulation()
            
            # Determine time point for comparison
            if self.fitting_config.target_day is not None:
                time_idx = np.argmin(np.abs(results['times_days'] - self.fitting_config.target_day))
            else:
                time_idx = -1
            
            # Extract model predictions
            model_depths = results['depth_nodes']
            model_d18O = results['d18O'][time_idx, :]
            model_D17O = results['delta_prime'][time_idx, :]
            
            # Interpolate to target depths
            target_depths = self.target_data['depth'].values
            interp_d18O = interpolate_model_to_target_depths(
                model_depths, model_d18O, target_depths
            )
            interp_D17O = interpolate_model_to_target_depths(
                model_depths, model_D17O, target_depths
            )
            
            # Calculate chi-squared with uncertainties
            d18O_unc = self.target_data['d18O_uncertainty'].values
            D17O_unc = self.target_data['D17O_uncertainty'].values
            
            chi2_d18O = np.sum(
                (interp_d18O - self.target_data['d18O'].values)**2 / d18O_unc**2
            )
            chi2_D17O = np.sum(
                (interp_D17O - self.target_data['D17O'].values)**2 / D17O_unc**2
            )
            
            # Log likelihood (negative half chi-squared)
            log_likelihood = -0.5 * (chi2_d18O + chi2_D17O)
            
            # Cache the result
            if cache:
                cache.set(params, {
                    'log_likelihood': log_likelihood,
                    'model_d18O': interp_d18O,
                    'model_D17O': interp_D17O
                })
            
            return log_likelihood
            
        except Exception as e:
            # Model failure returns very low likelihood
            return -1e10
    
    def calculate_log_posterior(self, params: np.ndarray, cache: ModelCache = None) -> float:
        """
        Calculate log posterior (prior * likelihood)
        
        Args:
            params: Parameter values
            cache: Optional model cache
            
        Returns:
            Log posterior value
        """
        log_prior = self.calculate_log_prior(params)
        if np.isneginf(log_prior):
            return -np.inf
        
        log_likelihood = self.calculate_log_likelihood(params, cache)
        return log_prior + log_likelihood
    
    def _update_config_with_parameters(self, params: np.ndarray) -> ModelConfiguration:
        """Create new configuration with updated parameter values"""
        config_dict = self.base_config.to_dict()
        new_config = ModelConfiguration.from_dict(config_dict)
        
        # Update parameters
        for i, param_name in enumerate(self.active_params):
            config_path = self.param_mapping[param_name]
            self._set_nested_config_value(new_config, config_path, params[i])
        
        # Set appropriate timestep mode
        if 'timestep_seconds' in self.active_params:
            new_config.numerical.timestep_mode = 'direct'
        elif 'timestep_multiplier' in self.active_params:
            new_config.numerical.timestep_mode = 'multiplier'
        
        return new_config
    
    def _set_nested_config_value(self, config: ModelConfiguration, 
                                path: str, value: float):
        """Set nested configuration value using dot notation"""
        parts = path.split('.')
        obj = config
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)
    
    def initialize_chains(self) -> List[np.ndarray]:
        """
        Initialize starting points for all chains using Latin Hypercube Sampling
        
        Returns:
            List of starting parameter vectors for each chain
        """
        from scipy.stats import qmc
        
        # Use Latin Hypercube to get dispersed starting points
        sampler = qmc.LatinHypercube(d=self.n_params, seed=42)
        unit_samples = sampler.random(n=self.n_chains)
        
        # Scale to parameter bounds
        bounds_array = np.array(self.bounds)
        starting_points = []
        
        for i in range(self.n_chains):
            params = unit_samples[i] * (bounds_array[:, 1] - bounds_array[:, 0]) + bounds_array[:, 0]
            starting_points.append(params)
        
        print(f"  Initialized {self.n_chains} chains with dispersed starting points")
        return starting_points
    
    def run_mcmc(self, progress_callback: Optional[Callable] = None) -> MCMCResults:
        """
        Run parallel MCMC chains with convergence diagnostics
        
        Args:
            progress_callback: Optional callback for progress updates
            
        Returns:
            MCMCResults object with full posterior and diagnostics
        """
        self.progress_callback = progress_callback
        self.stop_requested = False
        
        print(f"\nStarting Parallel MCMC with {self.n_chains} chains")
        print(f"  Prior type: {self.prior_type}")
        print(f"  Warmup: {self.n_warmup} iterations per chain")
        print(f"  Sampling: {self.n_samples} iterations per chain")
        print(f"  Total samples: {self.n_chains * self.n_samples}")
        
        start_time = time.time()
        
        # Initialize chains with dispersed starting points
        starting_points = self.initialize_chains()
        
        # Setup shared memory for convergence monitoring (if using threads)
        # Note: For processes, we'll use simpler convergence checking at fixed intervals
        
        # Run chains in parallel
        with ProcessPoolExecutor(max_workers=self.n_chains) as executor:
            # Submit all chain tasks
            chain_futures = []
            for chain_id in range(self.n_chains):
                future = executor.submit(
                    run_single_chain,
                    chain_id,
                    starting_points[chain_id],
                    self.base_config.to_dict(),
                    self.target_data.to_dict(),
                    self.target_data_file,
                    self.active_params,
                    self.bounds,
                    self.param_mapping,
                    self.fitting_config,
                    self.n_warmup,
                    self.n_samples,
                    self.thin,
                    self.prior_type,
                    self.prior_params if self.prior_type == 'gaussian' else None,
                    self.cache_size,
                    self.check_convergence_every,
                    self.r_hat_threshold,
                    self.min_ess,
                    self.auto_stop,
                    None,  # shared_chains_dict (not used with processes)
                    None   # chain_lock (not used with processes)
                )
                chain_futures.append(future)
            
            # Collect results as chains complete
            chains = []
            log_likelihoods = []
            acceptance_rates = {}
            all_stored_outputs = []
            
            for i, future in enumerate(as_completed(chain_futures)):
                try:
                    result = future.result()
                    chains.append(result['chain'])
                    log_likelihoods.append(result['log_likelihoods'])
                    acceptance_rates[result['chain_id']] = result['acceptance_rate']
                    
                    # Collect stored model outputs
                    if 'stored_model_outputs' in result:
                        for output in result['stored_model_outputs']:
                            output['chain_id'] = result['chain_id']  # Add chain identifier
                        all_stored_outputs.extend(result['stored_model_outputs'])
                    
                    print(f"  Chain {result['chain_id']} completed: "
                          f"acceptance rate = {result['acceptance_rate']:.2%}")
                    
                    if self.progress_callback:
                        self.progress_callback(
                            'chain_complete', 
                            {'chain': i+1, 'total': self.n_chains}
                        )
                        
                except Exception as e:
                    print(f"  Chain {i} failed: {e}")
                    raise RuntimeError(f"MCMC chain {i} failed: {e}")
        
        # Convert to arrays
        chains = np.array(chains)
        log_likelihoods = np.array(log_likelihoods)
        
        runtime = time.time() - start_time
        
        print(f"\n✓ MCMC completed in {runtime:.1f} seconds")
        print(f"  Total samples: {chains.shape[0] * chains.shape[1]}")
        print(f"  Mean acceptance rate: {np.mean(list(acceptance_rates.values())):.2%}")
        
        # Calculate convergence diagnostics
        print("\nCalculating convergence diagnostics...")
        diagnostics = self.calculate_convergence_diagnostics(chains, log_likelihoods)
        
        # Calculate parameter statistics and intervals
        print("Calculating parameter statistics...")
        param_stats, param_intervals, best_params = self.calculate_parameter_statistics(
            chains, log_likelihoods
        )
        
        # Calculate effective sample sizes
        ess = self.calculate_effective_sample_sizes(chains)
        
        # Calculate autocorrelation times
        autocorr_times = self.calculate_autocorrelation_times(chains)
        
        # Calculate prediction envelope from stored results
        print("Creating prediction envelope from stored model outputs...")
        prediction_envelope = self.create_prediction_envelope_from_stored_results(all_stored_outputs)
        
        # Create comprehensive statistical analysis
        comprehensive_stats = self.calculate_comprehensive_statistics(all_stored_outputs)
        
        # Create results object
        results = MCMCResults(
            chains=chains,
            log_likelihoods=log_likelihoods,
            acceptance_rates=acceptance_rates,
            best_params=best_params,
            param_stats=param_stats,
            param_intervals=param_intervals,
            convergence_diagnostics=diagnostics,
            prediction_envelope=prediction_envelope,
            effective_sample_sizes=ess,
            autocorr_times=autocorr_times,
            runtime_seconds=runtime,
            n_chains=self.n_chains,
            n_warmup=self.n_warmup,
            n_samples=self.n_samples,
            prior_type=self.prior_type,
            model_outputs=all_stored_outputs,
            target_depths=self.target_data['depth'].values,
            chi_squared_components=comprehensive_stats['chi_squared_components'],
            residual_statistics=comprehensive_stats['residual_statistics']
        )
        
        # Print summary
        self._print_results_summary(results)
        
        return results
    
    def calculate_convergence_diagnostics(self, chains: np.ndarray, 
                                         log_likelihoods: np.ndarray) -> Dict[str, Any]:
        """
        Calculate Gelman-Rubin statistic and other convergence metrics
        
        Args:
            chains: Array of chains (n_chains x n_samples x n_params)
            log_likelihoods: Log-likelihood values
            
        Returns:
            Dictionary of convergence diagnostics
        """
        n_chains, n_samples, n_params = chains.shape
        
        # Gelman-Rubin statistic (R-hat) for each parameter
        r_hat = {}
        for i, param in enumerate(self.active_params):
            param_chains = chains[:, :, i]
            
            # Between-chain variance
            chain_means = np.mean(param_chains, axis=1)
            B = n_samples * np.var(chain_means, ddof=1)
            
            # Within-chain variance
            chain_vars = np.var(param_chains, axis=1, ddof=1)
            W = np.mean(chain_vars)
            
            # Posterior variance estimate
            var_plus = ((n_samples - 1) / n_samples) * W + (1 / n_samples) * B
            
            # R-hat
            r_hat[param] = np.sqrt(var_plus / W) if W > 0 else np.inf
        
        # Check convergence
        max_r_hat = max(r_hat.values())
        converged = max_r_hat < self.r_hat_threshold
        
        diagnostics = {
            'r_hat': r_hat,
            'max_r_hat': max_r_hat,
            'converged': converged,
            'n_chains': n_chains,
            'n_samples_per_chain': n_samples,
            'total_samples': n_chains * n_samples
        }
        
        return diagnostics
    
    def calculate_effective_sample_sizes(self, chains: np.ndarray) -> Dict[str, float]:
        """
        Calculate effective sample size for each parameter
        
        Args:
            chains: Array of chains (n_chains x n_samples x n_params)
            
        Returns:
            Dictionary of ESS values per parameter
        """
        # Flatten chains for ESS calculation
        flattened = chains.reshape(-1, chains.shape[-1])
        
        ess = {}
        for i, param in enumerate(self.active_params):
            param_samples = flattened[:, i]
            
            # Calculate autocorrelation
            n = len(param_samples)
            acf = np.correlate(param_samples - np.mean(param_samples), 
                              param_samples - np.mean(param_samples), 
                              mode='full')[n-1:] / np.var(param_samples) / n
            
            # Find first negative autocorrelation
            first_negative = np.where(acf < 0)[0]
            if len(first_negative) > 0:
                cutoff = first_negative[0]
            else:
                cutoff = len(acf)
            
            # ESS estimate
            sum_acf = 1 + 2 * np.sum(acf[1:cutoff])
            ess[param] = n / sum_acf if sum_acf > 0 else n
        
        return ess
    
    def calculate_autocorrelation_times(self, chains: np.ndarray) -> Dict[str, float]:
        """
        Calculate integrated autocorrelation time for each parameter
        
        Args:
            chains: Array of chains (n_chains x n_samples x n_params)
            
        Returns:
            Dictionary of autocorrelation times per parameter
        """
        autocorr_times = {}
        
        for i, param in enumerate(self.active_params):
            # Use first chain for autocorrelation calculation
            param_samples = chains[0, :, i]
            
            # Estimate autocorrelation time
            n = len(param_samples)
            acf = np.correlate(param_samples - np.mean(param_samples),
                              param_samples - np.mean(param_samples),
                              mode='full')[n-1:] / np.var(param_samples) / n
            
            # Integrate until first negative
            first_negative = np.where(acf < 0)[0]
            if len(first_negative) > 0:
                cutoff = first_negative[0]
            else:
                cutoff = min(n // 4, len(acf))  # Use at most 1/4 of chain
            
            tau = 1 + 2 * np.sum(acf[1:cutoff])
            autocorr_times[param] = tau
        
        return autocorr_times
    
    def calculate_parameter_statistics(self, chains: np.ndarray, 
                                      log_likelihoods: np.ndarray) -> Tuple[Dict, Dict, Dict]:
        """
        Calculate parameter statistics from posterior samples
        
        Args:
            chains: Array of chains
            log_likelihoods: Log-likelihood values
            
        Returns:
            Tuple of (param_stats, param_intervals, best_params)
        """
        # Flatten chains
        posterior = chains.reshape(-1, chains.shape[-1])
        flat_ll = log_likelihoods.flatten()
        
        # Find MAP estimate (maximum a posteriori)
        map_idx = np.argmax(flat_ll)
        map_params = posterior[map_idx]
        
        param_stats = {}
        param_intervals = {}
        best_params = {}
        
        for i, param in enumerate(self.active_params):
            param_samples = posterior[:, i]
            
            # Calculate statistics
            param_stats[param] = {
                'mean': np.mean(param_samples),
                'median': np.median(param_samples),
                'std': np.std(param_samples),
                'map': map_params[i],
                'q25': np.percentile(param_samples, 25),
                'q75': np.percentile(param_samples, 75)
            }
            
            # 95% credible interval
            param_intervals[param] = (
                np.percentile(param_samples, 2.5),
                np.percentile(param_samples, 97.5)
            )
            
            # Use MAP as best estimate
            best_params[param] = map_params[i]
        
        return param_stats, param_intervals, best_params
    
    def calculate_prediction_envelope(self, chains: np.ndarray, 
                                     percentiles: List[float] = [2.5, 50, 97.5]) -> Dict:
        """
        Calculate model prediction envelope from posterior samples
        
        Args:
            chains: Array of chains
            percentiles: Percentiles to calculate
            
        Returns:
            Dictionary with prediction bands
        """
        # Sample from posterior (thin to avoid memory issues)
        n_samples_to_use = min(1000, chains.shape[0] * chains.shape[1])
        posterior = chains.reshape(-1, chains.shape[-1])
        
        # Random sample from posterior
        sample_idx = np.random.choice(len(posterior), n_samples_to_use, replace=False)
        samples = posterior[sample_idx]
        
        # Run models for samples
        target_depths = self.target_data['depth'].values
        d18O_predictions = []
        D17O_predictions = []
        
        print(f"  Calculating prediction envelope from {n_samples_to_use} samples...")
        
        cache = ModelCache(max_size=self.cache_size)
        
        for i, params in enumerate(samples):
            if i % 100 == 0:
                print(f"    Processing sample {i}/{n_samples_to_use}")
            
            try:
                # Get model predictions (uses cache)
                log_lik = self.calculate_log_likelihood(params, cache)
                
                # Get cached model output
                cached = cache.get(params)
                if cached and 'model_d18O' in cached:
                    d18O_predictions.append(cached['model_d18O'])
                    D17O_predictions.append(cached['model_D17O'])
                    
            except Exception:
                continue
        
        if len(d18O_predictions) == 0:
            return {}
        
        # Calculate percentiles
        d18O_predictions = np.array(d18O_predictions)
        D17O_predictions = np.array(D17O_predictions)
        
        envelope = {
            'depths': target_depths
        }
        
        for p in percentiles:
            envelope[f'd18O_p{p}'] = np.percentile(d18O_predictions, p, axis=0)
            envelope[f'D17O_p{p}'] = np.percentile(D17O_predictions, p, axis=0)
        
        # Add convenient names
        envelope['d18O_lower'] = envelope['d18O_p2.5']
        envelope['d18O_median'] = envelope['d18O_p50']
        envelope['d18O_upper'] = envelope['d18O_p97.5']
        envelope['D17O_lower'] = envelope['D17O_p2.5']
        envelope['D17O_median'] = envelope['D17O_p50']
        envelope['D17O_upper'] = envelope['D17O_p97.5']
        
        return envelope
    
    def create_prediction_envelope_from_stored_results(self, stored_outputs, 
                                                      percentiles=[2.5, 50, 97.5]):
        """
        Create prediction envelope from stored model outputs (much faster!)
        
        Args:
            stored_outputs: List of stored model results from MCMC
            percentiles: Percentiles to calculate for envelope
            
        Returns:
            Dictionary with prediction bands
        """
        if not stored_outputs:
            print("  No stored model outputs available")
            return {}
        
        print(f"  Using {len(stored_outputs)} stored model results")
        
        # Extract full model results for smooth envelope
        d18O_predictions_full = []
        D17O_predictions_full = []
        model_depths = None
        
        for output in stored_outputs:
            if 'model_results' in output:
                results = output['model_results']
                if 'full_model_results' in results:
                    full_results = results['full_model_results']
                    time_idx = results.get('target_time_idx', -1)
                    d18O_predictions_full.append(full_results['d18O'][time_idx, :])
                    D17O_predictions_full.append(full_results['delta_prime'][time_idx, :])
                    if model_depths is None:
                        model_depths = full_results['depth_nodes']
        
        # If no full results available, fall back to interpolated results
        if len(d18O_predictions_full) == 0:
            print("  No full model results available, using interpolated values")
            d18O_predictions = []
            D17O_predictions = []
            target_depths = None
            
            for output in stored_outputs:
                if 'model_results' in output:
                    results = output['model_results']
                    d18O_predictions.append(results['interpolated_d18O'])
                    D17O_predictions.append(results['interpolated_D17O'])
                    if target_depths is None:
                        target_depths = results['target_depths']
            
            if len(d18O_predictions) == 0:
                return {}
            
            # Convert to arrays and create envelope
            d18O_array = np.array(d18O_predictions)
            D17O_array = np.array(D17O_predictions)
            depths_for_envelope = target_depths
        else:
            # Use full model results for smooth envelope
            print(f"  Creating smooth envelope from {len(d18O_predictions_full)} full model results")
            d18O_array = np.array(d18O_predictions_full)
            D17O_array = np.array(D17O_predictions_full)
            depths_for_envelope = model_depths
        
        # Calculate percentiles
        envelope = {'depths': depths_for_envelope}
        
        for p in percentiles:
            envelope[f'd18O_p{p}'] = np.percentile(d18O_array, p, axis=0)
            envelope[f'D17O_p{p}'] = np.percentile(D17O_array, p, axis=0)
        
        # Add convenient names
        envelope['d18O_lower'] = envelope['d18O_p2.5']
        envelope['d18O_median'] = envelope['d18O_p50']
        envelope['d18O_upper'] = envelope['d18O_p97.5']
        envelope['D17O_lower'] = envelope['D17O_p2.5']
        envelope['D17O_median'] = envelope['D17O_p50']
        envelope['D17O_upper'] = envelope['D17O_p97.5']
        
        print(f"  Envelope created from {len(d18O_array)} model evaluations")
        return envelope
    
    def calculate_comprehensive_statistics(self, stored_outputs):
        """
        Calculate comprehensive statistics from all stored model outputs
        
        Args:
            stored_outputs: List of stored model results
            
        Returns:
            Dictionary with comprehensive statistical analysis
        """
        if not stored_outputs:
            return {'chi_squared_components': {}, 'residual_statistics': {}}
        
        print(f"  Computing comprehensive statistics from {len(stored_outputs)} samples")
        
        # Extract data
        chi2_d18O = []
        chi2_D17O = []
        chi2_total = []
        residuals_d18O_all = []
        residuals_D17O_all = []
        log_likelihoods = []
        
        for output in stored_outputs:
            if 'model_results' in output:
                results = output['model_results']
                chi2_d18O.append(results['chi2_d18O'])
                chi2_D17O.append(results['chi2_D17O'])
                chi2_total.append(results['chi2_total'])
                residuals_d18O_all.append(results['residuals_d18O'])
                residuals_D17O_all.append(results['residuals_D17O'])
                log_likelihoods.append(results['log_likelihood'])
        
        # Convert to arrays
        chi2_d18O = np.array(chi2_d18O)
        chi2_D17O = np.array(chi2_D17O) 
        chi2_total = np.array(chi2_total)
        residuals_d18O_all = np.array(residuals_d18O_all)
        residuals_D17O_all = np.array(residuals_D17O_all)
        log_likelihoods = np.array(log_likelihoods)
        
        # Chi-squared statistics
        chi_squared_components = {
            'd18O': {
                'values': chi2_d18O,
                'mean': np.mean(chi2_d18O),
                'std': np.std(chi2_d18O),
                'percentiles': {
                    '2.5': np.percentile(chi2_d18O, 2.5),
                    '50': np.percentile(chi2_d18O, 50),
                    '97.5': np.percentile(chi2_d18O, 97.5)
                }
            },
            'D17O': {
                'values': chi2_D17O,
                'mean': np.mean(chi2_D17O),
                'std': np.std(chi2_D17O),
                'percentiles': {
                    '2.5': np.percentile(chi2_D17O, 2.5),
                    '50': np.percentile(chi2_D17O, 50),
                    '97.5': np.percentile(chi2_D17O, 97.5)
                }
            },
            'total': {
                'values': chi2_total,
                'mean': np.mean(chi2_total),
                'std': np.std(chi2_total),
                'percentiles': {
                    '2.5': np.percentile(chi2_total, 2.5),
                    '50': np.percentile(chi2_total, 50),
                    '97.5': np.percentile(chi2_total, 97.5)
                }
            }
        }
        
        # Residual statistics by depth
        n_depths = residuals_d18O_all.shape[1]
        residual_statistics = {
            'd18O_by_depth': {},
            'D17O_by_depth': {},
            'overall': {}
        }
        
        for depth_idx in range(n_depths):
            # d18O residuals at this depth
            d18O_resid_depth = residuals_d18O_all[:, depth_idx]
            residual_statistics['d18O_by_depth'][depth_idx] = {
                'mean': np.mean(d18O_resid_depth),
                'std': np.std(d18O_resid_depth),
                'rmse': np.sqrt(np.mean(d18O_resid_depth**2)),
                'percentiles': {
                    '2.5': np.percentile(d18O_resid_depth, 2.5),
                    '50': np.percentile(d18O_resid_depth, 50),
                    '97.5': np.percentile(d18O_resid_depth, 97.5)
                }
            }
            
            # D17O residuals at this depth
            D17O_resid_depth = residuals_D17O_all[:, depth_idx]
            residual_statistics['D17O_by_depth'][depth_idx] = {
                'mean': np.mean(D17O_resid_depth),
                'std': np.std(D17O_resid_depth),
                'rmse': np.sqrt(np.mean(D17O_resid_depth**2)),
                'percentiles': {
                    '2.5': np.percentile(D17O_resid_depth, 2.5),
                    '50': np.percentile(D17O_resid_depth, 50),
                    '97.5': np.percentile(D17O_resid_depth, 97.5)
                }
            }
        
        # Overall statistics
        residual_statistics['overall'] = {
            'log_likelihood': {
                'values': log_likelihoods,
                'mean': np.mean(log_likelihoods),
                'std': np.std(log_likelihoods),
                'max': np.max(log_likelihoods),
                'min': np.min(log_likelihoods)
            },
            'n_samples': len(stored_outputs),
            'effective_degrees_freedom': len(self.target_data) * 2 - len(self.active_params)
        }
        
        return {
            'chi_squared_components': chi_squared_components,
            'residual_statistics': residual_statistics
        }
    
    def _print_results_summary(self, results: MCMCResults):
        """Print comprehensive summary of MCMC results with automatic analysis"""
        print("\n" + "="*80)
        print("COMPREHENSIVE MCMC RESULTS SUMMARY")
        print("="*80)
        
        # Basic run info
        print(f"MCMC Run Information:")
        print(f"  Chains: {results.n_chains} parallel chains")
        print(f"  Samples: {results.n_warmup} warmup + {results.n_samples} production per chain")
        print(f"  Parameters fitted: {len(results.best_params)} ({', '.join(self.active_params)})")
        print(f"  Model evaluations stored: {len(results.model_outputs)}")
        print(f"  Runtime: {results.runtime_seconds:.1f} seconds")
        print(f"  Efficiency: {len(results.model_outputs)/results.runtime_seconds:.2f} models/sec")
        
        # Convergence analysis
        print(f"\nCONVERGENCE DIAGNOSTICS:")
        max_rhat = results.convergence_diagnostics['max_r_hat']
        converged = results.convergence_diagnostics['converged']
        print(f"  Status: {'✓ CONVERGED' if converged else '✗ NOT CONVERGED'}")
        print(f"  Max R-hat: {max_rhat:.4f} (target < 1.02)")
        
        print(f"  R-hat by parameter:")
        for param, rhat in results.convergence_diagnostics['r_hat'].items():
            status = "✓" if rhat < 1.02 else "⚠"
            print(f"    {param:20s}: {rhat:6.4f} {status}")
        
        # Acceptance rate analysis
        print(f"\nACCEPTANCE RATE ANALYSIS:")
        rates = list(results.acceptance_rates.values())
        mean_rate = np.mean(rates)
        print(f"  Mean: {mean_rate:.2%} (target: 20-60%)")
        print(f"  Individual chains:")
        for chain_id, rate in results.acceptance_rates.items():
            status = "✓" if 0.15 <= rate <= 0.7 else "⚠"
            print(f"    Chain {chain_id}: {rate:6.2%} {status}")
        
        # Parameter uncertainty analysis
        print(f"\nPARAMETER ESTIMATES (MAP ± 95% CI):")
        print(f"{'Parameter':<20} {'MAP':<10} {'95% CI':<20} {'Width':<8} {'ESS':<6}")
        print("-" * 70)
        for param in self.active_params:
            map_val = results.best_params[param]
            low, high = results.param_intervals[param]
            width = high - low
            ess = results.effective_sample_sizes.get(param, 0)
            print(f"{param:<20} {map_val:<10.4f} [{low:8.4f}, {high:8.4f}] {width:<8.4f} {ess:<6.0f}")
        
        # Chi-squared analysis
        if results.chi_squared_components:
            print(f"\nFIT QUALITY ANALYSIS:")
            chi2_total = results.chi_squared_components['total']
            dof = results.residual_statistics['overall']['effective_degrees_freedom']
            reduced_chi2 = chi2_total['mean'] / dof
            
            print(f"  Total χ²: {chi2_total['mean']:.2f} ± {chi2_total['std']:.2f}")
            print(f"  Degrees of freedom: {dof}")
            print(f"  Reduced χ² (χ²/dof): {reduced_chi2:.3f}")
            
            if reduced_chi2 < 0.5:
                print("  → Model may be overfitting or uncertainties overestimated")
            elif reduced_chi2 > 3.0:
                print("  → Poor model fit or uncertainties underestimated")
            else:
                print("  → Reasonable model fit quality")
            
            print(f"  Component breakdown:")
            for comp in ['d18O', 'D17O']:
                if comp in results.chi_squared_components:
                    stats = results.chi_squared_components[comp]
                    contrib = stats['mean'] / chi2_total['mean'] * 100
                    print(f"    {comp:5s}: {stats['mean']:8.2f} ± {stats['std']:6.2f} ({contrib:4.1f}%)")
        
        # Overall quality assessment
        print(f"\nOVERALL ASSESSMENT:")
        quality_issues = []
        if not converged:
            quality_issues.append("Not converged")
        min_ess = min(results.effective_sample_sizes.values()) if results.effective_sample_sizes else 0
        if min_ess < 100:
            quality_issues.append(f"Low ESS ({min_ess:.0f})")
        if not (0.15 <= mean_rate <= 0.7):
            quality_issues.append(f"Suboptimal acceptance ({mean_rate:.2%})")
        if len(results.model_outputs) < 10:
            quality_issues.append("Few stored models")
        
        if not quality_issues:
            print("  ✓ High-quality results suitable for analysis")
        else:
            print(f"  ⚠ Issues to consider: {', '.join(quality_issues)}")
        
        print("="*80)


def run_single_chain(chain_id: int, 
                     initial_params: np.ndarray,
                     base_config_dict: Dict,
                     target_data_dict: Dict,
                     target_data_file: str,
                     active_params: List[str],
                     bounds: List[Tuple[float, float]],
                     param_mapping: Dict[str, str],
                     fitting_config: ParameterFittingConfig,
                     n_warmup: int,
                     n_samples: int,
                     thin: int,
                     prior_type: str,
                     prior_params: Optional[Dict],
                     cache_size: int,
                     check_convergence_every: int = 500,
                     r_hat_threshold: float = 1.01,
                     min_ess: int = 100,
                     auto_stop: bool = True,
                     shared_chains_dict: Optional[Dict] = None,
                     chain_lock: Optional[Any] = None) -> Dict:
    """
    Run a single MCMC chain (for parallel execution)
    
    This function is designed to be pickleable for multiprocessing.
    """
    # Reconstruct objects from dictionaries
    base_config = ModelConfiguration.from_dict(base_config_dict)
    target_data = pd.DataFrame(target_data_dict)
    
    # Initialize cache for this process
    cache = ModelCache(max_size=cache_size)
    
    # Set random seed based on chain ID
    np.random.seed(42 + chain_id)
    
    # Initialize chain storage
    total_samples = n_warmup + n_samples
    chain = np.zeros((total_samples, len(active_params)))
    log_likelihoods = np.zeros(total_samples)
    
    # Storage for complete model outputs (only for production samples)
    stored_model_outputs = []
    stored_chi_squared = []
    
    # Initialize with starting point
    current_params = initial_params.copy()
    current_log_post = calculate_log_posterior_standalone(
        current_params, base_config, target_data, active_params, 
        bounds, param_mapping, fitting_config, prior_type, prior_params, cache
    )
    
    # Initialize proposal covariance (diagonal based on parameter ranges)
    ranges = np.array([b[1] - b[0] for b in bounds])
    proposal_cov = np.diag((0.05 * ranges) ** 2)
    scale_factor = 2.38 / np.sqrt(len(active_params))
    
    # Adaptive proposal tracking
    adaptation_interval = 100
    accepted_warmup = []
    
    # Acceptance tracking
    n_accepted = 0
    converged = False
    actual_samples = total_samples
    
    print(f"  Chain {chain_id}: Starting MCMC sampling...")
    
    for i in range(total_samples):
        # Propose new parameters
        proposal = np.random.multivariate_normal(current_params, scale_factor**2 * proposal_cov)
        
        # Calculate log posterior
        proposal_log_post = calculate_log_posterior_standalone(
            proposal, base_config, target_data, active_params,
            bounds, param_mapping, fitting_config, prior_type, prior_params, cache
        )
        
        # Metropolis-Hastings acceptance
        log_alpha = proposal_log_post - current_log_post
        
        accepted = False
        if np.log(np.random.random()) < log_alpha:
            # Accept
            current_params = proposal
            current_log_post = proposal_log_post
            n_accepted += 1
            accepted = True
            
            if i < n_warmup:
                accepted_warmup.append(proposal.copy())
        
        # Store sample
        chain[i] = current_params
        log_likelihoods[i] = current_log_post
        
        # Store detailed model output during production phase
        if i >= n_warmup and (accepted or len(stored_model_outputs) == 0):
            # Store model results for accepted samples or first sample
            try:
                detailed_results = get_detailed_model_results(
                    current_params, base_config, target_data, active_params,
                    bounds, param_mapping, fitting_config
                )
                stored_model_outputs.append({
                    'iteration': i,
                    'params': current_params.copy(),
                    'log_posterior': current_log_post,
                    'accepted': accepted,
                    'model_results': detailed_results
                })
            except Exception as e:
                # If detailed results fail, continue with basic sampling
                print(f"    Warning: Failed to store detailed results for chain {chain_id}, iteration {i}: {e}")
                pass
        
        # Adapt proposal during warmup
        if i < n_warmup and i > 0 and i % adaptation_interval == 0 and len(accepted_warmup) > 10:
            # Update proposal covariance based on accepted samples
            accepted_array = np.array(accepted_warmup)
            emp_cov = np.cov(accepted_array.T)
            # Regularize to prevent singular covariance
            proposal_cov = 0.9 * emp_cov + 0.1 * proposal_cov
            
            # Adjust scale factor to target acceptance rate
            current_acceptance = len(accepted_warmup) / (i + 1)
            if current_acceptance > 0.3:
                scale_factor *= 1.1
            elif current_acceptance < 0.15:
                scale_factor *= 0.9
        
        # Progress update and convergence check
        if (i + 1) % 500 == 0:
            phase = "warmup" if i < n_warmup else "sampling"
            acceptance_rate = n_accepted / (i + 1)
            print(f"    Chain {chain_id} - {phase}: {i+1}/{total_samples} "
                  f"(acceptance: {acceptance_rate:.2%})")
            
            # Check convergence during sampling phase
            if auto_stop and i >= n_warmup and (i - n_warmup) >= check_convergence_every:
                # Share current chain state for convergence checking
                if shared_chains_dict is not None and chain_lock is not None:
                    with chain_lock:
                        shared_chains_dict[chain_id] = chain[:i+1].copy()
                        
                        # Check if all chains have enough samples
                        if all(cid in shared_chains_dict for cid in range(len(bounds))):
                            # Calculate convergence metrics
                            all_chains = [shared_chains_dict[cid][n_warmup:] 
                                        for cid in sorted(shared_chains_dict.keys())]
                            
                            if all(len(c) >= check_convergence_every for c in all_chains):
                                # Calculate R-hat for each parameter
                                converged_params = []
                                for param_idx in range(len(active_params)):
                                    param_chains = np.array([c[:, param_idx] for c in all_chains])
                                    r_hat = calculate_rhat_for_param(param_chains)
                                    converged_params.append(r_hat < r_hat_threshold)
                                
                                if all(converged_params):
                                    converged = True
                                    actual_samples = i + 1
                                    print(f"    Chain {chain_id}: Convergence achieved at iteration {i+1}")
                                    break
    
    # Return only production samples (after warmup)
    production_chain = chain[n_warmup::thin]
    production_ll = log_likelihoods[n_warmup::thin]
    acceptance_rate = n_accepted / total_samples
    
    cache_stats = cache.get_stats()
    print(f"  Chain {chain_id}: Complete (cache hit rate: {cache_stats['hit_rate']:.2%})")
    
    return {
        'chain_id': chain_id,
        'chain': production_chain,
        'log_likelihoods': production_ll,
        'acceptance_rate': acceptance_rate,
        'cache_stats': cache_stats,
        'stored_model_outputs': stored_model_outputs  # Complete model results
    }


def get_detailed_model_results(params, base_config, target_data, active_params,
                              bounds, param_mapping, fitting_config):
    """
    Get complete model results for a parameter set, including all outputs
    
    Returns:
        Dict with complete model results, interpolated values, residuals, etc.
    """
    # Update configuration
    config_dict = base_config.to_dict()
    new_config = ModelConfiguration.from_dict(config_dict)
    
    for i, param_name in enumerate(active_params):
        config_path = param_mapping[param_name]
        parts = config_path.split('.')
        obj = new_config
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], params[i])
    
    # Run model
    model = SoilEvaporationModel(new_config)
    full_results = model.run_simulation()
    
    # Get time index for comparison
    if fitting_config.target_day is not None:
        time_idx = np.argmin(np.abs(full_results['times_days'] - fitting_config.target_day))
    else:
        time_idx = -1
    
    # Extract data for target comparison
    model_depths = full_results['depth_nodes']
    model_d18O = full_results['d18O'][time_idx, :]
    model_D17O = full_results['delta_prime'][time_idx, :]
    
    # Interpolate to target depths
    target_depths = target_data['depth'].values
    interp_d18O = interpolate_model_to_target_depths(
        model_depths, model_d18O, target_depths
    )
    interp_D17O = interpolate_model_to_target_depths(
        model_depths, model_D17O, target_depths
    )
    
    # Calculate residuals and chi-squared components
    target_d18O = target_data['d18O'].values
    target_D17O = target_data['D17O'].values
    d18O_unc = target_data['d18O_uncertainty'].values
    D17O_unc = target_data['D17O_uncertainty'].values
    
    residuals_d18O = interp_d18O - target_d18O
    residuals_D17O = interp_D17O - target_D17O
    
    chi2_d18O = np.sum(residuals_d18O**2 / d18O_unc**2)
    chi2_D17O = np.sum(residuals_D17O**2 / D17O_unc**2)
    
    return {
        'full_model_results': full_results,
        'target_time_idx': time_idx,
        'model_depths': model_depths,
        'model_d18O_profile': model_d18O,
        'model_D17O_profile': model_D17O,
        'target_depths': target_depths,
        'interpolated_d18O': interp_d18O,
        'interpolated_D17O': interp_D17O,
        'residuals_d18O': residuals_d18O,
        'residuals_D17O': residuals_D17O,
        'chi2_d18O': chi2_d18O,
        'chi2_D17O': chi2_D17O,
        'chi2_total': chi2_d18O + chi2_D17O,
        'log_likelihood': -0.5 * (chi2_d18O + chi2_D17O)
    }


def calculate_rhat_for_param(param_chains: np.ndarray) -> float:
    """
    Calculate Gelman-Rubin R-hat statistic for a single parameter
    
    Args:
        param_chains: Array of shape (n_chains, n_samples)
        
    Returns:
        R-hat value
    """
    n_chains, n_samples = param_chains.shape
    
    if n_samples < 2:
        return np.inf
    
    # Between-chain variance
    chain_means = np.mean(param_chains, axis=1)
    B = n_samples * np.var(chain_means, ddof=1)
    
    # Within-chain variance
    chain_vars = np.var(param_chains, axis=1, ddof=1)
    W = np.mean(chain_vars)
    
    if W == 0:
        return np.inf
    
    # Posterior variance estimate
    var_plus = ((n_samples - 1) / n_samples) * W + (1 / n_samples) * B
    
    # R-hat
    return np.sqrt(var_plus / W)


def calculate_log_posterior_standalone(params, base_config, target_data, active_params,
                                      bounds, param_mapping, fitting_config, 
                                      prior_type, prior_params, cache):
    """
    Standalone log posterior calculation for parallel execution
    """
    # Check bounds
    for i, (low, high) in enumerate(bounds):
        if params[i] < low or params[i] > high:
            return -np.inf
    
    # Calculate prior
    log_prior = 0.0
    if prior_type == 'gaussian' and prior_params:
        for i, param_name in enumerate(active_params):
            if param_name in prior_params:
                prior_info = prior_params[param_name]
                log_prior += stats.norm.logpdf(
                    params[i], 
                    loc=prior_info['mean'], 
                    scale=prior_info['std']
                )
    
    # Calculate likelihood
    try:
        # Check cache
        if cache:
            cache_key = hashlib.md5(np.round(params, 8).tobytes()).hexdigest()
            cached = cache.get(params)
            if cached:
                return log_prior + cached['log_likelihood']
        
        # Update configuration
        config_dict = base_config.to_dict()
        new_config = ModelConfiguration.from_dict(config_dict)
        
        for i, param_name in enumerate(active_params):
            config_path = param_mapping[param_name]
            parts = config_path.split('.')
            obj = new_config
            for part in parts[:-1]:
                obj = getattr(obj, part)
            setattr(obj, parts[-1], params[i])
        
        # Run model
        model = SoilEvaporationModel(new_config)
        results = model.run_simulation()
        
        # Get time index
        if fitting_config.target_day is not None:
            time_idx = np.argmin(np.abs(results['times_days'] - fitting_config.target_day))
        else:
            time_idx = -1
        
        # Interpolate to target depths
        model_depths = results['depth_nodes']
        model_d18O = results['d18O'][time_idx, :]
        model_D17O = results['delta_prime'][time_idx, :]
        
        target_depths = target_data['depth'].values
        interp_d18O = interpolate_model_to_target_depths(
            model_depths, model_d18O, target_depths
        )
        interp_D17O = interpolate_model_to_target_depths(
            model_depths, model_D17O, target_depths
        )
        
        # Chi-squared
        d18O_unc = target_data['d18O_uncertainty'].values
        D17O_unc = target_data['D17O_uncertainty'].values
        
        chi2_d18O = np.sum((interp_d18O - target_data['d18O'].values)**2 / d18O_unc**2)
        chi2_D17O = np.sum((interp_D17O - target_data['D17O'].values)**2 / D17O_unc**2)
        
        log_likelihood = -0.5 * (chi2_d18O + chi2_D17O)
        
        # Cache result
        if cache:
            cache.set(params, {
                'log_likelihood': log_likelihood,
                'model_d18O': interp_d18O,
                'model_D17O': interp_D17O
            })
        
        return log_prior + log_likelihood
        
    except Exception:
        return -1e10