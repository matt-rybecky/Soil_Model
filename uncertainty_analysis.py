"""
Uncertainty Analysis for Parameter Fitting
==========================================

Comprehensive uncertainty quantification using Latin Hypercube Sampling,
sensitivity analysis, and confidence interval estimation.

Author: Parameter Fitting Implementation for Soil Evaporation Research
"""

import numpy as np
from typing import Dict, List, Any, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import warnings

from scipy.stats import qmc, pearsonr
import pandas as pd

from parameter_fitting import evaluate_model_parallel
from fitting_utils import calculate_residual_statistics

class UncertaintyAnalyzer:
    """
    Uncertainty analysis using Latin Hypercube Sampling and sensitivity analysis
    """
    
    def __init__(self, parameter_fitter, best_params: np.ndarray, config):
        """
        Initialize uncertainty analyzer
        
        Args:
            parameter_fitter: SoilParameterFitter instance
            best_params: Best-fit parameter values
            config: ParameterFittingConfig instance
        """
        self.fitter = parameter_fitter
        self.best_params = best_params
        self.config = config
        self.active_params = parameter_fitter.active_params
        self.bounds = parameter_fitter.bounds
        
        print(f"✓ Uncertainty analyzer initialized")
        print(f"  Method: {config.uncertainty_method}")
        print(f"  Samples: {config.uncertainty_samples}")
        print(f"  Confidence level: {config.confidence_level}")
    
    def run_analysis(self) -> Dict[str, Any]:
        """
        Run complete uncertainty analysis
        """
        print(f"\nRunning uncertainty analysis with {self.config.uncertainty_samples} samples...")
        
        # Generate parameter samples using Latin Hypercube Sampling
        param_samples = self._generate_parameter_samples()
        
        # Evaluate model for all parameter combinations (parallel)
        model_results = self._evaluate_models_parallel(param_samples)
        
        # Process results for uncertainty quantification
        uncertainty_results = self._process_uncertainty_results(model_results)
        
        return uncertainty_results
    
    def _generate_parameter_samples(self) -> np.ndarray:
        """
        Generate parameter samples using Latin Hypercube Sampling
        """
        n_params = len(self.active_params)
        n_samples = self.config.uncertainty_samples
        
        print(f"  Generating {n_samples} parameter combinations...")
        
        if self.config.uncertainty_method == "latin_hypercube":
            # Latin Hypercube Sampling for efficient parameter space coverage
            sampler = qmc.LatinHypercube(d=n_params, seed=42)
            unit_samples = sampler.random(n=n_samples)
            
            # Scale to parameter bounds
            bounds_array = np.array(self.bounds)
            param_samples = qmc.scale(
                unit_samples, 
                bounds_array[:, 0], 
                bounds_array[:, 1]
            )
            
        elif self.config.uncertainty_method == "monte_carlo":
            # Simple Monte Carlo sampling
            bounds_array = np.array(self.bounds)
            param_samples = np.random.uniform(
                bounds_array[:, 0], 
                bounds_array[:, 1], 
                size=(n_samples, n_params)
            )
            
        elif self.config.uncertainty_method == "gaussian_around_best":
            # Gaussian sampling around best-fit parameters
            # Use 10% of parameter range as standard deviation
            bounds_array = np.array(self.bounds)
            param_ranges = bounds_array[:, 1] - bounds_array[:, 0]
            std_devs = 0.1 * param_ranges
            
            param_samples = []
            for _ in range(n_samples):
                sample = np.random.normal(self.best_params, std_devs)
                # Clip to bounds
                sample = np.clip(sample, bounds_array[:, 0], bounds_array[:, 1])
                param_samples.append(sample)
            
            param_samples = np.array(param_samples)
            
        else:
            raise ValueError(f"Unknown uncertainty method: {self.config.uncertainty_method}")
        
        print(f"  ✓ Generated {n_samples} parameter combinations using {self.config.uncertainty_method}")
        return param_samples
    
    def _evaluate_models_parallel(self, param_samples: np.ndarray) -> List[Dict]:
        """
        Evaluate model for all parameter combinations using parallel processing
        """
        n_samples = len(param_samples)
        
        # Prepare arguments for parallel processing
        # Convert target data to dict for serialization
        target_data_dict = {
            'depth': self.fitter.target_data['depth'].values,
            'd18O': self.fitter.target_data['d18O'].values,
            'D17O': self.fitter.target_data['D17O'].values
        }
        
        args_list = []
        for params in param_samples:
            args = (
                params,
                self.fitter.base_config.to_dict(),  # Serialize config
                self.fitter.active_params,
                self.fitter.param_mapping,
                target_data_dict,
                self.config.target_day
            )
            args_list.append(args)
        
        results = []
        start_time = time.time()
        
        print(f"  Evaluating {n_samples} parameter combinations using {self.config.n_workers} workers...")
        
        # Parallel evaluation
        with ProcessPoolExecutor(max_workers=self.config.n_workers) as executor:
            # Submit all tasks
            future_to_idx = {
                executor.submit(evaluate_model_parallel, args): i 
                for i, args in enumerate(args_list)
            }
            
            # Collect results as they complete
            completed_count = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()
                    result['sample_index'] = idx
                    results.append(result)
                    
                    completed_count += 1
                    
                    # Progress update
                    if completed_count % 50 == 0 or completed_count == n_samples:
                        elapsed = time.time() - start_time
                        if completed_count < n_samples:
                            remaining = (n_samples - completed_count) * elapsed / completed_count
                            print(f"    {completed_count}/{n_samples} completed "
                                  f"(~{remaining:.0f}s remaining)")
                        else:
                            print(f"    {completed_count}/{n_samples} completed in {elapsed:.1f}s")
                        
                except Exception as e:
                    print(f"    Sample {idx} failed: {e}")
                    results.append({
                        'sample_index': idx,
                        'success': False,
                        'error': str(e)
                    })
                    completed_count += 1
        
        elapsed_time = time.time() - start_time
        successful = sum(1 for r in results if r['success'])
        print(f"  ✓ Completed {successful}/{n_samples} model evaluations in {elapsed_time:.1f}s")
        
        return results
    
    def _process_uncertainty_results(self, model_results: List[Dict]) -> Dict[str, Any]:
        """
        Process uncertainty analysis results to extract statistics
        """
        # Filter successful results
        successful_results = [r for r in model_results if r['success']]
        n_successful = len(successful_results)
        
        if n_successful < 0.3 * self.config.uncertainty_samples:
            warnings.warn(f"Only {n_successful}/{self.config.uncertainty_samples} "
                         f"({n_successful/self.config.uncertainty_samples*100:.1f}%) "
                         f"model evaluations succeeded")
        
        if n_successful < 10:
            raise RuntimeError(f"Too few successful evaluations ({n_successful}) for reliable uncertainty analysis")
        
        print(f"  Processing {n_successful} successful evaluations...")
        
        # Extract parameter values and predictions
        param_matrix = np.array([r['params'] for r in successful_results])
        d18O_predictions = np.array([r['d18O'] for r in successful_results])
        D17O_predictions = np.array([r['D17O'] for r in successful_results])
        
        # Calculate parameter uncertainties (confidence intervals)
        confidence_level = self.config.confidence_level
        alpha = 1 - confidence_level
        lower_percentile = 100 * alpha / 2
        upper_percentile = 100 * (1 - alpha / 2)
        
        param_uncertainties = {}
        for i, param_name in enumerate(self.active_params):
            param_values = param_matrix[:, i]
            lower = np.percentile(param_values, lower_percentile)
            upper = np.percentile(param_values, upper_percentile)
            param_uncertainties[param_name] = (lower, upper)
        
        # Calculate prediction uncertainty bands
        d18O_lower = np.percentile(d18O_predictions, lower_percentile, axis=0)
        d18O_upper = np.percentile(d18O_predictions, upper_percentile, axis=0)
        D17O_lower = np.percentile(D17O_predictions, lower_percentile, axis=0)
        D17O_upper = np.percentile(D17O_predictions, upper_percentile, axis=0)
        
        prediction_bands = {
            'd18O_lower': d18O_lower,
            'd18O_upper': d18O_upper,
            'D17O_lower': D17O_lower,
            'D17O_upper': D17O_upper,
            'd18O_median': np.median(d18O_predictions, axis=0),
            'D17O_median': np.median(D17O_predictions, axis=0),
            'd18O_mean': np.mean(d18O_predictions, axis=0),
            'D17O_mean': np.mean(D17O_predictions, axis=0),
            'd18O_std': np.std(d18O_predictions, axis=0),
            'D17O_std': np.std(D17O_predictions, axis=0)
        }
        
        # Calculate parameter correlation matrix
        correlation_matrix = np.corrcoef(param_matrix.T)
        
        # Calculate sensitivity indices
        sensitivity_indices = self._calculate_sensitivity_indices(
            param_matrix, d18O_predictions, D17O_predictions
        )
        
        # Calculate parameter statistics
        param_statistics = self._calculate_parameter_statistics(param_matrix)
        
        # Create summary statistics
        summary_stats = self._create_summary_statistics(
            param_matrix, d18O_predictions, D17O_predictions
        )
        
        print(f"  ✓ Uncertainty analysis complete")
        self._print_uncertainty_summary(param_uncertainties, sensitivity_indices)
        
        return {
            'param_uncertainties': param_uncertainties,
            'prediction_bands': prediction_bands,
            'correlation_matrix': correlation_matrix,
            'sensitivity_indices': sensitivity_indices,
            'param_statistics': param_statistics,
            'summary_statistics': summary_stats,
            'n_successful_samples': n_successful,
            'param_samples': param_matrix,
            'd18O_predictions': d18O_predictions,
            'D17O_predictions': D17O_predictions
        }
    
    def _calculate_sensitivity_indices(self, param_matrix: np.ndarray,
                                     d18O_predictions: np.ndarray,
                                     D17O_predictions: np.ndarray) -> Dict[str, float]:
        """
        Calculate parameter sensitivity indices using correlation analysis
        """
        # Calculate combined residuals for each model run
        target_d18O = self.fitter.target_data['d18O'].values
        target_D17O = self.fitter.target_data['D17O'].values
        
        combined_residuals = []
        for i in range(len(param_matrix)):
            d18O_residual = np.sum((d18O_predictions[i] - target_d18O)**2)
            D17O_residual = np.sum((D17O_predictions[i] - target_D17O)**2)
            combined_residual = d18O_residual + D17O_residual
            combined_residuals.append(combined_residual)
        
        combined_residuals = np.array(combined_residuals)
        
        # Calculate correlation between each parameter and combined residuals
        sensitivity_indices = {}
        for i, param_name in enumerate(self.active_params):
            param_values = param_matrix[:, i]
            
            # Calculate correlation
            try:
                correlation, p_value = pearsonr(param_values, combined_residuals)
                # Use absolute correlation as sensitivity measure
                sensitivity_indices[param_name] = abs(correlation)
            except:
                # Fallback if correlation calculation fails
                sensitivity_indices[param_name] = 0.0
        
        return sensitivity_indices
    
    def _calculate_parameter_statistics(self, param_matrix: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Calculate comprehensive parameter statistics
        """
        param_stats = {}
        
        for i, param_name in enumerate(self.active_params):
            param_values = param_matrix[:, i]
            
            param_stats[param_name] = {
                'mean': np.mean(param_values),
                'median': np.median(param_values),
                'std': np.std(param_values),
                'min': np.min(param_values),
                'max': np.max(param_values),
                'q25': np.percentile(param_values, 25),
                'q75': np.percentile(param_values, 75),
                'skewness': self._calculate_skewness(param_values),
                'kurtosis': self._calculate_kurtosis(param_values)
            }
        
        return param_stats
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of data"""
        try:
            from scipy.stats import skew
            return float(skew(data))
        except:
            # Manual calculation if scipy.stats.skew not available
            mean = np.mean(data)
            std = np.std(data)
            if std == 0:
                return 0.0
            return np.mean(((data - mean) / std)**3)
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of data"""
        try:
            from scipy.stats import kurtosis
            return float(kurtosis(data))
        except:
            # Manual calculation if scipy.stats.kurtosis not available
            mean = np.mean(data)
            std = np.std(data)
            if std == 0:
                return 0.0
            return np.mean(((data - mean) / std)**4) - 3
    
    def _create_summary_statistics(self, param_matrix: np.ndarray,
                                 d18O_predictions: np.ndarray,
                                 D17O_predictions: np.ndarray) -> Dict[str, Any]:
        """
        Create comprehensive summary statistics
        """
        # Target data
        target_d18O = self.fitter.target_data['d18O'].values
        target_D17O = self.fitter.target_data['D17O'].values
        
        # Calculate prediction statistics
        d18O_mean = np.mean(d18O_predictions, axis=0)
        D17O_mean = np.mean(D17O_predictions, axis=0)
        
        # Overall residual statistics
        d18O_residuals_mean = d18O_mean - target_d18O
        D17O_residuals_mean = D17O_mean - target_D17O
        
        d18O_stats = calculate_residual_statistics(d18O_residuals_mean)
        D17O_stats = calculate_residual_statistics(D17O_residuals_mean)
        
        # Prediction variance
        d18O_variance = np.var(d18O_predictions, axis=0)
        D17O_variance = np.var(D17O_predictions, axis=0)
        
        return {
            'prediction_statistics': {
                'd18O': d18O_stats,
                'D17O': D17O_stats
            },
            'prediction_variance': {
                'd18O_mean_variance': np.mean(d18O_variance),
                'D17O_mean_variance': np.mean(D17O_variance),
                'd18O_max_variance': np.max(d18O_variance),
                'D17O_max_variance': np.max(D17O_variance)
            },
            'parameter_ranges': {
                param: {
                    'range': self.bounds[i][1] - self.bounds[i][0],
                    'relative_uncertainty': (param_matrix[:, i].max() - param_matrix[:, i].min()) / (self.bounds[i][1] - self.bounds[i][0])
                }
                for i, param in enumerate(self.active_params)
            }
        }
    
    def _print_uncertainty_summary(self, param_uncertainties: Dict[str, Tuple[float, float]],
                                  sensitivity_indices: Dict[str, float]):
        """
        Print summary of uncertainty analysis results
        """
        print(f"\n  Parameter Uncertainties ({self.config.confidence_level*100:.0f}% Confidence Intervals):")
        print("  " + "-" * 70)
        print("    Parameter             Best Value    Min (95% CI)  Max (95% CI)  Range ±%")
        print("  " + "-" * 70)
        
        for param, (lower, upper) in param_uncertainties.items():
            best_val = self.best_params[self.active_params.index(param)]
            relative_uncertainty = (upper - lower) / (2 * abs(best_val)) * 100 if best_val != 0 else np.inf
            print(f"    {param:20s}: {best_val:10.4g}    {lower:10.4g}    {upper:10.4g}    ±{relative_uncertainty:5.1f}%")
        
        print(f"\n  Parameter Sensitivity Ranking:")
        print("  " + "-" * 40)
        
        # Sort by sensitivity (highest first)
        sorted_sensitivity = sorted(
            sensitivity_indices.items(),
            key=lambda x: x[1], reverse=True
        )
        
        for param, sensitivity in sorted_sensitivity:
            print(f"    {param:20s}: {sensitivity:8.4f}")
    
    def create_uncertainty_plots(self) -> List[Any]:
        """
        Create comprehensive uncertainty analysis plots
        """
        import matplotlib.pyplot as plt
        
        if not hasattr(self, 'param_samples') or not hasattr(self, 'd18O_predictions'):
            raise ValueError("No uncertainty results available. Run analysis first.")
        
        figures = []
        
        # 1. Parameter correlation matrix
        if len(self.active_params) > 1:
            fig1 = plt.figure(figsize=(8, 6))
            ax = fig1.add_subplot(111)
            
            corr_matrix = np.corrcoef(self.param_samples.T)
            im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            
            ax.set_xticks(range(len(self.active_params)))
            ax.set_yticks(range(len(self.active_params)))
            ax.set_xticklabels(self.active_params, rotation=45, ha='right')
            ax.set_yticklabels(self.active_params)
            
            # Add correlation values as text
            for i in range(len(self.active_params)):
                for j in range(len(self.active_params)):
                    text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                                  ha="center", va="center", 
                                  color="black" if abs(corr_matrix[i, j]) < 0.5 else "white")
            
            plt.colorbar(im)
            plt.title('Parameter Correlation Matrix')
            plt.tight_layout()
            figures.append(fig1)
        
        # 2. Parameter distributions
        n_params = len(self.active_params)
        n_cols = min(3, n_params)
        n_rows = (n_params + n_cols - 1) // n_cols
        
        if n_params > 0:
            fig2 = plt.figure(figsize=(4*n_cols, 3*n_rows))
            
            for i, param in enumerate(self.active_params):
                ax = fig2.add_subplot(n_rows, n_cols, i+1)
                param_values = self.param_samples[:, i]
                
                ax.hist(param_values, bins=30, alpha=0.7, density=True, color='skyblue', edgecolor='black')
                ax.axvline(self.best_params[i], color='red', linestyle='--', linewidth=2, label='Best Fit')
                ax.set_xlabel(param)
                ax.set_ylabel('Density')
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            figures.append(fig2)
        
        # 3. Prediction uncertainty bands
        fig3 = plt.figure(figsize=(12, 5))
        
        target_depths = self.fitter.target_data['depth'].values
        target_d18O = self.fitter.target_data['d18O'].values
        target_D17O = self.fitter.target_data['D17O'].values
        
        # d18O predictions
        ax1 = fig3.add_subplot(121)
        
        d18O_mean = np.mean(self.d18O_predictions, axis=0)
        d18O_std = np.std(self.d18O_predictions, axis=0)
        d18O_lower = np.percentile(self.d18O_predictions, 2.5, axis=0)
        d18O_upper = np.percentile(self.d18O_predictions, 97.5, axis=0)
        
        ax1.fill_betweenx(target_depths, d18O_lower, d18O_upper, 
                         alpha=0.3, color='blue', label='95% Prediction Band')
        ax1.plot(d18O_mean, target_depths, 'b-', linewidth=2, label='Mean Prediction')
        ax1.plot(target_d18O, target_depths, 'ro-', markersize=6, label='Target Data')
        
        ax1.set_xlabel('δ¹⁸O (‰)')
        ax1.set_ylabel('Depth (cm)')
        ax1.invert_yaxis()
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_title('δ¹⁸O Prediction Uncertainty')
        
        # D17O predictions
        ax2 = fig3.add_subplot(122)
        
        D17O_mean = np.mean(self.D17O_predictions, axis=0)
        D17O_std = np.std(self.D17O_predictions, axis=0)
        D17O_lower = np.percentile(self.D17O_predictions, 2.5, axis=0)
        D17O_upper = np.percentile(self.D17O_predictions, 97.5, axis=0)
        
        ax2.fill_betweenx(target_depths, D17O_lower, D17O_upper, 
                         alpha=0.3, color='green', label='95% Prediction Band')
        ax2.plot(D17O_mean, target_depths, 'g-', linewidth=2, label='Mean Prediction')
        ax2.plot(target_D17O, target_depths, 'ro-', markersize=6, label='Target Data')
        
        ax2.set_xlabel('Δ\'¹⁷O (per meg)')
        ax2.set_ylabel('Depth (cm)')
        ax2.invert_yaxis()
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_title('Δ\'¹⁷O Prediction Uncertainty')
        
        plt.tight_layout()
        figures.append(fig3)
        
        return figures