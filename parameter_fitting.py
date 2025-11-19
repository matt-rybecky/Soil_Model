"""
Soil Model Parameter Fitting with Uncertainty Analysis
=====================================================

Main parameter fitting engine using scipy differential evolution with
parallel processing and uncertainty quantification.

Author: Parameter Fitting Implementation for Soil Evaporation Research
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Callable
from pathlib import Path
import time
import warnings
import threading
import multiprocessing
import os
import uuid
import random

from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt

from config_manager import ModelConfiguration, ParameterFittingConfig, ParameterFittingResults
from soil_model import SoilEvaporationModel
from fitting_utils import (
    load_target_data, interpolate_model_to_target_depths,
    normalize_parameters, denormalize_parameters,
    calculate_residual_statistics, create_parameter_mapping,
    validate_parameter_bounds, calculate_combined_residual,
    validate_model_results, create_fitting_summary
)

class SoilParameterFitter:
    """
    Main parameter fitting class using differential evolution optimization
    """
    
    def __init__(self, base_config: ModelConfiguration, 
                 target_data_file: Path,
                 fitting_config: ParameterFittingConfig = None):
        """
        Initialize parameter fitter
        
        Args:
            base_config: Base model configuration (non-fitted parameters)
            target_data_file: Path to experimental target data CSV
            fitting_config: Parameter fitting configuration
        """
        self.base_config = base_config
        self.fitting_config = fitting_config or ParameterFittingConfig()
        
        # Load and validate target data
        self.target_data = load_target_data(target_data_file)
        self.target_data_file = target_data_file
        
        # Calculate automatic inverse range weights
        self._calculate_inverse_range_weights()
        
        # Setup parameter mapping and bounds
        self.param_mapping = create_parameter_mapping()
        self.active_params = self._get_active_parameters()
        self.bounds = self._get_parameter_bounds()
        
        # Validation
        bounds_dict = {param: bounds for param, bounds in zip(self.active_params, self.bounds)}
        validate_parameter_bounds(bounds_dict)
        
        # Progress tracking
        self.evaluation_count = 0
        self.best_residual = np.inf
        self.progress_callback = None
        self.evaluation_history = []
        
        # Thread/process identification for unique evaluation IDs
        self._setup_thread_identification()
        
        # Convergence tracking
        self.convergence_window = []  # Store recent best residuals
        self.convergence_window_size = 5  # Number of iterations to check
        self.relative_improvement_threshold = 1e-3  # 0.1% improvement threshold
        self.converged = False
        
        # Stop control
        self.stop_requested = False
        
        print(f"✓ Parameter fitter initialized")
        print(f"  Fitting {len(self.active_params)} parameters: {self.active_params}")
        print(f"  Target data: {len(self.target_data)} depth points")
        print(f"  Depth range: {self.target_data['depth'].min():.1f} - {self.target_data['depth'].max():.1f} cm")
    
    def _setup_thread_identification(self):
        """Setup thread/process identification for unique evaluation IDs"""
        # Get current process ID
        self.process_id = os.getpid()
        
        # Get thread ID (this will be unique within each process)
        self.thread_id = threading.get_ident()
        
        # Create a unique session ID for this worker instance
        self.session_id = uuid.uuid4().hex[:8]  # 8-character unique ID
        
        # Initialize random seed based on process and thread for additional uniqueness
        random.seed(self.process_id + self.thread_id + int(time.time() * 1000000) % 1000000)
        
        print(f"  Worker session: {self.session_id} (PID: {self.process_id}, Thread: {self.thread_id})")
    
    def _get_unique_evaluation_id(self) -> str:
        """Generate truly unique evaluation ID using session ID, timestamp, and random component"""
        # Use microsecond timestamp + random number to ensure uniqueness even with rapid evaluations
        timestamp_us = int(time.time() * 1000000) % 1000000  # Last 6 digits of microseconds
        random_component = random.randint(100, 999)  # 3-digit random number
        
        return f"{self.session_id}_{timestamp_us}_{random_component}"
    
    def _calculate_inverse_range_weights(self):
        """Calculate inverse range weights for d18O and D17O targets"""
        # Calculate data ranges
        d18O_range = self.target_data['d18O'].max() - self.target_data['d18O'].min()
        D17O_range = self.target_data['D17O'].max() - self.target_data['D17O'].min()
        
        # Prevent division by zero
        if d18O_range <= 0:
            d18O_range = 1.0
        if D17O_range <= 0:
            D17O_range = 1.0
        
        # Calculate inverse weights (smaller range gets higher weight)
        d18O_weight = 1.0 / d18O_range
        D17O_weight = 1.0 / D17O_range
        
        # Normalize so that weights sum to 2 (to maintain roughly same scale as before)
        total_weight = d18O_weight + D17O_weight
        d18O_weight = 2.0 * d18O_weight / total_weight
        D17O_weight = 2.0 * D17O_weight / total_weight
        
        # Update fitting config with automatic weights
        self.fitting_config.residual_weights = {
            'd18O': d18O_weight,
            'D17O': D17O_weight
        }
        
        print(f"  Automatic inverse range weights:")
        print(f"    d18O range: {d18O_range:.2f} ‰ → weight: {d18O_weight:.3f}")
        print(f"    D17O range: {D17O_range:.1f} per meg → weight: {D17O_weight:.3f}")
    
    def _get_active_parameters(self) -> List[str]:
        """Get list of parameters to be fitted"""
        active = []
        param_flags = {
            'relative_humidity': self.fitting_config.fit_relative_humidity,
            'temperature': self.fitting_config.fit_temperature,
            'wind_speed': self.fitting_config.fit_wind_speed,
            'd18O_rain': self.fitting_config.fit_d18O_rain,
            'D_prime_17O_rain': self.fitting_config.fit_D_prime_17O_rain,
            'd18O_vapor': self.fitting_config.fit_d18O_vapor,
            'D_prime_17O_vapor': self.fitting_config.fit_D_prime_17O_vapor,
            'porosity': self.fitting_config.fit_porosity,
            'tortuosity': self.fitting_config.fit_tortuosity
        }
        
        for param, should_fit in param_flags.items():
            if should_fit:
                active.append(param)
        
        if not active:
            raise ValueError("No parameters selected for fitting")
        
        return active
    
    def _get_parameter_bounds(self) -> List[Tuple[float, float]]:
        """Get bounds for active parameters"""
        bounds_map = {
            'relative_humidity': self.fitting_config.bounds_relative_humidity,
            'temperature': self.fitting_config.bounds_temperature,
            'wind_speed': self.fitting_config.bounds_wind_speed,
            'd18O_rain': self.fitting_config.bounds_d18O_rain,
            'D_prime_17O_rain': self.fitting_config.bounds_D_prime_17O_rain,
            'd18O_vapor': self.fitting_config.bounds_d18O_vapor,
            'D_prime_17O_vapor': self.fitting_config.bounds_D_prime_17O_vapor,
            'porosity': self.fitting_config.bounds_porosity,
            'tortuosity': self.fitting_config.bounds_tortuosity
        }
        
        return [bounds_map[param] for param in self.active_params]
    
    def _update_config_with_parameters(self, params: np.ndarray) -> ModelConfiguration:
        """
        Create new configuration with updated parameter values
        """
        # Create deep copy of base configuration
        config_dict = self.base_config.to_dict()
        new_config = ModelConfiguration.from_dict(config_dict)
        
        # Update with new parameter values
        for i, param_name in enumerate(self.active_params):
            config_path = self.param_mapping[param_name]
            self._set_nested_config_value(new_config, config_path, params[i])
        
        return new_config
    
    def _set_nested_config_value(self, config: ModelConfiguration, 
                                path: str, value: float):
        """Set nested configuration value using dot notation path"""
        parts = path.split('.')
        obj = config
        
        for part in parts[:-1]:
            obj = getattr(obj, part)
        
        setattr(obj, parts[-1], value)
    
    def _objective_function(self, params: np.ndarray) -> float:
        """
        Objective function for optimization (combined d18O + D17O residuals)
        """
        # Check if stop was requested or converged
        if self.stop_requested:
            raise StopIteration("Optimization stopped by user request")
        if self.converged:
            raise StopIteration("Optimization converged based on relative improvement")
            
        try:
            # Update configuration with current parameter values
            config = self._update_config_with_parameters(params)
            
            # Run soil model
            model = SoilEvaporationModel(config)
            results = model.run_simulation()
            
            # Validate model results
            validate_model_results(results)
            
            # Determine which time point to use for fitting
            if self.fitting_config.target_day is not None:
                # Find closest day in results
                time_idx = np.argmin(np.abs(results['times_days'] - self.fitting_config.target_day))
            else:
                # Use final day
                time_idx = -1
            
            # Extract model predictions at target time
            model_depths = results['depth_nodes']
            model_d18O = results['d18O'][time_idx, :]  # Results are (time, depth)
            model_D17O = results['delta_prime'][time_idx, :]
            
            # Interpolate model results to target data depths
            target_depths = self.target_data['depth'].values
            interp_d18O = interpolate_model_to_target_depths(
                model_depths, model_d18O, target_depths
            )
            interp_D17O = interpolate_model_to_target_depths(
                model_depths, model_D17O, target_depths
            )
            
            # Calculate residuals
            d18O_residuals = interp_d18O - self.target_data['d18O'].values
            D17O_residuals = interp_D17O - self.target_data['D17O'].values
            
            # Get uncertainties if available
            d18O_uncertainties = None
            D17O_uncertainties = None
            if 'd18O_uncertainty' in self.target_data.columns:
                d18O_uncertainties = self.target_data['d18O_uncertainty'].values
            if 'D17O_uncertainty' in self.target_data.columns:
                D17O_uncertainties = self.target_data['D17O_uncertainty'].values
            
            # Calculate weighted combined residual (with uncertainties if available)
            total_residual = calculate_combined_residual(
                d18O_residuals, D17O_residuals, 
                self.fitting_config.residual_weights,
                d18O_uncertainties, D17O_uncertainties
            )
            
            # Update progress tracking
            self.evaluation_count += 1
            if total_residual < self.best_residual:
                self.best_residual = total_residual
                
                # Check convergence when new best is found
                if self._check_convergence(self.best_residual):
                    self.converged = True
            
            # Generate unique evaluation ID
            unique_eval_id = self._get_unique_evaluation_id()
            
            # Store evaluation history for analysis (including model outputs for uncertainty)
            evaluation_record = {
                'evaluation': unique_eval_id,
                'evaluation_number': self.evaluation_count,
                'session_id': self.session_id,
                'process_id': self.process_id,
                'params': params.copy(),
                'residual': total_residual,
                'is_best': total_residual == self.best_residual
            }
            
            # Store model outputs for good evaluations (for uncertainty analysis)
            # Only store if residual is reasonable to avoid memory bloat from failed runs
            if total_residual < 1e8:  # Threshold to exclude failed model runs
                # Use the same time_idx that was used for residual calculation
                evaluation_record['model_outputs'] = {
                    'd18O': results['d18O'][time_idx, :].copy(),
                    'D17O': results['delta_prime'][time_idx, :].copy(),
                    'depths': results['depth_nodes'].copy()
                }
                
                # Debug output for first few successful runs
                if self.evaluation_count <= 5:
                    print(f"  DEBUG: Stored model outputs for evaluation {unique_eval_id}, residual: {total_residual:.2e}")
                    print(f"         d18O shape: {evaluation_record['model_outputs']['d18O'].shape}, range: [{np.min(evaluation_record['model_outputs']['d18O']):.2f}, {np.max(evaluation_record['model_outputs']['d18O']):.2f}] ‰")
                    print(f"         D17O shape: {evaluation_record['model_outputs']['D17O'].shape}, range: [{np.min(evaluation_record['model_outputs']['D17O']):.2f}, {np.max(evaluation_record['model_outputs']['D17O']):.2f}] per meg")
                    print(f"         Depths shape: {evaluation_record['model_outputs']['depths'].shape}")
                    print(f"         Parameters: {dict(zip(self.active_params, params[:len(self.active_params)]))}")
            
            self.evaluation_history.append(evaluation_record)
            
            # Progress callback (only if available and not in multiprocessing context)
            if self.progress_callback:
                try:
                    self.progress_callback(self.evaluation_count, total_residual, self.best_residual)
                except:
                    # Silently ignore progress callback errors (e.g., during multiprocessing)
                    pass
            
            return total_residual
            
        except Exception as e:
            # Return large penalty for failed model runs
            print(f"Model evaluation failed (params={params}): {e}")
            self.evaluation_count += 1
            return 1e10
    
    def _check_convergence(self, current_residual: float) -> bool:
        """
        Check if optimization has converged based on relative improvement
        
        Args:
            current_residual: Current best residual value
            
        Returns:
            True if converged, False otherwise
        """
        # Update convergence window
        self.convergence_window.append(current_residual)
        
        # Keep only recent values
        if len(self.convergence_window) > self.convergence_window_size:
            self.convergence_window.pop(0)
        
        # Need at least 2 values to check improvement
        if len(self.convergence_window) < 2:
            return False
        
        # Check relative improvement over the window
        oldest_residual = self.convergence_window[0]
        newest_residual = self.convergence_window[-1]
        
        # Avoid division by zero
        if oldest_residual <= 0:
            return False
        
        # Calculate relative improvement
        relative_improvement = (oldest_residual - newest_residual) / oldest_residual
        
        # Check if improvement is below threshold
        converged = relative_improvement < self.relative_improvement_threshold
        
        if converged:
            print(f"  Convergence detected: {relative_improvement:.2e} < {self.relative_improvement_threshold:.2e}")
            print(f"  Recent residuals: {[f'{r:.2e}' for r in self.convergence_window]}")
        
        return converged
    
    def stop_fitting(self):
        """Request optimization to stop"""
        print("Stop requested for parameter fitting...")
        self.stop_requested = True
    
    def run_optimization(self, progress_callback: Optional[Callable] = None) -> ParameterFittingResults:
        """
        Run parameter optimization using differential evolution
        """
        self.progress_callback = progress_callback
        self.evaluation_count = 0
        self.best_residual = np.inf
        self.evaluation_history = []
        self._in_multiprocessing_context = False
        self.stop_requested = False  # Reset stop flag
        
        # Reset convergence tracking
        self.convergence_window = []
        self.converged = False
        
        print("\nStarting parameter optimization...")
        print(f"  Parameters: {len(self.active_params)} ({', '.join(self.active_params)})")
        print(f"  Max iterations: {self.fitting_config.max_iterations}")
        print(f"  Workers: {self.fitting_config.n_workers}")
        print(f"  Population size: {self.fitting_config.population_size}")
        print(f"  Tolerance: {self.fitting_config.tolerance}")
        print(f"  Convergence: {self.relative_improvement_threshold:.1e} relative improvement over {self.convergence_window_size} iterations")
        
        start_time = time.time()
        
        # Disable progress callback for multiprocessing to avoid pickling issues
        if self.fitting_config.n_workers > 1:
            print("  Note: Progress callback disabled for multiprocessing")
            self.progress_callback = None
        
        # Set up differential evolution parameters
        de_kwargs = {
            'bounds': self.bounds,
            'maxiter': self.fitting_config.max_iterations,
            'popsize': self.fitting_config.population_size,
            'tol': self.fitting_config.tolerance,
            'workers': self.fitting_config.n_workers,
            'updating': 'deferred',  # Better for parallel processing
            'seed': 42,  # Reproducible results
            'disp': True,
            'polish': True,  # Local optimization at end
            'atol': 0,  # Use only relative tolerance
        }
        
        try:
            # Run differential evolution
            result = differential_evolution(
                self._objective_function,
                **de_kwargs
            )
            
            optimization_time = time.time() - start_time
            
            # Create parameter dictionary
            best_fit_params = {
                param: value for param, value in 
                zip(self.active_params, result.x)
            }
            
            print(f"\n✓ Optimization completed in {optimization_time:.1f} seconds")
            print(f"  Evaluations: {result.nfev}")
            print(f"  Best residual: {result.fun:.6e}")
            print(f"  Success: {result.success}")
            print(f"  Message: {result.message}")
            print("\nBest-fit parameters:")
            for param, value in best_fit_params.items():
                print(f"  {param:20s}: {value:12.6g}")
            
            # Create full results using shared helper
            fitting_results = self._create_fitting_results(
                result.x, best_fit_params, result.fun, result.nfev, 
                optimization_time, result.success, result.message, False
            )
            
            # Run uncertainty analysis if requested
            if self.fitting_config.enable_uncertainty_analysis:
                print("\nStarting uncertainty analysis...")
                try:
                    # Try using DE samples first (much faster)
                    uncertainty_results = self._run_uncertainty_from_de_samples()
                    fitting_results.parameter_uncertainties = uncertainty_results['param_uncertainties']
                    fitting_results.prediction_bands = uncertainty_results['prediction_bands']
                    fitting_results.correlation_matrix = uncertainty_results['correlation_matrix']
                    fitting_results.sensitivity_indices = uncertainty_results['sensitivity_indices']
                except Exception as e:
                    print(f"  DE-based uncertainty failed: {e}")
                    print(f"  Falling back to traditional Latin Hypercube sampling...")
                    try:
                        uncertainty_results = self._run_uncertainty_analysis(result.x)
                        fitting_results.parameter_uncertainties = uncertainty_results['param_uncertainties']
                        fitting_results.prediction_bands = uncertainty_results['prediction_bands']
                        fitting_results.correlation_matrix = uncertainty_results['correlation_matrix']
                        fitting_results.sensitivity_indices = uncertainty_results['sensitivity_indices']
                    except Exception as unc_e:
                        print(f"  Traditional uncertainty also failed: {unc_e}")
            
            print("\n" + create_fitting_summary(fitting_results))
            
            # Save results if optimization was successful
            if fitting_results.optimization_success:
                self._save_fitting_results_lightweight(fitting_results)
            
            return fitting_results
            
        except StopIteration as e:
            print(f"\n⚠️ Optimization stopped: {e}")
            optimization_time = time.time() - start_time
            
            # Determine if this was convergence or manual stop
            if "converged" in str(e).lower():
                print(f"✓ Optimization converged in {optimization_time:.1f} seconds")
                success = True
                stopped_early = False
            else:
                print(f"⚠️ Optimization stopped manually in {optimization_time:.1f} seconds")
                success = False
                stopped_early = True
            
            # Create parameter dictionary from best known values
            if len(self.evaluation_history) > 0:
                # Find best evaluation
                best_eval = min(self.evaluation_history, key=lambda x: x['residual'])
                best_fit_params = {
                    param: value for param, value in 
                    zip(self.active_params, best_eval['params'])
                }
                best_params_array = best_eval['params']
                
                # Run full post-processing even for early stopping
                fitting_results = self._create_fitting_results(
                    best_params_array, best_fit_params, self.best_residual, 
                    self.evaluation_count, optimization_time, success, 
                    "Converged" if success else "Stopped by user", stopped_early
                )
                
                # Run uncertainty analysis if converged and requested
                if success and self.fitting_config.enable_uncertainty_analysis:
                    try:
                        print("\nStarting uncertainty analysis...")
                        # Try using DE samples first (much faster)
                        uncertainty_results = self._run_uncertainty_from_de_samples()
                        fitting_results.parameter_uncertainties = uncertainty_results['param_uncertainties']
                        fitting_results.prediction_bands = uncertainty_results['prediction_bands']
                        fitting_results.correlation_matrix = uncertainty_results['correlation_matrix']
                        fitting_results.sensitivity_indices = uncertainty_results['sensitivity_indices']
                    except Exception as e:
                        print(f"  DE-based uncertainty failed: {e}")
                        print(f"  Falling back to traditional Latin Hypercube sampling...")
                        try:
                            uncertainty_results = self._run_uncertainty_analysis(best_params_array)
                            fitting_results.parameter_uncertainties = uncertainty_results['param_uncertainties']
                            fitting_results.prediction_bands = uncertainty_results['prediction_bands']
                            fitting_results.correlation_matrix = uncertainty_results['correlation_matrix']
                            fitting_results.sensitivity_indices = uncertainty_results['sensitivity_indices']
                        except Exception as unc_e:
                            print(f"  Traditional uncertainty also failed: {unc_e}")
                
                print("\n" + create_fitting_summary(fitting_results))
                
                # Save results if successful
                if success:
                    self._save_fitting_results_lightweight(fitting_results)
                
                # Always save to historical results for tracking
                self._save_to_historical_results(fitting_results)
                
                return fitting_results
            else:
                # No evaluations completed
                return ParameterFittingResults(
                    optimization_success=False,
                    best_fit_params={},
                    best_fit_residual=np.inf,
                    n_evaluations=0,
                    optimization_time=optimization_time,
                    parameter_uncertainties={},
                    prediction_bands={},
                    sensitivity_indices={},
                    evaluation_history=[],
                    stopped_early=True
                )
            
        except Exception as e:
            print(f"\n❌ Optimization failed: {e}")
            raise RuntimeError(f"Parameter optimization failed: {e}")
    
    def _run_uncertainty_analysis(self, best_params: np.ndarray) -> Dict[str, Any]:
        """
        Run uncertainty analysis using Latin Hypercube Sampling
        """
        from uncertainty_analysis import UncertaintyAnalyzer
        
        analyzer = UncertaintyAnalyzer(
            parameter_fitter=self,
            best_params=best_params,
            config=self.fitting_config
        )
        
        return analyzer.run_analysis()
    
    def _run_uncertainty_from_de_samples(self) -> Dict[str, Any]:
        """
        Run enhanced uncertainty analysis using rectangle-based filtering from DE samples
        """
        print("\nRunning enhanced uncertainty analysis from DE samples...")
        print("Criteria: Model passes if ANY point within depth uncertainty")
        print("         has EITHER isotope within uncertainty bounds")
        print("         for ALL target data points")
        
        # Filter evaluations that have model outputs and reasonable residuals
        total_evals = len(self.evaluation_history)
        evals_with_outputs = len([e for e in self.evaluation_history if 'model_outputs' in e])
        valid_evals = [e for e in self.evaluation_history 
                      if 'model_outputs' in e and e['residual'] < 1e8]
        
        print(f"\n  Total evaluations: {total_evals}")
        print(f"  Evaluations with stored outputs: {evals_with_outputs}")
        print(f"  Valid evaluations for screening: {len(valid_evals)}")
        
        if len(valid_evals) < 5:
            raise RuntimeError(f"Too few valid evaluations ({len(valid_evals)}) for uncertainty analysis from DE samples")
        
        # Import rectangle evaluation function
        from fitting_utils import evaluate_model_within_uncertainty_rectangles
        
        # Filter evaluations that fall within uncertainty rectangles
        compliant_evaluations = []
        
        for i, eval_record in enumerate(valid_evals):
            try:
                model_outputs = eval_record['model_outputs']
                
                # Validate data shapes
                if len(model_outputs['depths']) != len(model_outputs['d18O']):
                    continue
                
                # Evaluate rectangle compliance
                compliance_results = evaluate_model_within_uncertainty_rectangles(
                    model_outputs['depths'],
                    model_outputs['d18O'],
                    model_outputs['D17O'],
                    self.target_data
                )
                
                if compliance_results['within_bounds']:
                    # Store enhanced evaluation record
                    enhanced_record = eval_record.copy()
                    enhanced_record['compliance_results'] = compliance_results
                    enhanced_record['full_model_outputs'] = model_outputs  # Store full arrays
                    compliant_evaluations.append(enhanced_record)
                    
            except Exception as e:
                print(f"  Warning: Error processing evaluation {eval_record.get('evaluation', i)}: {e}")
                continue
        
        print(f"\n  Found {len(compliant_evaluations)} parameter sets within uncertainty bounds")
        print(f"  This represents {len(compliant_evaluations)/len(self.evaluation_history)*100:.1f}% of all evaluations")
        
        if len(compliant_evaluations) < 3:
            print("  ⚠️ Very few compliant evaluations - consider increasing uncertainty bounds")
            print("     Falling back to best-residual filtering for uncertainty analysis")
            
            # Fallback: use best residuals if very few compliant evaluations
            sorted_evals = sorted(valid_evals, key=lambda e: e['residual'])
            n_fallback = min(20, len(sorted_evals) // 3)  # Use top third, max 20
            compliant_evaluations = []
            for eval_record in sorted_evals[:n_fallback]:
                enhanced_record = eval_record.copy()
                enhanced_record['full_model_outputs'] = eval_record['model_outputs']
                compliant_evaluations.append(enhanced_record)
            
            print(f"  Using {len(compliant_evaluations)} best-fit evaluations for uncertainty analysis")
        
        # Extract parameter distributions from compliant evaluations
        compliant_params = np.array([e['params'] for e in compliant_evaluations])
        compliant_residuals = np.array([e['residual'] for e in compliant_evaluations])
        
        # Calculate parameter statistics
        param_stats = {}
        for i, param_name in enumerate(self.active_params):
            param_values = compliant_params[:, i]
            param_stats[param_name] = {
                'mean': np.mean(param_values),
                'std': np.std(param_values),
                'min': np.min(param_values),
                'max': np.max(param_values),
                'median': np.median(param_values),
                'q25': np.percentile(param_values, 25),
                'q75': np.percentile(param_values, 75),
                'range_95ci': (np.percentile(param_values, 2.5), np.percentile(param_values, 97.5))
            }
        
        # Calculate prediction envelopes from compliant models
        prediction_bands = self._calculate_prediction_bands_from_evaluations(compliant_evaluations)
        
        # Detailed compliance analysis
        if len(compliant_evaluations) > 0:
            # Analyze which data points are most restrictive
            point_compliance_rates = []
            for i in range(len(self.target_data)):
                point_passes = 0
                for eval_record in compliant_evaluations:
                    if 'compliance_results' in eval_record:
                        if eval_record['compliance_results']['point_compliance'][i]:
                            point_passes += 1
                    else:
                        point_passes += 1  # Fallback case - assume compliance
                
                point_rate = point_passes / len(compliant_evaluations)
                point_compliance_rates.append(point_rate)
            
            print(f"\n  Per-point compliance rates among accepted models:")
            for i, rate in enumerate(point_compliance_rates):
                depth = self.target_data.iloc[i]['depth']
                print(f"    Point {i} (depth {depth:.1f} cm): {rate*100:.1f}%")
        
        # Save comprehensive uncertainty data
        uncertainty_data = {
            'compliant_evaluations': compliant_evaluations,
            'parameter_statistics': param_stats,
            'prediction_bands': prediction_bands,
            'n_compliant_samples': len(compliant_evaluations),
            'total_samples': len(self.evaluation_history),
            'compliance_rate': len(compliant_evaluations)/len(self.evaluation_history)
        }
        
        self._save_comprehensive_uncertainty_data(uncertainty_data)
        
        # Convert to format expected by existing code
        param_uncertainties = {}
        for param_name in self.active_params:
            stats = param_stats[param_name]
            param_uncertainties[param_name] = stats['range_95ci']
        
        # Simple sensitivity analysis using compliant samples
        sensitivity_indices = {}
        if len(compliant_params) > 3:
            for i, param_name in enumerate(self.active_params):
                param_values = compliant_params[:, i]
                correlation = np.abs(np.corrcoef(param_values, compliant_residuals)[0, 1])
                if np.isnan(correlation):
                    correlation = 0.0  # No variation in parameter or residuals
                sensitivity_indices[param_name] = correlation
        
        print(f"  ✓ Enhanced uncertainty analysis from DE samples complete")
        
        return {
            'param_uncertainties': param_uncertainties,
            'prediction_bands': prediction_bands,
            'correlation_matrix': None,  # Could compute if needed
            'sensitivity_indices': sensitivity_indices,
            'n_samples': len(compliant_evaluations),
            'de_samples': compliant_params,
            'de_residuals': compliant_residuals,
            'parameter_statistics': param_stats,
            'uncertainty_data': uncertainty_data
        }
    
    def _save_fitting_results_lightweight(self, fitting_results: ParameterFittingResults) -> Optional[Path]:
        """
        Save lightweight parameter fitting results for uncertainty analysis
        
        Only saves essential data:
        - Input parameter values for each evaluation 
        - Output d18O and D'17O arrays (interpolated to target depths)
        - Residuals for quality assessment
        - Fitting metadata
        """
        try:
            from datetime import datetime
            import json
            
            # Create output directory
            output_dir = Path("FITTING_RESULTS")
            output_dir.mkdir(exist_ok=True)
            
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            param_names = "_".join(self.active_params)
            base_filename = f"param_fit_{param_names}_{timestamp}"
            
            # Helper function to convert numpy types to Python types
            def convert_for_json(obj):
                if hasattr(obj, 'item'):  # numpy scalar
                    return obj.item()
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, (np.bool_, np.integer, np.floating)):
                    return obj.item()
                elif isinstance(obj, dict):
                    return {k: convert_for_json(v) for k, v in obj.items()}
                elif isinstance(obj, (list, tuple)):
                    return [convert_for_json(item) for item in obj]
                else:
                    return obj

            # Extract essential data from evaluation history
            essential_data = {
                'metadata': {
                    'timestamp': timestamp,
                    'target_data_file': str(self.target_data_file),
                    'fitted_parameters': self.active_params,
                    'n_evaluations': len(self.evaluation_history),
                    'optimization_success': convert_for_json(fitting_results.optimization_success),
                    'best_residual': convert_for_json(fitting_results.best_fit_residual),
                    'optimization_time': convert_for_json(fitting_results.optimization_time),
                    'convergence_threshold': convert_for_json(self.relative_improvement_threshold),
                    'parameter_bounds': convert_for_json({param: bounds for param, bounds in zip(self.active_params, self.bounds)})
                },
                'target_data': {
                    'depths': self.target_data['depth'].values.tolist(),
                    'd18O': self.target_data['d18O'].values.tolist(),
                    'D17O': self.target_data['D17O'].values.tolist()
                },
                'evaluations': [],
                'best_fit': {
                    'parameters': convert_for_json(fitting_results.best_fit_params),
                    'residual': convert_for_json(fitting_results.best_fit_residual)
                }
            }
            
            # Add uncertainty analysis results if available
            if fitting_results.parameter_uncertainties:
                essential_data['uncertainty_analysis'] = {
                    'parameter_uncertainties': convert_for_json(fitting_results.parameter_uncertainties),
                    'sensitivity_indices': convert_for_json(fitting_results.sensitivity_indices),
                    'prediction_bands_available': fitting_results.prediction_bands is not None
                }
            
            # Extract evaluation data (only successful runs with model outputs)
            target_depths = self.target_data['depth'].values
            
            for eval_record in self.evaluation_history:
                if 'model_outputs' not in eval_record:
                    continue
                    
                # Store parameter values and corresponding predictions
                evaluation_data = {
                    'evaluation_id': eval_record['evaluation'],
                    'parameters': {param: float(eval_record['params'][i]) 
                                 for i, param in enumerate(self.active_params)},
                    'residual': float(eval_record['residual']),
                    'is_best': eval_record.get('is_best', False)
                }
                
                # Store model predictions interpolated to target depths
                if 'model_outputs' in eval_record:
                    model_outputs = eval_record['model_outputs']
                    model_depths = model_outputs['depths']
                    
                    # Interpolate to target depths
                    from fitting_utils import interpolate_model_to_target_depths
                    interp_d18O = interpolate_model_to_target_depths(
                        model_depths, model_outputs['d18O'], target_depths
                    )
                    interp_D17O = interpolate_model_to_target_depths(
                        model_depths, model_outputs['D17O'], target_depths
                    )
                    
                    evaluation_data['model_predictions'] = {
                        'd18O': interp_d18O.tolist(),
                        'D17O': interp_D17O.tolist()
                    }
                
                essential_data['evaluations'].append(evaluation_data)
            
            # Save to JSON file
            json_file = output_dir / f"{base_filename}.json"
            with open(json_file, 'w') as f:
                json.dump(essential_data, f, indent=2)
            
            print(f"\n✓ Parameter fitting results saved:")
            print(f"  File: {json_file}")
            print(f"  Evaluations: {len(essential_data['evaluations'])} with model outputs")
            print(f"  Parameters: {len(self.active_params)} ({', '.join(self.active_params)})")
            print(f"  Target depths: {len(target_depths)} points")
            
            # Validate saved data
            evals_with_predictions = sum(1 for e in essential_data['evaluations'] if 'model_predictions' in e)
            print(f"  Evaluations with predictions: {evals_with_predictions}")
            
            if evals_with_predictions == 0:
                print("  WARNING: No evaluations have model predictions!")
            elif evals_with_predictions < 5:
                print(f"  WARNING: Only {evals_with_predictions} evaluations with predictions - may be insufficient for uncertainty analysis")
            
            # Also save prediction bands if available (as separate NPZ for efficiency)
            if fitting_results.prediction_bands:
                npz_file = output_dir / f"{base_filename}_bands.npz"
                np.savez_compressed(npz_file, **fitting_results.prediction_bands)
                print(f"  Prediction bands: {npz_file}")
            
            return json_file
            
        except Exception as e:
            print(f"Warning: Could not save fitting results: {e}")
            return None
    
    def _create_fitting_results(self, best_params_array: np.ndarray, best_fit_params: Dict[str, float], 
                               best_residual: float, n_evaluations: int, optimization_time: float,
                               success: bool, message: str, stopped_early: bool) -> ParameterFittingResults:
        """
        Create fitting results with full post-processing
        """
        # Get best-fit model output for comparison
        best_config = self._update_config_with_parameters(best_params_array)
        best_model = SoilEvaporationModel(best_config)
        best_results = best_model.run_simulation()
        
        # Calculate residual statistics
        target_depths = self.target_data['depth'].values
        model_depths = best_results['depth_nodes']
        
        # Use same time index as optimization
        if self.fitting_config.target_day is not None:
            time_idx = np.argmin(np.abs(best_results['times_days'] - self.fitting_config.target_day))
        else:
            time_idx = -1
        
        model_d18O = best_results['d18O'][time_idx, :]
        model_D17O = best_results['delta_prime'][time_idx, :]
        
        interp_d18O = interpolate_model_to_target_depths(
            model_depths, model_d18O, target_depths
        )
        interp_D17O = interpolate_model_to_target_depths(
            model_depths, model_D17O, target_depths
        )
        
        d18O_residuals = interp_d18O - self.target_data['d18O'].values
        D17O_residuals = interp_D17O - self.target_data['D17O'].values
        
        residual_stats = {
            'd18O': calculate_residual_statistics(d18O_residuals),
            'D17O': calculate_residual_statistics(D17O_residuals),
            'combined': calculate_residual_statistics(
                np.concatenate([d18O_residuals, D17O_residuals])
            )
        }
        
        # Create results object
        return ParameterFittingResults(
            best_fit_params=best_fit_params,
            best_fit_residual=best_residual,
            optimization_success=success,
            optimization_message=message,
            n_evaluations=n_evaluations,
            optimization_time=optimization_time,
            target_data=self.target_data,
            best_fit_model_output=best_results,
            residual_statistics=residual_stats,
            evaluation_history=self.evaluation_history.copy(),
            stopped_early=stopped_early
        )
    
    def plot_optimization_history(self) -> plt.Figure:
        """
        Plot optimization convergence history
        
        Returns:
            Matplotlib figure with convergence plot
        """
        if not self.evaluation_history:
            raise ValueError("No evaluation history available")
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
        
        evaluations = [h['evaluation'] for h in self.evaluation_history]
        residuals = [h['residual'] for h in self.evaluation_history]
        best_residuals = []
        current_best = np.inf
        
        for r in residuals:
            if r < current_best:
                current_best = r
            best_residuals.append(current_best)
        
        # Convergence plot
        ax1.semilogy(evaluations, residuals, 'b.', alpha=0.3, markersize=1, label='All evaluations')
        ax1.semilogy(evaluations, best_residuals, 'r-', linewidth=2, label='Best so far')
        ax1.set_xlabel('Function Evaluation')
        ax1.set_ylabel('Residual')
        ax1.set_title('Optimization Convergence')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Parameter evolution (show first 3 parameters only)
        n_params_plot = min(3, len(self.active_params))
        for i in range(n_params_plot):
            param_values = [h['params'][i] for h in self.evaluation_history]
            ax2.plot(evaluations, param_values, label=self.active_params[i])
        
        ax2.set_xlabel('Function Evaluation')
        ax2.set_ylabel('Parameter Value')
        ax2.set_title(f'Parameter Evolution (first {n_params_plot} parameters)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def create_comparison_plot(self, results: ParameterFittingResults) -> plt.Figure:
        """
        Create model vs target comparison plot
        
        Args:
            results: Parameter fitting results
            
        Returns:
            Matplotlib figure with comparison plots
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
        
        # Get data
        target_depths = self.target_data['depth'].values
        target_d18O = self.target_data['d18O'].values
        target_D17O = self.target_data['D17O'].values
        
        # Get uncertainties (if available)
        has_uncertainties = all(col in self.target_data.columns 
                              for col in ['depth_uncertainty', 'd18O_uncertainty', 'D17O_uncertainty'])
        
        if has_uncertainties:
            depth_unc = self.target_data['depth_uncertainty'].values
            d18O_unc = self.target_data['d18O_uncertainty'].values
            D17O_unc = self.target_data['D17O_uncertainty'].values
        
        # Get best-fit model results
        model_results = results.best_fit_model_output
        model_depths = model_results['depth_nodes']
        
        # Use same time index as fitting
        if self.fitting_config.target_day is not None:
            time_idx = np.argmin(np.abs(model_results['times_days'] - self.fitting_config.target_day))
        else:
            time_idx = -1
        
        model_d18O = model_results['d18O'][time_idx, :]
        model_D17O = model_results['delta_prime'][time_idx, :]
        
        # Plot d18O comparison with error bars
        if has_uncertainties:
            ax1.errorbar(target_d18O, target_depths, 
                        xerr=d18O_unc, yerr=depth_unc,
                        fmt='o-', color='black', label='Target Data ± uncertainty', 
                        markersize=6, linewidth=1, markerfacecolor='none', 
                        markeredgecolor='black', capsize=3, capthick=1, alpha=0.7)
        else:
            ax1.plot(target_d18O, target_depths, 'ko-', label='Target Data', 
                    markersize=6, linewidth=1, markerfacecolor='none', markeredgecolor='black', alpha=0.7)
        
        ax1.plot(model_d18O, model_depths, 'k-', label='Best Fit Model', linewidth=2)
        ax1.set_xlabel('δ¹⁸O (‰)')
        ax1.set_ylabel('Depth (cm)')
        ax1.invert_yaxis()
        ax1.grid(True, alpha=0.3)
        ax1.set_title('δ¹⁸O Profile Comparison')
        
        # Plot D17O comparison with error bars
        if has_uncertainties:
            ax2.errorbar(target_D17O, target_depths, 
                        xerr=D17O_unc, yerr=depth_unc,
                        fmt='o-', color='black', label='Target Data ± uncertainty', 
                        markersize=6, linewidth=1, markerfacecolor='none', 
                        markeredgecolor='black', capsize=3, capthick=1, alpha=0.7)
        else:
            ax2.plot(target_D17O, target_depths, 'ko-', label='Target Data', 
                    markersize=6, linewidth=1, markerfacecolor='none', markeredgecolor='black', alpha=0.7)
        
        ax2.plot(model_D17O, model_depths, 'k-', label='Best Fit Model', linewidth=2)
        ax2.set_xlabel('Δ\'¹⁷O (per meg)')
        ax2.set_ylabel('Depth (cm)')
        ax2.invert_yaxis()
        ax2.grid(True, alpha=0.3)
        ax2.set_title('Δ\'¹⁷O Profile Comparison')
        
        # Add uncertainty bands if available
        if results.prediction_bands:
            bands = results.prediction_bands
            
            # d18O uncertainty band with professional styling
            ax1.fill_betweenx(target_depths, 
                             bands['d18O_lower'], bands['d18O_upper'],
                             alpha=0.15, color='lightgray', label='95% Prediction Envelope')
            ax1.plot(bands['d18O_lower'], target_depths, 'k:', linewidth=1, alpha=0.8)
            ax1.plot(bands['d18O_upper'], target_depths, 'k:', linewidth=1, alpha=0.8)
            
            # D17O uncertainty band with professional styling
            ax2.fill_betweenx(target_depths,
                             bands['D17O_lower'], bands['D17O_upper'], 
                             alpha=0.15, color='lightgray', label='95% Prediction Envelope')
            ax2.plot(bands['D17O_lower'], target_depths, 'k:', linewidth=1, alpha=0.8)
            ax2.plot(bands['D17O_upper'], target_depths, 'k:', linewidth=1, alpha=0.8)
        
        # Add legends at the bottom
        ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
        ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
        
        # Add residual statistics as text
        if results.residual_statistics:
            d18O_stats = results.residual_statistics['d18O']
            D17O_stats = results.residual_statistics['D17O']
            
            ax1.text(0.02, 0.98, f"RMSE: {d18O_stats['rmse']:.3f} ‰\nMAE: {d18O_stats['mae']:.3f} ‰", 
                    transform=ax1.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            ax2.text(0.02, 0.98, f"RMSE: {D17O_stats['rmse']:.1f} per meg\nMAE: {D17O_stats['mae']:.1f} per meg", 
                    transform=ax2.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.25)  # Make room for bottom legends
        return fig
    
    def _calculate_prediction_bands_from_evaluations(self, evaluations: List[Dict]) -> Dict[str, np.ndarray]:
        """
        Calculate prediction bands from compliant evaluations
        """
        target_depths = self.target_data['depth'].values
        
        d18O_predictions = []
        D17O_predictions = []
        
        for eval_record in evaluations:
            try:
                model_outputs = eval_record['full_model_outputs']
                model_depths = model_outputs['depths']
                
                # Interpolate to target depths
                from fitting_utils import interpolate_model_to_target_depths
                interp_d18O = interpolate_model_to_target_depths(
                    model_depths, model_outputs['d18O'], target_depths
                )
                interp_D17O = interpolate_model_to_target_depths(
                    model_depths, model_outputs['D17O'], target_depths
                )
                
                d18O_predictions.append(interp_d18O)
                D17O_predictions.append(interp_D17O)
                
            except Exception as e:
                print(f"  Warning: Error processing evaluation for prediction bands: {e}")
                continue
        
        if len(d18O_predictions) == 0:
            return {}
        
        d18O_predictions = np.array(d18O_predictions)
        D17O_predictions = np.array(D17O_predictions)
        
        # Calculate percentiles
        d18O_lower = np.percentile(d18O_predictions, 2.5, axis=0)
        d18O_upper = np.percentile(d18O_predictions, 97.5, axis=0)
        D17O_lower = np.percentile(D17O_predictions, 2.5, axis=0)
        D17O_upper = np.percentile(D17O_predictions, 97.5, axis=0)
        
        return {
            'd18O_lower': d18O_lower,
            'd18O_upper': d18O_upper,
            'D17O_lower': D17O_lower,
            'D17O_upper': D17O_upper,
            'd18O_mean': np.mean(d18O_predictions, axis=0),
            'D17O_mean': np.mean(D17O_predictions, axis=0)
        }
    
    def _save_comprehensive_uncertainty_data(self, uncertainty_data: Dict):
        """
        Save all uncertainty analysis data for future statistical analysis
        """
        from datetime import datetime
        import json
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create uncertainty results directory
        uncertainty_dir = Path("UNCERTAINTY_RESULTS")
        uncertainty_dir.mkdir(exist_ok=True)
        
        try:
            # Save parameter space data (CSV for easy analysis)
            param_df = pd.DataFrame([e['params'] for e in uncertainty_data['compliant_evaluations']], 
                                   columns=self.active_params)
            param_df['residual'] = [e['residual'] for e in uncertainty_data['compliant_evaluations']]
            param_df['evaluation_id'] = [e['evaluation'] for e in uncertainty_data['compliant_evaluations']]
            
            param_file = uncertainty_dir / f"compliant_parameters_{timestamp}.csv"
            param_df.to_csv(param_file, index=False)
            
            # Save full model outputs (NPZ for efficient array storage)
            model_outputs = {}
            for i, eval_record in enumerate(uncertainty_data['compliant_evaluations']):
                if 'full_model_outputs' in eval_record:
                    outputs = eval_record['full_model_outputs']
                    model_outputs[f'sample_{i}_depths'] = outputs['depths']
                    model_outputs[f'sample_{i}_d18O'] = outputs['d18O']
                    model_outputs[f'sample_{i}_D17O'] = outputs['D17O']
                    model_outputs[f'sample_{i}_params'] = eval_record['params']
                    model_outputs[f'sample_{i}_residual'] = eval_record['residual']
            
            arrays_file = uncertainty_dir / f"compliant_model_outputs_{timestamp}.npz"
            np.savez_compressed(arrays_file, **model_outputs)
            
            # Save metadata and statistics (JSON)
            metadata = {
                'analysis_timestamp': timestamp,
                'target_data_file': str(self.target_data_file),
                'parameter_statistics': uncertainty_data['parameter_statistics'],
                'compliance_summary': {
                    'n_compliant_samples': uncertainty_data['n_compliant_samples'],
                    'total_samples': uncertainty_data['total_samples'],
                    'compliance_rate': uncertainty_data['compliance_rate']
                },
                'fitting_configuration': self.fitting_config.to_dict(),
                'active_parameters': self.active_params,
                'target_data_summary': {
                    'n_points': len(self.target_data),
                    'depth_range': [float(self.target_data['depth'].min()), float(self.target_data['depth'].max())],
                    'd18O_range': [float(self.target_data['d18O'].min()), float(self.target_data['d18O'].max())],
                    'D17O_range': [float(self.target_data['D17O'].min()), float(self.target_data['D17O'].max())]
                }
            }
            
            metadata_file = uncertainty_dir / f"uncertainty_metadata_{timestamp}.json"
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            print(f"\n  ✓ Comprehensive uncertainty data saved:")
            print(f"    Parameters: {param_file}")
            print(f"    Model outputs: {arrays_file}")
            print(f"    Metadata: {metadata_file}")
            
        except Exception as e:
            print(f"  Warning: Error saving comprehensive uncertainty data: {e}")
    
    def _save_to_historical_results(self, fitting_results, description: str = ""):
        """
        Save fitting results to historical results database
        
        Args:
            fitting_results: ParameterFittingResults object
            description: Optional description for this fit
        """
        try:
            from historical_results import HistoricalResultsManager
            
            # Initialize historical results manager
            historical_manager = HistoricalResultsManager()
            
            # Auto-generate description if not provided
            if not description:
                if fitting_results.optimization_success:
                    status = "Successful"
                else:
                    status = "Failed"
                    
                param_list = ", ".join(self.active_params[:3])  # Show first 3 parameters
                if len(self.active_params) > 3:
                    param_list += f" (+{len(self.active_params)-3} more)"
                
                description = f"{status} fit: {param_list} (residual: {fitting_results.best_fit_residual:.2e})"
            
            # Generate tags based on fit characteristics
            tags = []
            tags.append("successful" if fitting_results.optimization_success else "failed")
            
            if len(self.active_params) == 1:
                tags.append("single_parameter")
            elif len(self.active_params) <= 3:
                tags.append("few_parameters")
            else:
                tags.append("many_parameters")
            
            if hasattr(fitting_results, 'uncertainty_data') and fitting_results.uncertainty_data:
                compliance_rate = fitting_results.uncertainty_data.get('compliance_rate', 0)
                if compliance_rate > 0.1:
                    tags.append("good_uncertainty")
                else:
                    tags.append("poor_uncertainty")
            
            # Save to historical results
            fit_id = historical_manager.save_fitting_results(
                fitting_results, 
                self,  # Pass the fitter object
                description,
                tags
            )
            
            print(f"  ✓ Results saved to historical database with ID: {fit_id}")
            
        except Exception as e:
            print(f"  Warning: Failed to save to historical results: {e}")

# Wrapper function for parallel model evaluation
def evaluate_model_parallel(args):
    """
    Wrapper function for parallel model evaluation
    Used by uncertainty analysis
    """
    params, base_config_dict, active_params, param_mapping, target_data_dict, target_day = args
    
    try:
        # Create configuration with parameters
        config = ModelConfiguration.from_dict(base_config_dict)
        
        # Update parameters
        for i, param_name in enumerate(active_params):
            config_path = param_mapping[param_name]
            _set_nested_config_value(config, config_path, params[i])
        
        # Run model
        model = SoilEvaporationModel(config)
        results = model.run_simulation()
        
        # Extract results
        if target_day is not None:
            time_idx = np.argmin(np.abs(results['times_days'] - target_day))
        else:
            time_idx = -1
        
        model_depths = results['depth_nodes']
        model_d18O = results['d18O'][time_idx, :]
        model_D17O = results['delta_prime'][time_idx, :]
        
        # Interpolate to target depths
        target_depths = target_data_dict['depth']
        interp_d18O = interpolate_model_to_target_depths(
            model_depths, model_d18O, target_depths
        )
        interp_D17O = interpolate_model_to_target_depths(
            model_depths, model_D17O, target_depths
        )
        
        return {
            'params': params,
            'd18O': interp_d18O,
            'D17O': interp_D17O,
            'success': True
        }
        
    except Exception as e:
        return {
            'params': params,
            'd18O': None,
            'D17O': None,
            'success': False,
            'error': str(e)
        }

def _set_nested_config_value(config: ModelConfiguration, path: str, value: float):
    """Helper function for setting nested config values"""
    parts = path.split('.')
    obj = config
    
    for part in parts[:-1]:
        obj = getattr(obj, part)
    
    setattr(obj, parts[-1], value)