"""
Utility Functions for Parameter Fitting
======================================

Shared utility functions for parameter fitting operations including
data loading, interpolation, parameter management, and validation.

Author: Parameter Fitting Implementation for Soil Evaporation Research
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from typing import Dict, List, Tuple, Any
from pathlib import Path

def load_target_data(file_path: Path) -> pd.DataFrame:
    """
    Load and validate target experimental data
    
    Expected CSV format: depth,water_content,D17O,d18O,temperature
    Optional uncertainty columns: d18O_uncertainty,D17O_uncertainty,depth_uncertainty
    
    Args:
        file_path: Path to target data CSV file
        
    Returns:
        Validated DataFrame with target data including uncertainties
        
    Raises:
        ValueError: If required columns are missing or data is invalid
        RuntimeError: If file cannot be loaded
    """
    try:
        data = pd.read_csv(file_path)
        required_columns = ['depth', 'd18O', 'D17O']
        
        if not all(col in data.columns for col in required_columns):
            missing = [col for col in required_columns if col not in data.columns]
            raise ValueError(f"Missing required columns: {missing}")
        
        # Validate data types and ranges
        if data['depth'].min() < 0:
            raise ValueError("Depth values must be non-negative")
        
        if len(data) < 3:
            raise ValueError("Target data must have at least 3 depth points")
        
        # Check for NaN values in required columns
        for col in required_columns:
            if data[col].isna().any():
                raise ValueError(f"Column '{col}' contains NaN values")
        
        # Add default uncertainties if not provided
        uncertainty_defaults = {
            'depth_uncertainty': 0.5,      # Default 0.5 cm depth uncertainty
            'd18O_uncertainty': 0.5,       # Default 0.5‰ uncertainty
            'D17O_uncertainty': 10.0       # Default 10 per meg uncertainty
        }
        
        uncertainties_added = []
        for unc_col, default_val in uncertainty_defaults.items():
            if unc_col not in data.columns:
                data[unc_col] = default_val
                uncertainties_added.append(f"{unc_col} ({default_val})")
        
        if uncertainties_added:
            print(f"  Added default uncertainties: {', '.join(uncertainties_added)}")
        
        # Validate uncertainty columns
        for unc_col in uncertainty_defaults.keys():
            if (data[unc_col] < 0).any():
                raise ValueError(f"Uncertainty column '{unc_col}' contains negative values")
            if data[unc_col].isna().any():
                raise ValueError(f"Uncertainty column '{unc_col}' contains NaN values")
        
        # Sort by depth for interpolation
        data = data.sort_values('depth').reset_index(drop=True)
        
        print(f"✓ Loaded target data: {len(data)} depth points")
        print(f"  Depth range: {data['depth'].min():.1f} - {data['depth'].max():.1f} cm")
        print(f"  d18O range: {data['d18O'].min():.1f} - {data['d18O'].max():.1f} ‰")
        print(f"  D17O range: {data['D17O'].min():.1f} - {data['D17O'].max():.1f} per meg")
        
        # Print uncertainty ranges
        print(f"  Depth uncertainties: {data['depth_uncertainty'].min():.1f} - {data['depth_uncertainty'].max():.1f} cm")
        print(f"  d18O uncertainties: {data['d18O_uncertainty'].min():.1f} - {data['d18O_uncertainty'].max():.1f} ‰")
        print(f"  D17O uncertainties: {data['D17O_uncertainty'].min():.1f} - {data['D17O_uncertainty'].max():.1f} per meg")
        
        return data
        
    except Exception as e:
        raise RuntimeError(f"Failed to load target data from {file_path}: {e}")


def interpolate_target_to_model_grid(target_data: pd.DataFrame, depth_step: float, max_depth: float) -> pd.DataFrame:
    """
    Interpolate target data to model depth grid for smoother fitting
    
    Args:
        target_data: Original target data DataFrame
        depth_step: Model depth step (cm)
        max_depth: Maximum model depth (cm)
        
    Returns:
        DataFrame with interpolated values at all model depth nodes
    """
    from scipy.interpolate import interp1d
    
    # Create model depth grid
    model_depths = np.arange(0, max_depth + depth_step, depth_step)
    
    # Get original data
    orig_depths = target_data['depth'].values
    orig_d18O = target_data['d18O'].values
    orig_D17O = target_data['D17O'].values
    orig_d18O_unc = target_data['d18O_uncertainty'].values
    orig_D17O_unc = target_data['D17O_uncertainty'].values
    orig_depth_unc = target_data['depth_uncertainty'].values
    
    # Only interpolate within the range of original measurements
    min_orig_depth = orig_depths.min()
    max_orig_depth = orig_depths.max()
    
    # Filter model depths to measurement range
    valid_mask = (model_depths >= min_orig_depth) & (model_depths <= max_orig_depth)
    interp_depths = model_depths[valid_mask]
    
    if len(interp_depths) == 0:
        raise ValueError("No model depths overlap with measurement range")
    
    # Create interpolators (linear interpolation)
    d18O_interp = interp1d(orig_depths, orig_d18O, kind='linear', bounds_error=False, 
                          fill_value=(orig_d18O[0], orig_d18O[-1]))
    D17O_interp = interp1d(orig_depths, orig_D17O, kind='linear', bounds_error=False,
                          fill_value=(orig_D17O[0], orig_D17O[-1]))
    
    # For uncertainties, use conservative approach - interpolate and add measurement spacing uncertainty
    d18O_unc_interp = interp1d(orig_depths, orig_d18O_unc, kind='linear', bounds_error=False,
                              fill_value=(orig_d18O_unc[0], orig_d18O_unc[-1]))
    D17O_unc_interp = interp1d(orig_depths, orig_D17O_unc, kind='linear', bounds_error=False,
                              fill_value=(orig_D17O_unc[0], orig_D17O_unc[-1]))
    depth_unc_interp = interp1d(orig_depths, orig_depth_unc, kind='linear', bounds_error=False,
                               fill_value=(orig_depth_unc[0], orig_depth_unc[-1]))
    
    # Interpolate to model grid
    interp_d18O = d18O_interp(interp_depths)
    interp_D17O = D17O_interp(interp_depths)
    interp_d18O_unc = d18O_unc_interp(interp_depths)
    interp_D17O_unc = D17O_unc_interp(interp_depths)
    interp_depth_unc = depth_unc_interp(interp_depths)
    
    # Add interpolation uncertainty (conservative estimate)
    # Increase uncertainty for interpolated points based on measurement density
    measurement_density = len(orig_depths) / (max_orig_depth - min_orig_depth)
    interp_uncertainty_factor = np.sqrt(1 + 1/max(measurement_density, 1))
    
    interp_d18O_unc *= interp_uncertainty_factor
    interp_D17O_unc *= interp_uncertainty_factor
    
    # Create interpolated DataFrame
    interp_data = pd.DataFrame({
        'depth': interp_depths,
        'd18O': interp_d18O,
        'D17O': interp_D17O,
        'd18O_uncertainty': interp_d18O_unc,
        'D17O_uncertainty': interp_D17O_unc,
        'depth_uncertainty': interp_depth_unc
    })
    
    print(f"✓ Interpolated target data to model grid:")
    print(f"  Original points: {len(orig_depths)} → Model grid points: {len(interp_depths)}")
    print(f"  Depth range: {interp_depths.min():.1f} - {interp_depths.max():.1f} cm (step: {depth_step:.1f} cm)")
    print(f"  Uncertainty factor applied: {interp_uncertainty_factor:.2f} (accounts for interpolation)")
    
    return interp_data

def interpolate_model_to_target_depths(model_depths: np.ndarray, 
                                     model_values: np.ndarray,
                                     target_depths: np.ndarray,
                                     method: str = 'linear') -> np.ndarray:
    """
    Interpolate model output to target data depths
    
    Args:
        model_depths: Model depth nodes (cm)
        model_values: Model values at depth nodes
        target_depths: Target depth points for interpolation
        method: Interpolation method ('linear', 'cubic')
        
    Returns:
        Interpolated values at target depths
        
    Raises:
        ValueError: If arrays have incompatible shapes
    """
    if len(model_depths) != len(model_values):
        raise ValueError("Model depths and values must have same length")
    
    # Check depth range compatibility
    target_min, target_max = target_depths.min(), target_depths.max()
    model_min, model_max = model_depths.min(), model_depths.max()
    
    if target_min < model_min or target_max > model_max:
        print(f"Warning: Target depth range [{target_min:.1f}, {target_max:.1f}] cm "
              f"extends beyond model range [{model_min:.1f}, {model_max:.1f}] cm")
    
    # Create interpolation function
    f = interp1d(model_depths, model_values, kind=method, 
                 fill_value='extrapolate', assume_sorted=True)
    
    return f(target_depths)

def normalize_parameters(params: np.ndarray, bounds: List[Tuple[float, float]]) -> np.ndarray:
    """
    Normalize parameters to [0, 1] range for optimization
    
    Args:
        params: Parameter values in physical units
        bounds: List of (min, max) bounds for each parameter
        
    Returns:
        Normalized parameters in [0, 1] range
    """
    bounds_array = np.array(bounds)
    return (params - bounds_array[:, 0]) / (bounds_array[:, 1] - bounds_array[:, 0])

def denormalize_parameters(normalized_params: np.ndarray, 
                          bounds: List[Tuple[float, float]]) -> np.ndarray:
    """
    Convert normalized parameters back to physical ranges
    
    Args:
        normalized_params: Normalized parameters in [0, 1] range
        bounds: List of (min, max) bounds for each parameter
        
    Returns:
        Parameters in physical units
    """
    bounds_array = np.array(bounds)
    return normalized_params * (bounds_array[:, 1] - bounds_array[:, 0]) + bounds_array[:, 0]

def calculate_residual_statistics(residuals: np.ndarray, target_values: np.ndarray = None) -> Dict[str, float]:
    """
    Calculate comprehensive residual statistics
    
    Args:
        residuals: Array of residual values (target - model)
        target_values: Array of target values for R-squared calculation (optional)
        
    Returns:
        Dictionary with residual statistics
    """
    residuals = np.asarray(residuals)
    
    stats = {
        'rmse': np.sqrt(np.mean(residuals**2)),
        'mae': np.mean(np.abs(residuals)),
        'max_absolute_error': np.max(np.abs(residuals)),
        'mean_bias': np.mean(residuals),
        'std_residuals': np.std(residuals)
    }
    
    # Calculate R-squared if target values provided
    if target_values is not None:
        target_values = np.asarray(target_values)
        ss_res = np.sum(residuals**2)  # Sum of squared residuals
        ss_tot = np.sum((target_values - np.mean(target_values))**2)  # Total sum of squares
        
        if ss_tot > 0:
            stats['r_squared'] = 1 - (ss_res / ss_tot)
        else:
            stats['r_squared'] = np.nan  # Undefined if no variance in target
    
    return stats

def create_parameter_mapping() -> Dict[str, str]:
    """
    Create mapping between fitting parameter names and config paths
    
    Returns:
        Dictionary mapping parameter names to configuration paths
    """
    return {
        # Atmospheric parameters
        'relative_humidity': 'atmospheric.relative_humidity',
        'temperature': 'atmospheric.mean_air_temperature', 
        'wind_speed': 'atmospheric.wind_speed',
        'd18O_rain': 'atmospheric.d18O_rain',
        'D_prime_17O_rain': 'atmospheric.D_prime_17O_rain',
        'd18O_vapor': 'atmospheric.d18O_vapor',
        'D_prime_17O_vapor': 'atmospheric.D_prime_17O_vapor',
        
        # Physical parameters
        'porosity': 'soil.total_porosity',
        'tortuosity': 'soil.tortuosity',
        'theta_diff': 'constants.theta_diff',
        'water_threshold': 'soil.water_content_threshold',
        
        # Numerical parameters
        'depth': 'soil.depth',
        'depth_step': 'numerical.depth_step',
        'timestep_seconds': 'numerical.timestep_seconds',
        'timestep_multiplier': 'numerical.timestep_multiplier'
    }

def validate_parameter_bounds(bounds: Dict[str, Tuple[float, float]]) -> bool:
    """
    Validate that parameter bounds are physically reasonable
    
    Args:
        bounds: Dictionary of parameter bounds
        
    Returns:
        True if all bounds are valid
        
    Raises:
        ValueError: If bounds are invalid or unphysical
    """
    param_limits = {
        'relative_humidity': (0.1, 99.9),
        'temperature': (-50.0, 60.0),
        'wind_speed': (0.01, 50.0),
        'd18O_rain': (-50.0, 10.0),
        'D_prime_17O_rain': (-200.0, 500.0),
        'd18O_vapor': (-50.0, 10.0),
        'D_prime_17O_vapor': (-200.0, 500.0),
        'porosity': (0.01, 0.99),
        'tortuosity': (0.01, 1.0)
    }
    
    for param, (min_val, max_val) in bounds.items():
        if param in param_limits:
            phys_min, phys_max = param_limits[param]
            if min_val < phys_min or max_val > phys_max:
                raise ValueError(f"Parameter {param} bounds [{min_val}, {max_val}] "
                               f"outside physical limits [{phys_min}, {phys_max}]")
            if min_val >= max_val:
                raise ValueError(f"Parameter {param} min bound >= max bound")
    
    return True

def format_parameter_value(param_name: str, value: float) -> str:
    """
    Format parameter value for display with appropriate precision
    
    Args:
        param_name: Name of parameter
        value: Parameter value
        
    Returns:
        Formatted string representation
    """
    # Define units and precision for each parameter
    param_info = {
        'relative_humidity': ('%.1f %%', value),
        'temperature': ('%.2f °C', value),
        'wind_speed': ('%.2f m/s', value),
        'd18O_rain': ('%.2f ‰', value),
        'D_prime_17O_rain': ('%.1f per meg', value),
        'd18O_vapor': ('%.2f ‰', value),
        'D_prime_17O_vapor': ('%.1f per meg', value),
        'porosity': ('%.3f', value),
        'tortuosity': ('%.3f', value)
    }
    
    if param_name in param_info:
        format_str, val = param_info[param_name]
        return format_str % val
    else:
        return f'{value:.4g}'

def calculate_combined_residual(d18O_residuals: np.ndarray, 
                               D17O_residuals: np.ndarray,
                               weights: Dict[str, float] = None,
                               d18O_uncertainties: np.ndarray = None,
                               D17O_uncertainties: np.ndarray = None) -> float:
    """
    Calculate weighted combination of d18O and D17O residuals with proper uncertainty weighting
    
    Args:
        d18O_residuals: δ18O residuals (model - target)
        D17O_residuals: Δ'17O residuals (model - target)  
        weights: Relative weights between d18O and D17O (for balancing isotope systems)
        d18O_uncertainties: Measurement uncertainties for δ18O data points (optional)
        D17O_uncertainties: Measurement uncertainties for Δ'17O data points (optional)
        
    Returns:
        Combined chi-squared or weighted SSE value
        
    Notes:
        If uncertainties are provided, calculates chi-squared: Σ((model-data)/σ)²
        Otherwise falls back to weighted sum of squared errors
    """
    if weights is None:
        weights = {'d18O': 1.0, 'D17O': 1.0}
    
    # Calculate chi-squared if uncertainties are available
    if d18O_uncertainties is not None and D17O_uncertainties is not None:
        # Chi-squared calculation: Σ((model - data) / uncertainty)²
        d18O_chi2 = np.sum((d18O_residuals / d18O_uncertainties)**2)
        D17O_chi2 = np.sum((D17O_residuals / D17O_uncertainties)**2)
        
        # Combine chi-squared values with relative weights
        total_residual = (weights.get('d18O', 1.0) * d18O_chi2 + 
                         weights.get('D17O', 1.0) * D17O_chi2)
                         
    else:
        # Fallback to simple weighted sum of squared errors
        d18O_sse = np.sum(d18O_residuals**2)
        D17O_sse = np.sum(D17O_residuals**2)
        
        # Weighted combination
        total_residual = (weights.get('d18O', 1.0) * d18O_sse + 
                         weights.get('D17O', 1.0) * D17O_sse)
    
    return total_residual

def validate_model_results(results: Dict[str, Any]) -> bool:
    """
    Validate that model results contain required fields
    
    Args:
        results: Model results dictionary
        
    Returns:
        True if results are valid
        
    Raises:
        ValueError: If required fields are missing
    """
    required_fields = [
        'depth_nodes', 'times_days', 'd18O', 'delta_prime'
    ]
    
    for field in required_fields:
        if field not in results:
            raise ValueError(f"Model results missing required field: {field}")
    
    # Check array shapes are consistent  
    depth_nodes = results['depth_nodes']
    times = results['times_days']
    d18O = results['d18O']
    delta_prime = results['delta_prime']
    
    # Arrays should be (time, depth) format
    if d18O.shape != (len(times), len(depth_nodes)):
        raise ValueError(f"d18O array shape {d18O.shape} inconsistent with "
                        f"times {len(times)} and depth nodes {len(depth_nodes)}")
    
    if delta_prime.shape != (len(times), len(depth_nodes)):
        raise ValueError(f"delta_prime array shape {delta_prime.shape} inconsistent with "
                        f"times {len(times)} and depth nodes {len(depth_nodes)}")
    
    return True

def evaluate_model_within_uncertainty_rectangles(model_depths: np.ndarray,
                                               model_d18O: np.ndarray, 
                                               model_D17O: np.ndarray,
                                               target_data: pd.DataFrame) -> Dict[str, Any]:
    """
    Lenient evaluation: Model passes if ANY model point within depth range 
    has EITHER isotope value within uncertainty bounds for ALL data points
    
    Args:
        model_depths: Model depth array (cm)
        model_d18O: Model δ18O values at model depths (‰)
        model_D17O: Model Δ'17O values at model depths (per meg)
        target_data: DataFrame with target data including uncertainties
        
    Returns:
        Dict with:
            'within_bounds': bool - True if model passes ALL data points
            'point_compliance': array - Compliance status for each data point
            'compliance_details': list - Detailed compliance info per point
            'violation_summary': list - Summary of violations (if any)
    """
    
    results = {
        'within_bounds': True,
        'point_compliance': [],
        'compliance_details': [],
        'violation_summary': []
    }
    
    for i, row in target_data.iterrows():
        target_depth = row['depth']
        depth_unc = row['depth_uncertainty']
        target_d18O = row['d18O']
        d18O_unc = row['d18O_uncertainty']
        target_D17O = row['D17O']
        D17O_unc = row['D17O_uncertainty']
        
        # Define depth range for this data point
        depth_min = target_depth - depth_unc
        depth_max = target_depth + depth_unc
        
        # Find model depths within the uncertainty range
        depth_mask = (model_depths >= depth_min) & (model_depths <= depth_max)
        
        point_compliant = False
        compliance_detail = {
            'point_index': i,
            'target_depth': target_depth,
            'depth_range': (depth_min, depth_max),
            'n_model_points_in_range': np.sum(depth_mask),
            'd18O_matches': [],
            'D17O_matches': [],
            'compliant_model_points': []
        }
        
        if np.any(depth_mask):
            # Check model points within depth range
            relevant_depths = model_depths[depth_mask]
            relevant_d18O = model_d18O[depth_mask]
            relevant_D17O = model_D17O[depth_mask]
            
            # Check each model point in depth range
            for j, (depth, d18O_val, D17O_val) in enumerate(zip(relevant_depths, relevant_d18O, relevant_D17O)):
                d18O_within = abs(d18O_val - target_d18O) <= d18O_unc
                D17O_within = abs(D17O_val - target_D17O) <= D17O_unc
                
                # LENIENT CRITERIA: Either isotope within bounds
                if d18O_within or D17O_within:
                    point_compliant = True
                    compliance_detail['compliant_model_points'].append({
                        'model_depth': depth,
                        'model_d18O': d18O_val,
                        'model_D17O': D17O_val,
                        'd18O_within': d18O_within,
                        'D17O_within': D17O_within
                    })
                
                if d18O_within:
                    compliance_detail['d18O_matches'].append(j)
                if D17O_within:
                    compliance_detail['D17O_matches'].append(j)
        
        else:
            # No model points in depth range - interpolate to target depth
            if len(model_depths) >= 2:  # Need at least 2 points for interpolation
                model_d18O_interp = np.interp(target_depth, model_depths, model_d18O)
                model_D17O_interp = np.interp(target_depth, model_depths, model_D17O)
                
                d18O_within = abs(model_d18O_interp - target_d18O) <= d18O_unc
                D17O_within = abs(model_D17O_interp - target_D17O) <= D17O_unc
                
                # LENIENT CRITERIA: Either isotope within bounds
                if d18O_within or D17O_within:
                    point_compliant = True
                    compliance_detail['compliant_model_points'].append({
                        'model_depth': target_depth,
                        'model_d18O': model_d18O_interp,
                        'model_D17O': model_D17O_interp,
                        'd18O_within': d18O_within,
                        'D17O_within': D17O_within,
                        'interpolated': True
                    })
        
        results['point_compliance'].append(point_compliant)
        results['compliance_details'].append(compliance_detail)
        
        if not point_compliant:
            results['within_bounds'] = False
            results['violation_summary'].append({
                'point_index': i,
                'target_depth': target_depth,
                'target_d18O': target_d18O,
                'target_D17O': target_D17O,
                'reason': 'No model points within depth range have either isotope within bounds'
            })
    
    results['point_compliance'] = np.array(results['point_compliance'])
    results['total_compliant_points'] = np.sum(results['point_compliance'])
    results['compliance_rate'] = results['total_compliant_points'] / len(target_data)
    
    return results

def create_fitting_summary(results: 'ParameterFittingResults') -> str:
    """
    Create formatted summary of fitting results
    
    Args:
        results: Parameter fitting results object
        
    Returns:
        Formatted summary string
    """
    summary_lines = []
    
    summary_lines.append("PARAMETER FITTING SUMMARY")
    summary_lines.append("=" * 50)
    
    # Optimization results
    summary_lines.append(f"Success: {'✓' if results.optimization_success else '✗'}")
    summary_lines.append(f"Best Residual: {results.best_fit_residual:.6e}")
    summary_lines.append(f"Function Evaluations: {results.n_evaluations}")
    summary_lines.append("")
    
    # Best-fit parameters
    summary_lines.append("Best-Fit Parameters:")
    summary_lines.append("-" * 25)
    
    for param, value in results.best_fit_params.items():
        formatted_value = format_parameter_value(param, value)
        summary_lines.append(f"  {param:20s}: {formatted_value}")
    
    # Uncertainties if available
    if results.parameter_uncertainties:
        summary_lines.append("")
        summary_lines.append("Parameter Uncertainties (95% CI):")
        summary_lines.append("-" * 35)
        
        for param, (lower, upper) in results.parameter_uncertainties.items():
            best_val = results.best_fit_params[param]
            summary_lines.append(f"  {param:20s}: {best_val:10.4g} [{lower:10.4g}, {upper:10.4g}]")
    
    return "\n".join(summary_lines)