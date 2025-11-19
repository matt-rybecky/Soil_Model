"""
Test Parameter Fitting Implementation
=====================================

Test script to verify the parameter fitting system works correctly.
This will test the core functionality without the GUI.

Author: Parameter Fitting Implementation for Soil Evaporation Research
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from config_manager import ModelConfiguration, ParameterFittingConfig, load_config
from parameter_fitting import SoilParameterFitter
from fitting_utils import load_target_data

def test_basic_functionality():
    """Test basic parameter fitting functionality"""
    print("=" * 60)
    print("TESTING PARAMETER FITTING IMPLEMENTATION")
    print("=" * 60)
    
    # 1. Test configuration system
    print("\n1. Testing configuration system...")
    try:
        config = load_config()
        fitting_config = ParameterFittingConfig()
        print("   ✓ Configuration system working")
        print(f"   - Default max iterations: {fitting_config.max_iterations}")
        print(f"   - Default workers: {fitting_config.n_workers}")
        print(f"   - Default uncertainty samples: {fitting_config.uncertainty_samples}")
    except Exception as e:
        print(f"   ❌ Configuration failed: {e}")
        return False
    
    # 2. Test target data loading
    print("\n2. Testing target data loading...")
    try:
        # Find a test data file
        data_files = list(Path("PROFILE_DATA").glob("*.csv"))
        if not data_files:
            print("   ❌ No CSV files found in PROFILE_DATA directory")
            return False
        
        test_file = data_files[0]
        target_data = load_target_data(test_file)
        print(f"   ✓ Loaded target data from {test_file.name}")
        print(f"   - {len(target_data)} depth points")
        print(f"   - Depth range: {target_data['depth'].min():.1f} - {target_data['depth'].max():.1f} cm")
        print(f"   - δ18O range: {target_data['d18O'].min():.1f} - {target_data['d18O'].max():.1f} ‰")
        print(f"   - D17O range: {target_data['D17O'].min():.1f} - {target_data['D17O'].max():.1f} per meg")
        
    except Exception as e:
        print(f"   ❌ Target data loading failed: {e}")
        return False
    
    # 3. Test parameter fitter initialization
    print("\n3. Testing parameter fitter initialization...")
    try:
        # Create a simple fitting configuration for testing
        fitting_config = ParameterFittingConfig()
        
        # Select only a few parameters for quick testing
        fitting_config.fit_relative_humidity = True
        fitting_config.fit_temperature = True
        fitting_config.fit_porosity = True
        fitting_config.fit_tortuosity = False  # Disable some for speed
        fitting_config.fit_wind_speed = False
        fitting_config.fit_d18O_rain = False
        fitting_config.fit_D_prime_17O_rain = False
        fitting_config.fit_d18O_vapor = False
        fitting_config.fit_D_prime_17O_vapor = False
        
        # Reduce iterations for testing
        fitting_config.max_iterations = 10
        fitting_config.n_workers = 1  # Avoid multiprocessing issues in test
        fitting_config.enable_uncertainty_analysis = False  # Skip for basic test
        
        fitter = SoilParameterFitter(
            base_config=config,
            target_data_file=test_file,
            fitting_config=fitting_config
        )
        
        print("   ✓ Parameter fitter initialized successfully")
        print(f"   - Fitting parameters: {fitter.active_params}")
        print(f"   - Parameter bounds: {fitter.bounds}")
        
    except Exception as e:
        print(f"   ❌ Parameter fitter initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 4. Test a few model evaluations
    print("\n4. Testing model evaluations...")
    try:
        # Test objective function with current parameter values
        current_params = []
        for param in fitter.active_params:
            if param == 'relative_humidity':
                current_params.append(50.0)  # 50% humidity
            elif param == 'temperature':
                current_params.append(25.0)  # 25°C
            elif param == 'porosity':
                current_params.append(0.3)   # 30% porosity
            else:
                # Use middle of bounds for other parameters
                param_idx = fitter.active_params.index(param)
                bounds = fitter.bounds[param_idx]
                current_params.append((bounds[0] + bounds[1]) / 2)
        
        current_params = np.array(current_params)
        
        print("   - Testing objective function with current parameters...")
        residual = fitter._objective_function(current_params)
        print(f"   ✓ Model evaluation successful, residual: {residual:.2e}")
        
        # Test with slightly different parameters
        perturbed_params = current_params * 1.1  # 10% increase
        # Clip to bounds
        for i, (param, bounds) in enumerate(zip(fitter.active_params, fitter.bounds)):
            perturbed_params[i] = np.clip(perturbed_params[i], bounds[0], bounds[1])
        
        print("   - Testing with perturbed parameters...")
        residual2 = fitter._objective_function(perturbed_params)
        print(f"   ✓ Second evaluation successful, residual: {residual2:.2e}")
        
    except Exception as e:
        print(f"   ❌ Model evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 5. Test short optimization run
    print("\n5. Testing optimization (short run)...")
    try:
        def progress_callback(n_eval, current_residual, best_residual):
            if n_eval % 5 == 0 or n_eval <= 3:
                print(f"   - Evaluation {n_eval}: best residual = {best_residual:.2e}")
        
        print("   - Running short optimization (10 iterations)...")
        results = fitter.run_optimization(progress_callback)
        
        print(f"   ✓ Optimization completed!")
        print(f"   - Success: {results.optimization_success}")
        print(f"   - Best residual: {results.best_fit_residual:.2e}")
        print(f"   - Function evaluations: {results.n_evaluations}")
        print("   - Best-fit parameters:")
        for param, value in results.best_fit_params.items():
            print(f"     {param}: {value:.4g}")
        
    except Exception as e:
        print(f"   ❌ Optimization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print(f"\n{'='*60}")
    print("✓ ALL TESTS PASSED! Parameter fitting implementation is working.")
    print(f"{'='*60}")
    return True

def test_with_uncertainty_analysis():
    """Test parameter fitting with uncertainty analysis"""
    print(f"\n{'='*60}")
    print("TESTING UNCERTAINTY ANALYSIS")
    print(f"{'='*60}")
    
    try:
        # Load configuration and data
        config = load_config()
        data_files = list(Path("PROFILE_DATA").glob("*.csv"))
        if not data_files:
            print("❌ No CSV files found in PROFILE_DATA directory")
            return False
        
        test_file = data_files[0]
        
        # Create fitting configuration for uncertainty test
        fitting_config = ParameterFittingConfig()
        
        # Use fewer parameters for faster testing
        fitting_config.fit_relative_humidity = True
        fitting_config.fit_temperature = True
        fitting_config.fit_porosity = False
        fitting_config.fit_tortuosity = False
        fitting_config.fit_wind_speed = False
        fitting_config.fit_d18O_rain = False
        fitting_config.fit_D_prime_17O_rain = False
        fitting_config.fit_d18O_vapor = False
        fitting_config.fit_D_prime_17O_vapor = False
        
        # Reduce sample sizes for testing
        fitting_config.max_iterations = 5
        fitting_config.n_workers = 2
        fitting_config.enable_uncertainty_analysis = True
        fitting_config.uncertainty_samples = 20  # Small for testing
        fitting_config.uncertainty_method = "latin_hypercube"
        
        print(f"1. Setting up fitter with 2 parameters and {fitting_config.uncertainty_samples} uncertainty samples...")
        
        fitter = SoilParameterFitter(
            base_config=config,
            target_data_file=test_file,
            fitting_config=fitting_config
        )
        
        print("2. Running optimization with uncertainty analysis...")
        results = fitter.run_optimization()
        
        print("3. Results summary:")
        print(f"   - Optimization success: {results.optimization_success}")
        print(f"   - Best residual: {results.best_fit_residual:.2e}")
        print(f"   - Parameters fitted: {list(results.best_fit_params.keys())}")
        
        if results.parameter_uncertainties:
            print("4. Parameter uncertainties:")
            for param, (lower, upper) in results.parameter_uncertainties.items():
                best_val = results.best_fit_params[param]
                print(f"   - {param}: {best_val:.4g} [{lower:.4g}, {upper:.4g}]")
        
        if results.sensitivity_indices:
            print("5. Parameter sensitivities:")
            sorted_sens = sorted(results.sensitivity_indices.items(), key=lambda x: x[1], reverse=True)
            for param, sens in sorted_sens:
                print(f"   - {param}: {sens:.4f}")
        
        print(f"\n✓ Uncertainty analysis test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Uncertainty analysis test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_example_plots():
    """Create example plots showing the fitting results"""
    print(f"\n{'='*60}")
    print("CREATING EXAMPLE PLOTS")
    print(f"{'='*60}")
    
    try:
        # Load configuration and data
        config = load_config()
        data_files = list(Path("PROFILE_DATA").glob("*.csv"))
        test_file = data_files[0]
        
        # Quick fitting run for plotting
        fitting_config = ParameterFittingConfig()
        fitting_config.fit_relative_humidity = True
        fitting_config.fit_temperature = True
        fitting_config.fit_porosity = True
        fitting_config.fit_tortuosity = False
        fitting_config.fit_wind_speed = False
        fitting_config.fit_d18O_rain = False
        fitting_config.fit_D_prime_17O_rain = False
        fitting_config.fit_d18O_vapor = False
        fitting_config.fit_D_prime_17O_vapor = False
        fitting_config.max_iterations = 15
        fitting_config.n_workers = 2
        fitting_config.enable_uncertainty_analysis = False
        
        print("Running optimization for plotting example...")
        fitter = SoilParameterFitter(config, test_file, fitting_config)
        results = fitter.run_optimization()
        
        print("Creating comparison plot...")
        fig = fitter.create_comparison_plot(results)
        plt.savefig("parameter_fitting_example.png", dpi=150, bbox_inches='tight')
        print("✓ Saved comparison plot as 'parameter_fitting_example.png'")
        
        print("Creating optimization history plot...")
        fig_hist = fitter.plot_optimization_history()
        plt.savefig("optimization_history_example.png", dpi=150, bbox_inches='tight')
        print("✓ Saved optimization history as 'optimization_history_example.png'")
        
        plt.close('all')  # Close figures to free memory
        
        return True
        
    except Exception as e:
        print(f"❌ Plotting failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("Parameter Fitting Test Suite")
    print("============================")
    
    # Run basic tests
    basic_success = test_basic_functionality()
    
    if basic_success:
        # Test uncertainty analysis if basic tests pass
        uncertainty_success = test_with_uncertainty_analysis()
        
        # Create example plots
        if uncertainty_success:
            plot_success = create_example_plots()
    
    print("\nTest suite completed!")
    if basic_success:
        print("✓ Basic functionality: PASSED")
        if 'uncertainty_success' in locals() and uncertainty_success:
            print("✓ Uncertainty analysis: PASSED") 
            if 'plot_success' in locals() and plot_success:
                print("✓ Plotting examples: PASSED")
        print("\n🎉 Parameter fitting implementation is ready to use!")
    else:
        print("❌ Basic functionality: FAILED")
        print("\n⚠️  Please check the error messages above and fix any issues.")