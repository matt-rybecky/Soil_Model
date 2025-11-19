"""
Quick Optimization Test
======================

Test the parameter fitting optimization with a very short run.
"""

import numpy as np
from pathlib import Path
from config_manager import ModelConfiguration, ParameterFittingConfig
from parameter_fitting import SoilParameterFitter

def quick_optimization_test():
    print("Quick Optimization Test")
    print("=" * 30)
    
    # Load configuration and target data
    config = ModelConfiguration()
    data_files = list(Path("PROFILE_DATA").glob("*.csv"))
    target_file = data_files[0]
    print(f"Using target data: {target_file.name}")
    
    # Create minimal fitting configuration
    fitting_config = ParameterFittingConfig()
    fitting_config.fit_relative_humidity = True
    fitting_config.fit_temperature = False
    fitting_config.fit_porosity = False
    fitting_config.fit_tortuosity = False
    fitting_config.fit_wind_speed = False
    fitting_config.fit_d18O_rain = False
    fitting_config.fit_D_prime_17O_rain = False
    fitting_config.fit_d18O_vapor = False
    fitting_config.fit_D_prime_17O_vapor = False
    fitting_config.max_iterations = 3  # Very short
    fitting_config.population_size = 5  # Small population
    fitting_config.n_workers = 1  # No multiprocessing
    fitting_config.enable_uncertainty_analysis = False
    
    try:
        fitter = SoilParameterFitter(config, target_file, fitting_config)
        print(f"✓ Fitter initialized for parameter: {fitter.active_params[0]}")
        
        def progress_callback(n_eval, current_residual, best_residual):
            print(f"  Evaluation {n_eval}: best = {best_residual:.2e}")
        
        print("Running short optimization...")
        results = fitter.run_optimization(progress_callback)
        
        print("✓ Optimization completed!")
        print(f"  Success: {results.optimization_success}")
        print(f"  Best residual: {results.best_fit_residual:.2e}")
        print(f"  Evaluations: {results.n_evaluations}")
        print(f"  Best humidity: {results.best_fit_params['relative_humidity']:.1f}%")
        
        return True
        
    except Exception as e:
        print(f"❌ Optimization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = quick_optimization_test()
    if success:
        print("\n🎉 Optimization test PASSED!")
        print("Parameter fitting system is working correctly.")
    else:
        print("\n❌ Optimization test FAILED.")