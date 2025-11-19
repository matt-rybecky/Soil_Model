"""
Quick Test of Parameter Fitting
===============================

A quick test to verify core functionality works.
"""

import numpy as np
from pathlib import Path
from config_manager import ModelConfiguration, ParameterFittingConfig
from parameter_fitting import SoilParameterFitter
from fitting_utils import load_target_data

def quick_test():
    print("Quick Parameter Fitting Test")
    print("=" * 40)
    
    # Load configuration and target data
    config = ModelConfiguration()
    data_files = list(Path("PROFILE_DATA").glob("*.csv"))
    if not data_files:
        print("❌ No target data files found")
        return False
    
    target_file = data_files[0]
    print(f"Using target data: {target_file.name}")
    
    # Create simple fitting configuration
    fitting_config = ParameterFittingConfig()
    fitting_config.fit_relative_humidity = True
    fitting_config.fit_temperature = False  # Only fit one parameter for speed
    fitting_config.fit_porosity = False
    fitting_config.fit_tortuosity = False
    fitting_config.fit_wind_speed = False
    fitting_config.fit_d18O_rain = False
    fitting_config.fit_D_prime_17O_rain = False
    fitting_config.fit_d18O_vapor = False
    fitting_config.fit_D_prime_17O_vapor = False
    fitting_config.max_iterations = 3  # Very short test
    fitting_config.n_workers = 1
    fitting_config.enable_uncertainty_analysis = False
    
    try:
        # Initialize fitter
        fitter = SoilParameterFitter(config, target_file, fitting_config)
        print(f"✓ Fitter initialized with parameter: {fitter.active_params}")
        
        # Test single model evaluation
        test_params = np.array([50.0])  # 50% humidity
        residual = fitter._objective_function(test_params)
        
        if residual == 1e10:
            print("❌ Model evaluation failed (returned penalty value)")
            return False
        
        print(f"✓ Model evaluation successful, residual: {residual:.2e}")
        
        # Test configuration update
        config_updated = fitter._update_config_with_parameters(test_params)
        print(f"✓ Configuration update successful")
        print(f"  Updated humidity: {config_updated.atmospheric.relative_humidity}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = quick_test()
    if success:
        print("\n🎉 Quick test PASSED! Core functionality is working.")
    else:
        print("\n❌ Quick test FAILED.")