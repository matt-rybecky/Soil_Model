#!/usr/bin/env python3
"""
Test Enhanced Uncertainty Analysis with Depth Uncertainty Support
================================================================

Test the new rectangle-based uncertainty analysis implementation including:
1. Enhanced data loading with depth uncertainties
2. Rectangle-based model compliance evaluation
3. Comprehensive uncertainty data saving
4. Error bar visualization
"""

import numpy as np
from pathlib import Path
import pandas as pd
from config_manager import ModelConfiguration, ParameterFittingConfig
from parameter_fitting import SoilParameterFitter
import matplotlib.pyplot as plt

def create_test_target_data_with_uncertainties():
    """Create test target data file with all uncertainty columns"""
    
    # Create realistic test data
    test_data = pd.DataFrame({
        'depth': [0.5, 1.5, 3.0, 5.0, 8.0],
        'd18O': [-8.2, -7.8, -6.5, -5.1, -3.8],
        'D17O': [45.0, 38.0, 25.0, 15.0, 8.0],
        'depth_uncertainty': [0.3, 0.3, 0.5, 0.5, 0.8],
        'd18O_uncertainty': [0.3, 0.4, 0.5, 0.6, 0.7],
        'D17O_uncertainty': [8.0, 10.0, 12.0, 15.0, 18.0]
    })
    
    # Save test data
    test_file = Path("PROFILE_DATA") / "test_with_uncertainties.csv"
    test_file.parent.mkdir(exist_ok=True)
    test_data.to_csv(test_file, index=False)
    
    print(f"Created test target data: {test_file}")
    print(test_data.to_string(index=False))
    
    return test_file

def test_enhanced_uncertainty_pipeline():
    """Test the complete enhanced uncertainty analysis pipeline"""
    
    print("=" * 80)
    print("Testing Enhanced Uncertainty Analysis Pipeline")
    print("=" * 80)
    
    try:
        # Step 1: Create test data with uncertainties
        print("\n1. Creating test target data with uncertainties...")
        target_file = create_test_target_data_with_uncertainties()
        
        # Step 2: Setup configuration
        print("\n2. Setting up configuration...")
        config = ModelConfiguration()
        
        # Create fitting configuration for testing
        fitting_config = ParameterFittingConfig()
        # Fit only 2 parameters for speed
        fitting_config.fit_relative_humidity = True
        fitting_config.fit_temperature = True
        fitting_config.fit_wind_speed = False
        fitting_config.fit_d18O_rain = False
        fitting_config.fit_D_prime_17O_rain = False
        fitting_config.fit_d18O_vapor = False
        fitting_config.fit_D_prime_17O_vapor = False
        fitting_config.fit_porosity = False
        fitting_config.fit_tortuosity = False
        
        # Small but meaningful population for testing
        fitting_config.max_iterations = 20
        fitting_config.population_size = 12
        fitting_config.n_workers = 1
        fitting_config.enable_uncertainty_analysis = True
        fitting_config.relative_improvement_threshold = 1e-3
        
        print(f"   Max iterations: {fitting_config.max_iterations}")
        print(f"   Population size: {fitting_config.population_size}")
        print(f"   Parameters to fit: relative_humidity, temperature")
        
        # Step 3: Initialize parameter fitter
        print("\n3. Initializing parameter fitter with enhanced uncertainty support...")
        fitter = SoilParameterFitter(config, target_file, fitting_config)
        print(f"   ✓ Fitter initialized for {len(fitter.active_params)} parameters")
        
        # Check that target data has uncertainties loaded
        print(f"   Target data columns: {list(fitter.target_data.columns)}")
        print(f"   Depth uncertainty range: {fitter.target_data['depth_uncertainty'].min():.1f} - {fitter.target_data['depth_uncertainty'].max():.1f} cm")
        
        # Step 4: Run optimization with enhanced tracking
        print("\n4. Running optimization with rectangle-based uncertainty analysis...")
        
        def progress_callback(n_eval, current_residual, best_residual):
            print(f"   Eval {n_eval:2d}: current={current_residual:.2e}, best={best_residual:.2e}")
        
        results = fitter.run_optimization(progress_callback)
        
        # Step 5: Verify enhanced uncertainty analysis results
        print("\n5. Verifying enhanced uncertainty analysis results...")
        
        if results.parameter_uncertainties:
            print("   ✓ Parameter uncertainties calculated using rectangle-based filtering")
            for param, (lower, upper) in results.parameter_uncertainties.items():
                best_val = results.best_fit_params[param]
                print(f"     {param}: {best_val:.3f} [{lower:.3f}, {upper:.3f}]")
        else:
            print("   ❌ No parameter uncertainties found")
        
        # Check for additional uncertainty data
        if hasattr(results, 'uncertainty_data') and results.uncertainty_data:
            uncertainty_data = results.uncertainty_data
            print("   ✓ Comprehensive uncertainty data available")
            print(f"     Compliant evaluations: {uncertainty_data['n_compliant_samples']}")
            print(f"     Compliance rate: {uncertainty_data['compliance_rate']*100:.1f}%")
            
            # Test visualization
            print("\n6. Testing enhanced visualization...")
            from plotting_utils import create_uncertainty_comparison_plot
            
            try:
                fig = create_uncertainty_comparison_plot(uncertainty_data, fitter.target_data)
                
                # Save visualization
                viz_file = Path("uncertainty_analysis_test.png")
                fig.savefig(viz_file, dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                print(f"   ✓ Uncertainty visualization saved: {viz_file}")
                
            except Exception as e:
                print(f"   ❌ Visualization failed: {e}")
        
        # Step 6: Verify comprehensive data saving
        print("\n7. Verifying comprehensive data saving...")
        
        uncertainty_dir = Path("UNCERTAINTY_RESULTS")
        if uncertainty_dir.exists():
            saved_files = list(uncertainty_dir.glob("*"))
            if saved_files:
                print(f"   ✓ Comprehensive uncertainty data saved:")
                for file in sorted(saved_files):
                    print(f"     {file.name}")
            else:
                print("   ❌ No uncertainty files found")
        else:
            print("   ❌ UNCERTAINTY_RESULTS directory not found")
        
        # Step 7: Final summary
        print("\n8. Enhanced Pipeline Test Summary:")
        print("=" * 60)
        
        success_indicators = [
            ("Target data with uncertainties loaded", 'depth_uncertainty' in fitter.target_data.columns),
            ("Rectangle-based uncertainty analysis", results.parameter_uncertainties is not None),
            ("Comprehensive data saving", uncertainty_dir.exists()),
            ("Enhanced visualization", Path("uncertainty_analysis_test.png").exists()),
            ("Optimization successful", results.optimization_success)
        ]
        
        all_passed = True
        for test_name, passed in success_indicators:
            status = "✓ PASS" if passed else "❌ FAIL"
            print(f"   {status}: {test_name}")
            if not passed:
                all_passed = False
        
        print("=" * 60)
        if all_passed:
            print("🎉 ALL TESTS PASSED! Enhanced uncertainty pipeline is working correctly.")
        else:
            print("⚠️ Some tests failed. Please check the issues above.")
        
        return all_passed
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_enhanced_uncertainty_pipeline()
    exit(0 if success else 1)