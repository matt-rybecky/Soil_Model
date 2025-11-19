#!/usr/bin/env python3
"""
Test DE-Based Uncertainty Analysis Pipeline
==========================================

Complete test to verify that:
1. Model outputs are stored during DE optimization
2. DE-based uncertainty analysis works correctly
3. Results are saved in the correct format
4. All necessary data is present for uncertainty analysis
"""

import numpy as np
from pathlib import Path
from config_manager import ModelConfiguration, ParameterFittingConfig
from parameter_fitting import SoilParameterFitter

def test_de_uncertainty_pipeline():
    print("="*80)
    print("Testing DE-Based Uncertainty Analysis Pipeline")
    print("="*80)
    
    try:
        # Step 1: Setup configuration
        print("\n1. Setting up configuration...")
        config = ModelConfiguration()
        
        # Find target data file
        data_files = list(Path("PROFILE_DATA").glob("*.csv"))
        if not data_files:
            raise FileNotFoundError("No CSV files found in PROFILE_DATA directory")
        
        target_file = data_files[0]
        print(f"   Using target data: {target_file.name}")
        
        # Create fitting configuration for quick testing
        fitting_config = ParameterFittingConfig()
        # Fit only relative humidity for speed
        fitting_config.fit_relative_humidity = True
        fitting_config.fit_temperature = False
        fitting_config.fit_wind_speed = False
        fitting_config.fit_d18O_rain = False
        fitting_config.fit_D_prime_17O_rain = False
        fitting_config.fit_d18O_vapor = False
        fitting_config.fit_D_prime_17O_vapor = False
        fitting_config.fit_porosity = False
        fitting_config.fit_tortuosity = False
        
        # Small but meaningful population for testing
        fitting_config.max_iterations = 15  # Enough to get diverse samples
        fitting_config.population_size = 8   # Small population
        fitting_config.n_workers = 1        # Single worker to avoid complexity
        fitting_config.enable_uncertainty_analysis = True
        fitting_config.uncertainty_samples = 50  # Not used for DE-based analysis
        fitting_config.relative_improvement_threshold = 1e-4  # May converge early
        
        print(f"   Max iterations: {fitting_config.max_iterations}")
        print(f"   Population size: {fitting_config.population_size}")
        print(f"   Parameters to fit: relative_humidity only")
        
        # Step 2: Initialize parameter fitter
        print("\n2. Initializing parameter fitter...")
        fitter = SoilParameterFitter(config, target_file, fitting_config)
        print(f"   ✓ Fitter initialized for {len(fitter.active_params)} parameters")
        
        # Step 3: Run optimization with debug tracking
        print("\n3. Running optimization with data storage tracking...")
        
        def progress_callback(n_eval, current_residual, best_residual):
            print(f"   Eval {n_eval:2d}: current={current_residual:.2e}, best={best_residual:.2e}")
        
        results = fitter.run_optimization(progress_callback)
        
        # Step 4: Verify data storage
        print("\n4. Verifying data storage during optimization...")
        
        total_evals = len(fitter.evaluation_history)
        evals_with_outputs = len([e for e in fitter.evaluation_history if 'model_outputs' in e])
        
        print(f"   Total evaluations: {total_evals}")
        print(f"   Evaluations with stored outputs: {evals_with_outputs}")
        print(f"   Storage success rate: {evals_with_outputs/total_evals*100:.1f}%")
        
        if evals_with_outputs == 0:
            raise RuntimeError("❌ No model outputs were stored!")
        
        # Check a few stored outputs
        stored_eval = None
        for eval_record in fitter.evaluation_history:
            if 'model_outputs' in eval_record:
                stored_eval = eval_record
                break
        
        if stored_eval:
            print(f"   Sample stored output shapes:")
            print(f"     d18O: {stored_eval['model_outputs']['d18O'].shape}")
            print(f"     D17O: {stored_eval['model_outputs']['D17O'].shape}")
            print(f"     depths: {stored_eval['model_outputs']['depths'].shape}")
        
        # Step 5: Verify uncertainty analysis results
        print("\n5. Verifying uncertainty analysis results...")
        
        if results.parameter_uncertainties:
            print("   ✓ Parameter uncertainties calculated")
            for param, (lower, upper) in results.parameter_uncertainties.items():
                best_val = results.best_fit_params[param]
                print(f"     {param}: {best_val:.3f} [{lower:.3f}, {upper:.3f}]")
        else:
            print("   ❌ No parameter uncertainties found")
        
        if results.prediction_bands:
            print("   ✓ Prediction bands calculated")
            for key, band in results.prediction_bands.items():
                if hasattr(band, 'shape'):
                    print(f"     {key}: shape {band.shape}")
        else:
            print("   ❌ No prediction bands found")
        
        if results.sensitivity_indices:
            print("   ✓ Sensitivity indices calculated")
            for param, sensitivity in results.sensitivity_indices.items():
                print(f"     {param}: {sensitivity:.3f}")
        else:
            print("   ❌ No sensitivity indices found")
        
        # Step 6: Verify file saving
        print("\n6. Verifying file saving...")
        
        fitting_results_dir = Path("FITTING_RESULTS")
        if fitting_results_dir.exists():
            saved_files = list(fitting_results_dir.glob("*.json"))
            if saved_files:
                latest_file = max(saved_files, key=lambda f: f.stat().st_mtime)
                print(f"   ✓ Results saved to: {latest_file}")
                
                # Quick validation of saved file
                import json
                with open(latest_file) as f:
                    saved_data = json.load(f)
                
                print(f"   File contents:")
                print(f"     Metadata keys: {list(saved_data.get('metadata', {}).keys())}")
                print(f"     Evaluations: {len(saved_data.get('evaluations', []))}")
                print(f"     Target data depths: {len(saved_data.get('target_data', {}).get('depths', []))}")
                
                evals_with_preds = sum(1 for e in saved_data.get('evaluations', []) 
                                     if 'model_predictions' in e)
                print(f"     Evaluations with predictions: {evals_with_preds}")
                
            else:
                print("   ❌ No JSON result files found")
        else:
            print("   ❌ FITTING_RESULTS directory not found")
        
        # Step 7: Summary
        print("\n7. Test Summary:")
        print("="*60)
        
        success_indicators = [
            ("Data storage during optimization", evals_with_outputs > 0),
            ("Uncertainty analysis completed", results.parameter_uncertainties is not None),
            ("Prediction bands calculated", results.prediction_bands is not None),
            ("Results saved to file", fitting_results_dir.exists() and list(fitting_results_dir.glob("*.json"))),
            ("Optimization successful", results.optimization_success or results.stopped_early == False)
        ]
        
        all_passed = True
        for test_name, passed in success_indicators:
            status = "✓ PASS" if passed else "❌ FAIL"
            print(f"   {status}: {test_name}")
            if not passed:
                all_passed = False
        
        print("="*60)
        if all_passed:
            print("🎉 ALL TESTS PASSED! DE-based uncertainty pipeline is working correctly.")
        else:
            print("⚠️ Some tests failed. Please check the issues above.")
        
        return all_passed
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_de_uncertainty_pipeline()
    exit(0 if success else 1)