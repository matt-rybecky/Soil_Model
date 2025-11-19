"""
Historical Parameter Fitting Results Management
==============================================

Comprehensive system for storing, retrieving, and analyzing historical
parameter fitting attempts. Enables comparison between different fits
and additional uncertainty analysis using different methods.

Author: Enhanced Parameter Fitting Implementation for Soil Evaporation Research
"""

import numpy as np
import pandas as pd
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
import hashlib

@dataclass
class HistoricalFitRecord:
    """Complete record of a parameter fitting attempt"""
    
    # Basic identification
    fit_id: str                          # Unique identifier (hash-based)
    timestamp: str                       # ISO format timestamp
    target_data_file: str               # Path to target data file
    target_data_hash: str               # Hash of target data for consistency checking
    
    # Configuration
    fitting_config: Dict[str, Any]      # Complete fitting configuration
    model_config_summary: Dict[str, Any] # Key model configuration parameters
    active_parameters: List[str]        # Parameters that were fitted
    
    # Results
    optimization_success: bool          # Whether optimization succeeded
    best_fit_params: Dict[str, float]   # Best-fit parameter values
    best_fit_residual: float           # Best residual value
    n_evaluations: int                 # Number of function evaluations
    optimization_time: float           # Time taken (seconds)
    
    # Uncertainty analysis
    uncertainty_method: str             # Method used for uncertainty analysis
    parameter_uncertainties: Optional[Dict[str, Tuple[float, float]]] # 95% CI for each parameter
    compliance_rate: Optional[float]    # Fraction of models within uncertainty bounds
    n_compliant_samples: Optional[int]  # Number of compliant model samples
    
    # File references for detailed data
    detailed_results_file: Optional[str]  # JSON file with complete results
    compliant_parameters_file: Optional[str]  # CSV with compliant parameter samples
    model_outputs_file: Optional[str]    # NPZ file with compliant model outputs
    
    # Quality metrics
    residual_statistics: Dict[str, float]  # RMSE, MAE, etc.
    convergence_info: Dict[str, Any]     # Convergence criteria and status
    
    # User annotations
    description: str = ""                # User-provided description
    tags: List[str] = None              # User tags for organization
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []


class HistoricalResultsManager:
    """Manager for historical parameter fitting results"""
    
    def __init__(self, base_directory: Union[str, Path] = "HISTORICAL_RESULTS"):
        """
        Initialize historical results manager
        
        Args:
            base_directory: Base directory for storing historical results
        """
        self.base_dir = Path(base_directory)
        self.base_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.base_dir / "records").mkdir(exist_ok=True)
        (self.base_dir / "data").mkdir(exist_ok=True)
        (self.base_dir / "visualizations").mkdir(exist_ok=True)
        
        # Index file for quick searching
        self.index_file = self.base_dir / "fit_index.json"
        self._load_index()
    
    def _load_index(self):
        """Load the index of all historical fits"""
        if self.index_file.exists():
            with open(self.index_file, 'r') as f:
                self.index = json.load(f)
        else:
            self.index = {
                'fits': {},
                'last_updated': datetime.now().isoformat()
            }
    
    def _save_index(self):
        """Save the index file"""
        self.index['last_updated'] = datetime.now().isoformat()
        with open(self.index_file, 'w') as f:
            json.dump(self.index, f, indent=2, default=str)
    
    def _generate_fit_id(self, target_data_hash: str, config_hash: str, timestamp: str) -> str:
        """Generate unique fit ID based on data, config, and timestamp"""
        combined = f"{target_data_hash}_{config_hash}_{timestamp}"
        return hashlib.md5(combined.encode()).hexdigest()[:12]
    
    def _hash_target_data(self, target_data_file: Path) -> str:
        """Generate hash of target data file for consistency checking"""
        if not target_data_file.exists():
            return "FILE_NOT_FOUND"
        
        # Read file content and hash
        content = target_data_file.read_text()
        return hashlib.md5(content.encode()).hexdigest()[:8]
    
    def _hash_config(self, fitting_config: Dict[str, Any]) -> str:
        """Generate hash of fitting configuration"""
        # Create stable string representation of config
        config_str = json.dumps(fitting_config, sort_keys=True, default=str)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def save_fitting_results(self, fitting_results, fitter, description: str = "", 
                           tags: List[str] = None) -> str:
        """
        Save complete fitting results for historical analysis
        
        Args:
            fitting_results: ParameterFittingResults object
            fitter: SoilParameterFitter object
            description: User description of this fit
            tags: User tags for organization
            
        Returns:
            Unique fit ID for this record
        """
        timestamp = datetime.now().isoformat()
        
        # Generate hashes for uniqueness
        target_data_hash = self._hash_target_data(fitter.target_data_file)
        config_hash = self._hash_config(fitter.fitting_config.to_dict())
        fit_id = self._generate_fit_id(target_data_hash, config_hash, timestamp)
        
        print(f"Saving historical results with ID: {fit_id}")
        
        # Create data directory for this fit
        fit_data_dir = self.base_dir / "data" / fit_id
        fit_data_dir.mkdir(exist_ok=True)
        
        # Save detailed results (JSON)
        detailed_results = {
            'metadata': {
                'fit_id': fit_id,
                'timestamp': timestamp,
                'target_data_file': str(fitter.target_data_file),
                'description': description,
                'tags': tags or []
            },
            'configuration': {
                'fitting_config': fitter.fitting_config.to_dict(),
                'model_config_summary': self._extract_model_config_summary(fitter.base_config),
                'active_parameters': fitter.active_params
            },
            'results': {
                'optimization_success': fitting_results.optimization_success,
                'best_fit_params': fitting_results.best_fit_params,
                'best_fit_residual': fitting_results.best_fit_residual,
                'n_evaluations': fitting_results.n_evaluations,
                'optimization_time': getattr(fitting_results, 'optimization_time', 0.0),
                'parameter_uncertainties': fitting_results.parameter_uncertainties,
                'sensitivity_indices': fitting_results.sensitivity_indices,
                'prediction_bands_available': fitting_results.prediction_bands is not None
            },
            'evaluation_history': []
        }
        
        # Save evaluation history with full data
        compliant_params_data = []
        model_outputs_data = {}
        
        for i, eval_record in enumerate(fitter.evaluation_history):
            if 'model_outputs' not in eval_record:
                continue
                
            # Store evaluation summary
            eval_summary = {
                'evaluation_id': eval_record['evaluation'],
                'parameters': {param: float(eval_record['params'][j]) 
                             for j, param in enumerate(fitter.active_params)},
                'residual': float(eval_record['residual']),
                'is_best': eval_record.get('is_best', False)
            }
            detailed_results['evaluation_history'].append(eval_summary)
            
            # If this is a compliant evaluation, save for additional analysis
            if hasattr(fitting_results, 'uncertainty_data') and fitting_results.uncertainty_data:
                uncertainty_data = fitting_results.uncertainty_data
                compliant_evals = uncertainty_data.get('compliant_evaluations', [])
                
                # Check if this evaluation is in compliant list
                is_compliant = any(ce.get('evaluation') == eval_record['evaluation'] 
                                 for ce in compliant_evals)
                
                if is_compliant:
                    # Add to compliant parameters CSV data
                    compliant_params_data.append({
                        **eval_summary['parameters'],
                        'residual': eval_summary['residual'],
                        'evaluation_id': eval_summary['evaluation_id']
                    })
                    
                    # Add to model outputs NPZ data
                    model_outputs = eval_record['model_outputs']
                    model_outputs_data[f'eval_{eval_summary["evaluation_id"]}_depths'] = model_outputs['depths']
                    model_outputs_data[f'eval_{eval_summary["evaluation_id"]}_d18O'] = model_outputs['d18O']
                    model_outputs_data[f'eval_{eval_summary["evaluation_id"]}_D17O'] = model_outputs['D17O']
                    model_outputs_data[f'eval_{eval_summary["evaluation_id"]}_params'] = eval_record['params']
                    model_outputs_data[f'eval_{eval_summary["evaluation_id"]}_residual'] = eval_record['residual']
        
        # Save files
        detailed_file = fit_data_dir / f"{fit_id}_detailed_results.json"
        with open(detailed_file, 'w') as f:
            json.dump(detailed_results, f, indent=2, default=str)
        
        compliant_params_file = None
        model_outputs_file = None
        
        if compliant_params_data:
            # Save compliant parameters CSV
            compliant_df = pd.DataFrame(compliant_params_data)
            compliant_params_file = fit_data_dir / f"{fit_id}_compliant_parameters.csv"
            compliant_df.to_csv(compliant_params_file, index=False)
            
            # Save model outputs NPZ
            if model_outputs_data:
                model_outputs_file = fit_data_dir / f"{fit_id}_model_outputs.npz"
                np.savez_compressed(model_outputs_file, **model_outputs_data)
        
        # Create historical record
        record = HistoricalFitRecord(
            fit_id=fit_id,
            timestamp=timestamp,
            target_data_file=str(fitter.target_data_file),
            target_data_hash=target_data_hash,
            fitting_config=fitter.fitting_config.to_dict(),
            model_config_summary=self._extract_model_config_summary(fitter.base_config),
            active_parameters=fitter.active_params,
            optimization_success=fitting_results.optimization_success,
            best_fit_params=fitting_results.best_fit_params,
            best_fit_residual=fitting_results.best_fit_residual,
            n_evaluations=fitting_results.n_evaluations,
            optimization_time=getattr(fitting_results, 'optimization_time', 0.0),
            uncertainty_method="rectangle_based_de",
            parameter_uncertainties=fitting_results.parameter_uncertainties,
            compliance_rate=getattr(fitting_results, 'uncertainty_data', {}).get('compliance_rate'),
            n_compliant_samples=getattr(fitting_results, 'uncertainty_data', {}).get('n_compliant_samples'),
            detailed_results_file=str(detailed_file.relative_to(self.base_dir)),
            compliant_parameters_file=str(compliant_params_file.relative_to(self.base_dir)) if compliant_params_file else None,
            model_outputs_file=str(model_outputs_file.relative_to(self.base_dir)) if model_outputs_file else None,
            residual_statistics=self._calculate_residual_stats(fitting_results),
            convergence_info={'stopped_early': getattr(fitting_results, 'stopped_early', False)},
            description=description,
            tags=tags or []
        )
        
        # Save record to index
        self.index['fits'][fit_id] = asdict(record)
        self._save_index()
        
        print(f"✓ Historical results saved:")
        print(f"  Fit ID: {fit_id}")
        print(f"  Description: {description}")
        print(f"  Files saved: {len([f for f in [detailed_file, compliant_params_file, model_outputs_file] if f])}")
        
        return fit_id
    
    def _extract_model_config_summary(self, model_config) -> Dict[str, Any]:
        """Extract key model configuration parameters for comparison"""
        try:
            return {
                'simulation_days': model_config.simulation.total_days,
                'depth_steps': model_config.simulation.depth_steps,
                'time_steps': model_config.simulation.time_steps_per_day,
                'atmospheric_conditions': {
                    'temperature': model_config.atmospheric.mean_air_temperature,
                    'humidity': model_config.atmospheric.relative_humidity,
                    'wind_speed': model_config.atmospheric.wind_speed
                },
                'soil_properties': {
                    'porosity': model_config.soil.total_porosity,
                    'tortuosity': model_config.soil.tortuosity
                }
            }
        except Exception as e:
            return {'error': f"Failed to extract config summary: {e}"}
    
    def _calculate_residual_stats(self, fitting_results) -> Dict[str, float]:
        """Calculate residual statistics for the fit"""
        try:
            return {
                'best_residual': fitting_results.best_fit_residual,
                'n_evaluations': fitting_results.n_evaluations,
                'success': fitting_results.optimization_success
            }
        except Exception:
            return {}
    
    def list_historical_fits(self, target_data_file: Optional[str] = None,
                           tags: Optional[List[str]] = None,
                           success_only: bool = False) -> List[HistoricalFitRecord]:
        """
        List historical fits with optional filtering
        
        Args:
            target_data_file: Filter by target data file
            tags: Filter by tags (any matching tag)
            success_only: Only return successful fits
            
        Returns:
            List of matching historical fit records
        """
        matches = []
        
        for fit_id, record_dict in self.index['fits'].items():
            record = HistoricalFitRecord(**record_dict)
            
            # Apply filters
            if target_data_file and record.target_data_file != target_data_file:
                continue
            
            if success_only and not record.optimization_success:
                continue
            
            if tags and not any(tag in record.tags for tag in tags):
                continue
            
            matches.append(record)
        
        # Sort by timestamp (newest first)
        matches.sort(key=lambda x: x.timestamp, reverse=True)
        return matches
    
    def get_fit_record(self, fit_id: str) -> Optional[HistoricalFitRecord]:
        """Get complete record for a specific fit ID"""
        if fit_id not in self.index['fits']:
            return None
        
        return HistoricalFitRecord(**self.index['fits'][fit_id])
    
    def load_compliant_parameters(self, fit_id: str) -> Optional[pd.DataFrame]:
        """Load compliant parameter samples for additional analysis"""
        record = self.get_fit_record(fit_id)
        if not record or not record.compliant_parameters_file:
            return None
        
        file_path = self.base_dir / record.compliant_parameters_file
        if not file_path.exists():
            return None
        
        return pd.read_csv(file_path)
    
    def load_model_outputs(self, fit_id: str) -> Optional[Dict[str, np.ndarray]]:
        """Load model outputs for additional analysis"""
        record = self.get_fit_record(fit_id)
        if not record or not record.model_outputs_file:
            return None
        
        file_path = self.base_dir / record.model_outputs_file
        if not file_path.exists():
            return None
        
        return dict(np.load(file_path))
    
    def delete_fit_record(self, fit_id: str) -> bool:
        """Delete a historical fit record and associated files"""
        if fit_id not in self.index['fits']:
            return False
        
        record = self.get_fit_record(fit_id)
        
        # Delete associated files
        files_to_delete = [
            record.detailed_results_file,
            record.compliant_parameters_file,
            record.model_outputs_file
        ]
        
        for file_path in files_to_delete:
            if file_path:
                full_path = self.base_dir / file_path
                if full_path.exists():
                    full_path.unlink()
        
        # Delete data directory if empty
        fit_data_dir = self.base_dir / "data" / fit_id
        if fit_data_dir.exists() and not any(fit_data_dir.iterdir()):
            fit_data_dir.rmdir()
        
        # Remove from index
        del self.index['fits'][fit_id]
        self._save_index()
        
        return True