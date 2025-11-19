"""
Historical Results Visualization
===============================

Comprehensive visualization tools for analyzing and comparing historical
parameter fitting results. Enables visual exploration of parameter evolution,
uncertainty comparisons, and model performance across different fits.

Author: Enhanced Parameter Fitting Implementation for Soil Evaporation Research
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import seaborn as sns
from datetime import datetime

from historical_results import HistoricalResultsManager, HistoricalFitRecord
from plotting_utils import PlotStyle


class HistoricalVisualizationTools:
    """Comprehensive visualization tools for historical results"""
    
    def __init__(self, results_manager: HistoricalResultsManager):
        """
        Initialize visualization tools
        
        Args:
            results_manager: Historical results manager instance
        """
        self.manager = results_manager
        
        # Set up matplotlib style
        plt.style.use('default')
        
    def create_fits_timeline_plot(self, records: List[HistoricalFitRecord], 
                                figsize: Tuple[float, float] = (14, 8)) -> Figure:
        """
        Create timeline plot of historical fits
        
        Args:
            records: List of historical fit records
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        if not records:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'No historical fits found', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=PlotStyle.TITLE_SIZE)
            ax.axis('off')
            return fig
        
        # Convert to DataFrame for easier manipulation
        data = []
        for record in records:
            data.append({
                'timestamp': datetime.fromisoformat(record.timestamp),
                'fit_id': record.fit_id[:8],  # Shortened for display
                'success': record.optimization_success,
                'residual': record.best_fit_residual,
                'n_evaluations': record.n_evaluations,
                'n_parameters': len(record.active_parameters),
                'compliance_rate': record.compliance_rate or 0.0,
                'description': record.description[:30] if record.description else 'No description'
            })
        
        df = pd.DataFrame(data).sort_values('timestamp')
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        
        # Plot 1: Timeline with success/failure
        success_mask = df['success']
        
        # Successful fits
        if success_mask.any():
            ax1.scatter(df.loc[success_mask, 'timestamp'], 
                       df.loc[success_mask, 'residual'],
                       c=PlotStyle.BLACK, marker='o', s=60, alpha=0.7,
                       label='Successful fits')
        
        # Failed fits
        if (~success_mask).any():
            ax1.scatter(df.loc[~success_mask, 'timestamp'], 
                       df.loc[~success_mask, 'residual'],
                       c=PlotStyle.LIGHT_GRAY, marker='x', s=60, alpha=0.7,
                       label='Failed fits')
        
        ax1.set_xlabel('Date', fontsize=PlotStyle.LABEL_SIZE)
        ax1.set_ylabel('Best Residual', fontsize=PlotStyle.LABEL_SIZE)
        ax1.set_title('Fitting Attempts Timeline', fontsize=PlotStyle.TITLE_SIZE)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Residual vs Number of Evaluations
        ax2.scatter(df['n_evaluations'], df['residual'], 
                   c=[PlotStyle.BLACK if s else PlotStyle.LIGHT_GRAY for s in df['success']],
                   alpha=0.7, s=60)
        ax2.set_xlabel('Number of Evaluations', fontsize=PlotStyle.LABEL_SIZE)
        ax2.set_ylabel('Best Residual', fontsize=PlotStyle.LABEL_SIZE)
        ax2.set_title('Convergence Efficiency', fontsize=PlotStyle.TITLE_SIZE)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Parameter count distribution
        param_counts = df['n_parameters'].value_counts().sort_index()
        ax3.bar(param_counts.index, param_counts.values, 
               color=PlotStyle.MEDIUM_GRAY, alpha=0.7, edgecolor=PlotStyle.BLACK)
        ax3.set_xlabel('Number of Parameters Fitted', fontsize=PlotStyle.LABEL_SIZE)
        ax3.set_ylabel('Number of Attempts', fontsize=PlotStyle.LABEL_SIZE)
        ax3.set_title('Parameter Complexity Distribution', fontsize=PlotStyle.TITLE_SIZE)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Compliance rates over time
        successful_df = df[df['success']]
        if len(successful_df) > 0:
            ax4.scatter(successful_df['timestamp'], successful_df['compliance_rate'] * 100,
                       c=PlotStyle.BLACK, alpha=0.7, s=60)
            ax4.set_xlabel('Date', fontsize=PlotStyle.LABEL_SIZE)
            ax4.set_ylabel('Compliance Rate (%)', fontsize=PlotStyle.LABEL_SIZE)
            ax4.set_title('Uncertainty Analysis Quality', fontsize=PlotStyle.TITLE_SIZE)
            ax4.grid(True, alpha=0.3)
            ax4.tick_params(axis='x', rotation=45)
        else:
            ax4.text(0.5, 0.5, 'No successful fits with\nuncertainty analysis', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.axis('off')
        
        plt.tight_layout()
        return fig
    
    def create_parameter_evolution_plot(self, records: List[HistoricalFitRecord],
                                      parameter_name: str,
                                      figsize: Tuple[float, float] = (12, 8)) -> Figure:
        """
        Create plot showing evolution of a specific parameter across fits
        
        Args:
            records: List of historical fit records
            parameter_name: Name of parameter to track
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        # Filter records that have this parameter
        valid_records = [r for r in records if parameter_name in r.active_parameters]
        
        if not valid_records:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, f'No fits found with parameter: {parameter_name}', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=PlotStyle.TITLE_SIZE)
            ax.axis('off')
            return fig
        
        # Extract data
        timestamps = []
        best_values = []
        uncertainty_lower = []
        uncertainty_upper = []
        success_flags = []
        
        for record in valid_records:
            timestamps.append(datetime.fromisoformat(record.timestamp))
            best_values.append(record.best_fit_params[parameter_name])
            success_flags.append(record.optimization_success)
            
            if record.parameter_uncertainties and parameter_name in record.parameter_uncertainties:
                lower, upper = record.parameter_uncertainties[parameter_name]
                uncertainty_lower.append(lower)
                uncertainty_upper.append(upper)
            else:
                uncertainty_lower.append(None)
                uncertainty_upper.append(None)
        
        # Sort by timestamp
        sort_indices = np.argsort(timestamps)
        timestamps = [timestamps[i] for i in sort_indices]
        best_values = [best_values[i] for i in sort_indices]
        uncertainty_lower = [uncertainty_lower[i] for i in sort_indices]
        uncertainty_upper = [uncertainty_upper[i] for i in sort_indices]
        success_flags = [success_flags[i] for i in sort_indices]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[3, 1])
        
        # Main plot: Parameter evolution
        successful_mask = np.array(success_flags)
        
        # Plot successful fits
        if successful_mask.any():
            success_times = np.array(timestamps)[successful_mask]
            success_values = np.array(best_values)[successful_mask]
            
            ax1.plot(success_times, success_values, 'o-', 
                    color=PlotStyle.BLACK, linewidth=1.5, markersize=6,
                    label='Successful fits')
            
            # Add uncertainty bands where available
            success_lower = np.array(uncertainty_lower)[successful_mask]
            success_upper = np.array(uncertainty_upper)[successful_mask]
            
            for i, (time, lower, upper) in enumerate(zip(success_times, success_lower, success_upper)):
                if lower is not None and upper is not None:
                    ax1.fill_between([time, time], [lower], [upper], 
                                   alpha=0.3, color=PlotStyle.MEDIUM_GRAY, width=0)
                    ax1.plot([time, time], [lower, upper], 
                           color=PlotStyle.DARK_GRAY, linewidth=2)
        
        # Plot failed fits
        if (~successful_mask).any():
            fail_times = np.array(timestamps)[~successful_mask]
            fail_values = np.array(best_values)[~successful_mask]
            
            ax1.scatter(fail_times, fail_values, 
                       c=PlotStyle.LIGHT_GRAY, marker='x', s=80,
                       label='Failed fits')
        
        ax1.set_ylabel(f'{parameter_name}', fontsize=PlotStyle.LABEL_SIZE)
        ax1.set_title(f'Parameter Evolution: {parameter_name}', fontsize=PlotStyle.TITLE_SIZE)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bottom plot: Uncertainty width over time
        uncertainty_widths = []
        uncertainty_times = []
        
        for i, (lower, upper) in enumerate(zip(uncertainty_lower, uncertainty_upper)):
            if lower is not None and upper is not None and success_flags[i]:
                uncertainty_widths.append(upper - lower)
                uncertainty_times.append(timestamps[i])
        
        if uncertainty_widths:
            ax2.plot(uncertainty_times, uncertainty_widths, 'o-', 
                    color=PlotStyle.DARK_GRAY, linewidth=1.5, markersize=4)
            ax2.set_ylabel('Uncertainty Width', fontsize=PlotStyle.LABEL_SIZE)
            ax2.set_xlabel('Date', fontsize=PlotStyle.LABEL_SIZE)
            ax2.grid(True, alpha=0.3)
            ax2.tick_params(axis='x', rotation=45)
        else:
            ax2.text(0.5, 0.5, 'No uncertainty data available', 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.axis('off')
        
        plt.tight_layout()
        return fig
    
    def create_fits_comparison_plot(self, fit_ids: List[str], 
                                  figsize: Tuple[float, float] = (16, 10)) -> Figure:
        """
        Create comprehensive comparison plot for multiple fits
        
        Args:
            fit_ids: List of fit IDs to compare
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        records = [self.manager.get_fit_record(fit_id) for fit_id in fit_ids]
        records = [r for r in records if r is not None]
        
        if len(records) < 2:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'Need at least 2 valid fits for comparison', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=PlotStyle.TITLE_SIZE)
            ax.axis('off')
            return fig
        
        # Find common parameters
        all_params = set()
        for record in records:
            all_params.update(record.active_parameters)
        
        common_params = all_params
        for record in records:
            common_params = common_params.intersection(set(record.active_parameters))
        
        common_params = sorted(list(common_params))
        
        if not common_params:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'No common parameters found across selected fits', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=PlotStyle.TITLE_SIZE)
            ax.axis('off')
            return fig
        
        # Create subplots
        n_params = len(common_params)
        n_cols = min(3, n_params)
        n_rows = (n_params + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_params == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        colors = [PlotStyle.BLACK, PlotStyle.DARK_GRAY, PlotStyle.MEDIUM_GRAY, PlotStyle.LIGHT_GRAY]
        
        for i, param in enumerate(common_params):
            ax = axes[i] if i < len(axes) else None
            if ax is None:
                continue
            
            # Extract parameter values and uncertainties
            x_positions = range(len(records))
            values = []
            lower_errors = []
            upper_errors = []
            labels = []
            
            for j, record in enumerate(records):
                values.append(record.best_fit_params[param])
                labels.append(f"{record.fit_id[:8]}\n{record.timestamp[:10]}")
                
                if record.parameter_uncertainties and param in record.parameter_uncertainties:
                    lower, upper = record.parameter_uncertainties[param]
                    value = record.best_fit_params[param]
                    lower_errors.append(value - lower)
                    upper_errors.append(upper - value)
                else:
                    lower_errors.append(0)
                    upper_errors.append(0)
            
            # Create bar plot with error bars
            bars = ax.bar(x_positions, values, 
                         color=[colors[j % len(colors)] for j in range(len(records))],
                         alpha=0.7, edgecolor=PlotStyle.BLACK,
                         yerr=[lower_errors, upper_errors],
                         capsize=5, error_kw={'ecolor': PlotStyle.BLACK, 'capthick': 1})
            
            ax.set_title(f'{param}', fontsize=PlotStyle.TITLE_SIZE)
            ax.set_ylabel('Parameter Value', fontsize=PlotStyle.LABEL_SIZE)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=PlotStyle.TICK_SIZE-2)
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_params, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('Parameter Comparison Across Fits', fontsize=PlotStyle.TITLE_SIZE+2)
        plt.tight_layout()
        return fig
    
    def create_residuals_comparison_plot(self, fit_ids: List[str],
                                       figsize: Tuple[float, float] = (12, 8)) -> Figure:
        """
        Compare residual performance across multiple fits
        
        Args:
            fit_ids: List of fit IDs to compare
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        records = [self.manager.get_fit_record(fit_id) for fit_id in fit_ids]
        records = [r for r in records if r is not None and r.optimization_success]
        
        if not records:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'No successful fits found for comparison', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=PlotStyle.TITLE_SIZE)
            ax.axis('off')
            return fig
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        
        # Extract data
        fit_labels = [f"{r.fit_id[:8]}" for r in records]
        residuals = [r.best_fit_residual for r in records]
        n_evaluations = [r.n_evaluations for r in records]
        optimization_times = [r.optimization_time for r in records]
        compliance_rates = [r.compliance_rate * 100 if r.compliance_rate else 0 for r in records]
        
        # Plot 1: Residual comparison
        bars1 = ax1.bar(range(len(fit_labels)), residuals, 
                       color=PlotStyle.MEDIUM_GRAY, alpha=0.7, edgecolor=PlotStyle.BLACK)
        ax1.set_title('Best Residual Comparison', fontsize=PlotStyle.TITLE_SIZE)
        ax1.set_ylabel('Residual Value', fontsize=PlotStyle.LABEL_SIZE)
        ax1.set_xticks(range(len(fit_labels)))
        ax1.set_xticklabels(fit_labels, rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Evaluation count comparison
        bars2 = ax2.bar(range(len(fit_labels)), n_evaluations,
                       color=PlotStyle.DARK_GRAY, alpha=0.7, edgecolor=PlotStyle.BLACK)
        ax2.set_title('Function Evaluations', fontsize=PlotStyle.TITLE_SIZE)
        ax2.set_ylabel('Number of Evaluations', fontsize=PlotStyle.LABEL_SIZE)
        ax2.set_xticks(range(len(fit_labels)))
        ax2.set_xticklabels(fit_labels, rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Optimization time comparison
        bars3 = ax3.bar(range(len(fit_labels)), optimization_times,
                       color=PlotStyle.LIGHT_GRAY, alpha=0.7, edgecolor=PlotStyle.BLACK)
        ax3.set_title('Optimization Time', fontsize=PlotStyle.TITLE_SIZE)
        ax3.set_ylabel('Time (seconds)', fontsize=PlotStyle.LABEL_SIZE)
        ax3.set_xticks(range(len(fit_labels)))
        ax3.set_xticklabels(fit_labels, rotation=45)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Compliance rate comparison
        bars4 = ax4.bar(range(len(fit_labels)), compliance_rates,
                       color=PlotStyle.BLACK, alpha=0.7, edgecolor=PlotStyle.BLACK)
        ax4.set_title('Uncertainty Compliance Rate', fontsize=PlotStyle.TITLE_SIZE)
        ax4.set_ylabel('Compliance Rate (%)', fontsize=PlotStyle.LABEL_SIZE)
        ax4.set_xticks(range(len(fit_labels)))
        ax4.set_xticklabels(fit_labels, rotation=45)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def save_visualization(self, fig: Figure, filename: str, 
                          fit_ids: Optional[List[str]] = None) -> Path:
        """
        Save visualization with automatic file naming
        
        Args:
            fig: matplotlib Figure to save
            filename: Base filename
            fit_ids: Associated fit IDs for file naming
            
        Returns:
            Path to saved file
        """
        # Create visualization directory
        viz_dir = self.manager.base_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if fit_ids:
            fit_suffix = "_".join(fid[:6] for fid in fit_ids[:3])  # Max 3 IDs
            if len(fit_ids) > 3:
                fit_suffix += f"_plus{len(fit_ids)-3}more"
            full_filename = f"{filename}_{fit_suffix}_{timestamp}.png"
        else:
            full_filename = f"{filename}_{timestamp}.png"
        
        save_path = viz_dir / full_filename
        fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        return save_path