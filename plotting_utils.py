"""
Plotting Utilities for Soil Evaporation Model
============================================

Reusable plotting functions and visualization components for the soil evaporation
application. Provides standardized plot creation with consistent styling.

Author: Enhanced Python Implementation for Soil Evaporation Research
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
from functools import wraps


class PlotStyle:
    """Professional black and white plotting style constants."""
    
    # Professional black and white styling
    BLACK = '#000000'
    DARK_GRAY = '#333333'
    MEDIUM_GRAY = '#666666'
    LIGHT_GRAY = '#999999'
    ERROR_COLOR = '#000000'  # Keep error messages black
    
    # Line styles for multiple series (all black/gray)
    LINE_STYLES = ['-', '--', '-.', ':']
    LINE_WIDTHS = [1.5, 1.5, 1.5, 1.5]
    MARKER_STYLES = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
    MARKER_COLORS = ['white', 'white', 'white', 'white']
    MARKER_EDGE_COLORS = ['black', 'black', 'black', 'black']
    
    # Standard settings
    LINE_WIDTH = 1.5
    MARKER_SIZE = 6
    MARKER_EDGE_WIDTH = 1.0
    
    # Font sizes
    TITLE_SIZE = 14
    LABEL_SIZE = 12
    TICK_SIZE = 10
    LEGEND_SIZE = 10
    
    # Figure settings
    DPI = 80  # Low DPI for compact GUI display
    FIGURE_SIZE = (6, 4)  # Compact size for side-by-side layout
    
    # Heatmap settings
    HEATMAP_COLORMAP = 'viridis'
    
    @classmethod
    def get_line_style(cls, index: int) -> Dict[str, Any]:
        """Get line style for multiple series plots."""
        i = index % len(cls.LINE_STYLES)
        return {
            'color': cls.BLACK,
            'linestyle': cls.LINE_STYLES[i],
            'linewidth': cls.LINE_WIDTHS[i]
        }
    
    @classmethod
    def get_marker_style(cls, index: int) -> Dict[str, Any]:
        """Get hollow marker style for scatter plots."""
        i = index % len(cls.MARKER_STYLES)
        return {
            'marker': cls.MARKER_STYLES[i],
            'facecolor': cls.MARKER_COLORS[i],
            'edgecolor': cls.MARKER_EDGE_COLORS[i],
            'markersize': cls.MARKER_SIZE,
            'markeredgewidth': cls.MARKER_EDGE_WIDTH
        }


# ================================
# Utility Functions
# ================================

def plot_error_handler(func):
    """Decorator for consistent error handling in plot methods."""
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            self.figure.clear()
            return func(self, *args, **kwargs)
        except Exception as e:
            self._show_error_plot(f"Error in {func.__name__}: {str(e)}")
            return False
    return wrapper

def validate_plot_data(results: Dict[str, Any], required_keys: List[str]) -> Tuple[bool, str]:
    """Validate that required data is present and non-empty."""
    if not all(key in results for key in required_keys):
        missing = [key for key in required_keys if key not in results]
        return False, f"Missing required data: {', '.join(missing)}"
    
    for key in required_keys:
        data = results[key]
        if isinstance(data, (list, np.ndarray)) and len(data) == 0:
            return False, f"No data available for {key}"
    
    return True, ""

def extract_final_profiles(results: Dict[str, Any], variable_names: List[str]) -> Dict[str, np.ndarray]:
    """Extract final timestep data for multiple variables."""
    profiles = {}
    for var_name in variable_names:
        if var_name in results:
            data = np.array(results[var_name])
            if data.ndim > 1:
                profiles[var_name] = data[-1, :]  # Last timestep
            else:
                profiles[var_name] = data
    return profiles

def setup_depth_plot_styling(ax, xlabel: str, ylabel: str = "Depth (cm)", title: str = ""):
    """Apply consistent styling to depth profile plots."""
    ax.set_xlabel(xlabel, fontsize=PlotStyle.LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=PlotStyle.LABEL_SIZE)
    if title:
        ax.set_title(title, fontsize=PlotStyle.TITLE_SIZE)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, color=PlotStyle.LIGHT_GRAY)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def add_statistics_box(ax, stats_text: str, position: str = 'top'):
    """Add statistics text box to plot."""
    y_pos = 0.98 if position == 'top' else 0.02
    va = 'top' if position == 'top' else 'bottom'
    
    ax.text(0.02, y_pos, stats_text, transform=ax.transAxes,
           verticalalignment=va, 
           bbox=dict(boxstyle='round', facecolor='white', 
                    edgecolor='black', alpha=0.8))

def create_subplot_grid(num_plots: int):
    """Create optimal subplot grid for given number of plots."""
    if num_plots == 1:
        return (1, 1)
    elif num_plots == 2:
        return (1, 2)
    elif num_plots <= 4:
        return (2, 2) if num_plots > 3 else (1, 3)
    else:
        # For more than 4 plots, use a roughly square grid
        rows = int(np.ceil(np.sqrt(num_plots)))
        cols = int(np.ceil(num_plots / rows))
        return (rows, cols)

class SoilEvaporationPlotter:
    """
    Professional black and white plotting for soil evaporation model results.
    
    Consolidates plot creation with consistent styling and error handling.
    """
    
    def __init__(self, figure: Figure = None):
        """
        Initialize plotter with optional figure.
        
        Args:
            figure: Matplotlib Figure object. If None, creates new figure.
        """
        if figure is None:
            self.figure = Figure(figsize=PlotStyle.FIGURE_SIZE, dpi=PlotStyle.DPI)
        else:
            self.figure = figure
        
        self.current_plot_type = None
        self.current_data = None
    
    @plot_error_handler
    def create_depth_profiles_plot(self, model_data: Dict[str, Any]) -> bool:
        """
        Create depth profiles plot for water content, temperature, and isotopes.
        
        Args:
            model_data: Model results dictionary
            
        Returns:
            True if plot created successfully, False otherwise
        """
        results = model_data.get('results', {})
        
        # Validate required data
        required_keys = ['water_content', 'depth_nodes']
        is_valid, error_msg = validate_plot_data(results, required_keys)
        if not is_valid:
            self._show_error_plot(error_msg)
            return False
        
        depths = np.array(results['depth_nodes'])
        
        # Determine available variables
        available_vars = ['water_content']
        var_configs = [
            ('water_content', 'Water Content (cm³/cm³)', 'Water Content Profile'),
        ]
        
        if 'temperature' in results and len(results['temperature']) > 0:
            available_vars.append('temperature')
            var_configs.append(('temperature', 'Temperature (°C)', 'Temperature Profile'))
        
        if 'd18O' in results and len(results['d18O']) > 0:
            available_vars.append('d18O')
            var_configs.append(('d18O', 'δ¹⁸O (‰)', 'δ¹⁸O Profile'))
        
        if 'delta_prime' in results and len(results['delta_prime']) > 0:
            available_vars.append('delta_prime')
            var_configs.append(('delta_prime', "Δ'¹⁷O (per meg)", "Δ'¹⁷O Profile"))
        
        # Extract final profiles
        profiles = extract_final_profiles(results, available_vars)
        
        # Create subplot grid
        num_plots = len(var_configs)
        rows, cols = create_subplot_grid(num_plots)
        
        # Create plots
        for i, (var_name, xlabel, title) in enumerate(var_configs):
            ax = self.figure.add_subplot(rows, cols, i + 1)
            
            if var_name in profiles:
                # Use professional black and white styling
                marker_style = PlotStyle.get_marker_style(i)
                ax.plot(profiles[var_name], depths, 
                       color=PlotStyle.BLACK, 
                       linewidth=PlotStyle.LINE_WIDTH,
                       linestyle='-',
                       marker=marker_style['marker'],
                       markerfacecolor=marker_style['facecolor'],
                       markeredgecolor=marker_style['edgecolor'],
                       markersize=marker_style['markersize'],
                       markeredgewidth=marker_style['markeredgewidth'])
                
                setup_depth_plot_styling(ax, xlabel, "Depth (cm)", title)
        
        self.figure.suptitle('Final Depth Profiles', 
                           fontsize=PlotStyle.TITLE_SIZE + 2, 
                           fontweight='bold')
        self.figure.tight_layout(pad=2.5)  # Increased padding to prevent cutoff
        self.figure.subplots_adjust(bottom=0.15, top=0.90, left=0.12, right=0.95)  # Extra margin control
        
        self.current_plot_type = "depth_profiles"
        self.current_data = model_data
        
        return True
    
    
    def _show_error_plot(self, error_message: str):
        """
        Show error message on plot with professional styling.
        
        Args:
            error_message: Error message to display
        """
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, f"Error: {error_message}", 
               ha='center', va='center', fontsize=PlotStyle.LABEL_SIZE,
               color=PlotStyle.ERROR_COLOR, wrap=True,
               bbox=dict(boxstyle='round', facecolor='white', 
                        edgecolor='black', alpha=0.8))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        self.figure.tight_layout(pad=2.5)  # Increased padding to prevent cutoff
        self.figure.subplots_adjust(bottom=0.15, top=0.90, left=0.12, right=0.95)  # Extra margin control
    
    def save_current_plot(self, filepath: Path, dpi: int = 300, format: str = 'png') -> bool:
        """
        Save current plot to file.
        
        Args:
            filepath: Path to save file
            dpi: Resolution for saved image
            format: Image format ('png', 'pdf', 'svg')
            
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            self.figure.savefig(filepath, dpi=dpi, format=format, 
                              bbox_inches='tight', facecolor='white')
            return True
        except Exception as e:
            print(f"Error saving plot: {e}")
            return False
    
    @plot_error_handler
    def create_mass_balance_plot(self, model_data: Dict[str, Any]) -> bool:
        """
        Create mass balance verification plot comparing evaporation methods.
        """
        try:
            results = model_data.get('results', {})
            
            # Check for required data
            if 'mass_balance_data' not in results or 'flux_tracking_data' not in results:
                self._show_error_plot("Missing mass balance or flux tracking data")
                return False
            
            # Extract data directly
            mb_data = results['mass_balance_data']
            flux_data = results['flux_tracking_data']
            
            mb_times = np.array(mb_data['times'])
            mb_evap = np.array(mb_data['evaporation_mm'])
            flux_times = np.array(flux_data['times'])  
            flux_evap = np.array(flux_data['cumulative_flux_evap_mm'])
            
            if len(mb_times) < 2:
                self._show_error_plot("Insufficient data for plotting")
                return False
            
            # Clear figure and create plot
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            # Plot both time series in black with different line styles
            line1 = ax.plot(mb_times, mb_evap, 'k-', linewidth=2, label='Mass Balance Method')
            line2 = ax.plot(flux_times, flux_evap, 'k--', linewidth=2, label='Flux Integration Method')
            
            # Calculate difference
            if len(flux_times) > 1:
                flux_interp = np.interp(mb_times, flux_times, flux_evap)
                error = np.abs(mb_evap - flux_interp)
                
                # Add secondary axis for error
                ax2 = ax.twinx()
                line3 = ax2.plot(mb_times, error, 'k:', linewidth=1.5, alpha=0.7, label='Absolute Error')
                ax2.set_ylabel('Error (mm)', color='black')
                ax2.tick_params(axis='y', labelcolor='black')
                
                # Set error axis scale to double the max error range
                max_error = np.max(error) if len(error) > 0 else 1.0
                ax2.set_ylim(0, max_error * 2)
                
                # Align zero points on both y-axes
                ax.set_ylim(bottom=0)  # Ensure main axis starts at 0
                
                # Combine all legends into one on the bottom right
                lines = line1 + line2 + line3
                labels = [l.get_label() for l in lines]
                ax.legend(lines, labels, loc='lower right')
            else:
                # If no error data, just show the main lines
                ax.legend(loc='lower right')
            
            # Format main plot
            ax.set_xlabel('Time (days)')
            ax.set_ylabel('Cumulative Evaporation (mm)')
            ax.set_title('Mass Balance vs Flux Integration Comparison')
            ax.grid(True, alpha=0.3)
            
            # Add summary text
            verification = results.get('evaporation_verification', {})
            if verification:
                final_mb = verification.get('mass_balance_evap_mm', mb_evap[-1])
                final_flux = verification.get('flux_integration_evap_mm', flux_evap[-1])
                rel_error = verification.get('relative_difference_percent', 0)
                
                summary = f"Final: MB={final_mb:.3f}mm, Flux={final_flux:.3f}mm\nError={rel_error:.1f}%"
                ax.text(0.02, 0.98, summary, transform=ax.transAxes, 
                       verticalalignment='top', fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            self.figure.tight_layout()
            return True
            
        except Exception as e:
            print(f"Error creating mass balance plot: {e}")
            self._show_error_plot(f"Plot creation failed: {str(e)}")
            return False
    
    def _create_legacy_mass_balance_plot(self, results: Dict[str, Any]) -> bool:
        """
        Create simple mass balance plot for data without flux tracking.
        
        Fallback for older saved data that doesn't include flux_tracking_data.
        """
        mb_data = results['mass_balance_data']
        
        # Validate mass balance data  
        required_keys = ['times', 'evaporation_mm']
        missing_keys = [key for key in required_keys if key not in mb_data]
        if missing_keys:
            self._show_error_plot(f"Missing mass balance data: {missing_keys}")
            return False
        
        # Extract data
        times = np.array(mb_data['times'])
        evaporation_mm = np.array(mb_data['evaporation_mm'])
        
        if len(times) < 2:
            self._show_error_plot("Insufficient mass balance data")
            return False
        
        # Create simple plot
        ax = self.figure.add_subplot(1, 1, 1)
        
        # Plot mass balance evaporation only
        mb_style = PlotStyle.get_line_style(0)
        ax.plot(times, evaporation_mm, label='Mass Balance Method', 
                linewidth=2.5, **mb_style)
        
        # Format plot
        ax.set_ylabel('Cumulative Evaporation (mm)', fontsize=PlotStyle.LABEL_SIZE)
        ax.set_xlabel('Time (days)', fontsize=PlotStyle.LABEL_SIZE)
        ax.set_title('Mass Balance Evaporation (Legacy Data)', fontsize=PlotStyle.TITLE_SIZE)
        ax.grid(True, alpha=0.3, color=PlotStyle.LIGHT_GRAY)
        ax.legend(loc='lower right', fontsize=PlotStyle.LEGEND_SIZE)
        
        # Add summary
        if len(times) > 0:
            final_evap = evaporation_mm[-1]
            summary_text = f"Total Evaporation: {final_evap:.3f} mm\n(No flux verification available)"
            
            ax.text(0.02, 0.98, summary_text, transform=ax.transAxes, 
                   fontsize=PlotStyle.LEGEND_SIZE, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        self.figure.tight_layout(pad=2.5)
        self.figure.subplots_adjust(bottom=0.15, top=0.90, left=0.12, right=0.95)
        
        return True
    
    @plot_error_handler
    def create_cumulative_evaporation_plot(self, model_data: Dict[str, Any]) -> bool:
        """
        Create cumulative evaporation plot with instantaneous rate.
        
        Args:
            model_data: Model results dictionary with standardized format
            
        Returns:
            True if plot created successfully, False otherwise
        """
        results = model_data.get('results', {})
        
        # Validate required data
        required_keys = ['water_content', 'times_days', 'depth_nodes']
        is_valid, error_msg = validate_plot_data(results, required_keys)
        if not is_valid:
            self._show_error_plot(error_msg)
            return False
        
        # Extract data
        water_content = np.array(results['water_content'])
        times_days = np.array(results['times_days'])
        depth_nodes = np.array(results['depth_nodes'])
        
        if len(water_content) < 2:
            self._show_error_plot("Insufficient time series data for evaporation calculation")
            return False
        
        # Calculate evaporation metrics
        depth_step = depth_nodes[1] - depth_nodes[0] if len(depth_nodes) > 1 else 1.0
        total_water = np.sum(water_content * depth_step, axis=1)
        cumulative_evap = total_water[0] - total_water
        
        dt = np.diff(times_days)
        dt[dt == 0] = 1e-10
        evap_rate = np.diff(cumulative_evap) / dt
        
        # Create subplots
        ax1 = self.figure.add_subplot(2, 1, 1)
        ax2 = self.figure.add_subplot(2, 1, 2)
        
        # Professional black and white styling
        cumulative_style = PlotStyle.get_line_style(0)
        cumulative_style['linewidth'] = PlotStyle.LINE_WIDTH * 1.5
        
        rate_style = PlotStyle.get_line_style(1)
        
        # Cumulative evaporation plot
        ax1.plot(times_days, cumulative_evap, label='Cumulative Evaporation', **cumulative_style)
        ax1.set_ylabel('Cumulative Evaporation (cm)', fontsize=PlotStyle.LABEL_SIZE)
        ax1.set_title('Cumulative Evaporation', fontsize=PlotStyle.TITLE_SIZE)
        ax1.grid(True, alpha=0.3, color=PlotStyle.LIGHT_GRAY)
        ax1.legend(fontsize=PlotStyle.LEGEND_SIZE)
        
        # Evaporation rate plot
        ax2.plot(times_days[1:], evap_rate, label='Evaporation Rate', **rate_style)
        ax2.set_xlabel('Time (days)', fontsize=PlotStyle.LABEL_SIZE)
        ax2.set_ylabel('Evaporation Rate (cm/day)', fontsize=PlotStyle.LABEL_SIZE)
        ax2.set_title('Instantaneous Evaporation Rate', fontsize=PlotStyle.TITLE_SIZE)
        ax2.grid(True, alpha=0.3, color=PlotStyle.LIGHT_GRAY)
        ax2.legend(fontsize=PlotStyle.LEGEND_SIZE)
        
        # Add statistics
        if len(cumulative_evap) > 0:
            final_evap = cumulative_evap[-1]
            avg_rate = final_evap / max(times_days[-1], 1e-6) if times_days[-1] > 0 else 0
            max_rate = np.max(evap_rate) if len(evap_rate) > 0 else 0
            
            stats_text = (f'Total: {final_evap:.4f} cm | '
                         f'Avg Rate: {avg_rate:.4f} cm/day | '
                         f'Max Rate: {max_rate:.4f} cm/day')
            add_statistics_box(ax1, stats_text)
        
        self.figure.tight_layout(pad=2.5)  # Increased padding to prevent cutoff
        self.figure.subplots_adjust(bottom=0.15, top=0.90, left=0.12, right=0.95)  # Extra margin control
        
        self.current_plot_type = "cumulative_evaporation"
        self.current_data = model_data
        
        return True
    
    @plot_error_handler
    def create_evolution_heatmap(self, model_data: Dict[str, Any], data_type: str) -> bool:
        """
        Create unified evolution heatmap for any variable type.
        
        Args:
            model_data: Model results dictionary with standardized format
            data_type: Variable type ('water_content', 'temperature', 'd18O', 'delta_prime')
            
        Returns:
            True if plot created successfully, False otherwise
        """
        results = model_data.get('results', {})
        
        # Define variable configurations
        var_configs = {
            'water_content': {
                'title': 'Soil Water Content Evolution',
                'label': 'Water Content (cm³/cm³)',
                'units': 'cm³/cm³',
                'precision': 4
            },
            'temperature': {
                'title': 'Temperature Evolution in Soil Column',
                'label': 'Temperature (°C)',
                'units': '°C',
                'precision': 2
            },
            'd18O': {
                'title': 'δ¹⁸O Evolution in Soil Column',
                'label': 'δ¹⁸O (‰)',
                'units': '‰',
                'precision': 3
            },
            'delta_prime': {
                'title': "Δ'¹⁷O Evolution in Soil Column",
                'label': "Δ'¹⁷O (per meg)",
                'units': 'per meg',
                'precision': 3
            },
            'mass_change_rate': {
                'title': 'Mass Change Rate by Node',
                'label': 'Mass Change Rate (mm/day)',
                'units': 'mm/day',
                'precision': 6
            },
            'vapor_saturation': {
                'title': 'Vapor Saturation by Node',
                'label': 'Vapor Saturation Ratio',
                'units': 'dimensionless',
                'precision': 3
            }
        }
        
        if data_type not in var_configs:
            self._show_error_plot(f"Unsupported data type: {data_type}")
            return False
        
        config = var_configs[data_type]
        
        # Validate required data
        required_keys = [data_type, 'times_days', 'depth_nodes']
        is_valid, error_msg = validate_plot_data(results, required_keys)
        if not is_valid:
            self._show_error_plot(error_msg)
            return False
        
        # Extract data
        data = np.array(results[data_type])  # Shape: (n_times, n_depths)
        times_days = np.array(results['times_days'])
        depth_nodes = np.array(results['depth_nodes'])
        
        # Create heatmap
        ax = self.figure.add_subplot(1, 1, 1)
        
        # Create meshgrid and transpose data for correct orientation
        T, D = np.meshgrid(times_days, depth_nodes)
        data_T = data.T  # (depths x times)
        
        # Use viridis colormap for all heatmaps for consistency
        if data_type == 'vapor_saturation':
            # Fixed range for saturation ratio
            vmin, vmax = 0.0, 1.0
            im = ax.pcolormesh(T, D, data_T, shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
        else:
            # Use viridis for all other variables
            im = ax.pcolormesh(T, D, data_T, shading='auto', cmap='viridis')
        
        # Professional formatting
        ax.set_xlabel('Time (days)', fontsize=PlotStyle.LABEL_SIZE)
        ax.set_ylabel('Depth (cm)', fontsize=PlotStyle.LABEL_SIZE)
        ax.set_title(config['title'], fontsize=PlotStyle.TITLE_SIZE)
        ax.invert_yaxis()  # Depth increases downward
        
        # Add colorbar
        cbar = self.figure.colorbar(im, ax=ax)
        cbar.set_label(config['label'], fontsize=PlotStyle.LABEL_SIZE)
        
        # Add statistics
        initial_values = np.mean(data[0, :])
        final_values = np.mean(data[-1, :])
        change = final_values - initial_values
        precision = config['precision']
        
        if data_type == 'water_content':
            stats_text = (f'Initial: {initial_values:.{precision}f} | '
                         f'Final: {final_values:.{precision}f} | '
                         f'Loss: {abs(change):.{precision}f} {config["units"]}')
        else:
            stats_text = (f'Initial: {initial_values:.{precision}f} | '
                         f'Final: {final_values:.{precision}f} | '
                         f'Change: {change:+.{precision}f} {config["units"]}')
        
        add_statistics_box(ax, stats_text, position='bottom')
        
        self.figure.tight_layout(pad=2.5)  # Increased padding to prevent cutoff
        self.figure.subplots_adjust(bottom=0.15, top=0.90, left=0.12, right=0.95)  # Extra margin control
        
        self.current_plot_type = f"{data_type}_evolution_heatmap"
        self.current_data = model_data
        
        return True
    
    # Convenience methods for backward compatibility
    def create_soil_drying_heatmap(self, model_data: Dict[str, Any]) -> bool:
        """Create soil water content evolution heatmap."""
        return self.create_evolution_heatmap(model_data, 'water_content')
    
    def create_isotope_evolution_heatmap(self, model_data: Dict[str, Any], isotope_type: str = 'd18O') -> bool:
        """Create isotope evolution heatmap."""
        return self.create_evolution_heatmap(model_data, isotope_type)
    
    def create_temperature_evolution_heatmap(self, model_data: Dict[str, Any]) -> bool:
        """Create temperature evolution heatmap."""
        return self.create_evolution_heatmap(model_data, 'temperature')
    
    def create_mass_change_rate_heatmap(self, model_data: Dict[str, Any]) -> bool:
        """Create mass change rate heatmap for debugging mass balance discrepancies."""
        return self.create_evolution_heatmap(model_data, 'mass_change_rate')
    
    def create_vapor_saturation_heatmap(self, model_data: Dict[str, Any]) -> bool:
        """Create vapor saturation heatmap to show saturated vs unsaturated zones."""
        return self.create_evolution_heatmap(model_data, 'vapor_saturation')

    @plot_error_handler
    def create_single_variable_depth_plot(self, model_data: Dict[str, Any], variable_name: str, 
                                        ylabel: str, units: str, title_prefix: str = "") -> bool:
        """
        Create single variable vs depth plot.
        
        Args:
            model_data: Model results dictionary
            variable_name: Name of variable to plot
            ylabel: Y-axis label
            units: Units for the variable
            title_prefix: Optional prefix for title
            
        Returns:
            True if plot created successfully, False otherwise
        """
        results = model_data.get('results', {})
        
        if not results or 'depth_nodes' not in results:
            self._show_error_plot(f"Missing required data for {ylabel} plot")
            return False
        
        depth = np.array(results['depth_nodes'])
        
        # Extract data (try final state first, then time series)
        plot_data = None
        if f'final_{variable_name}' in results:
            plot_data = np.array(results[f'final_{variable_name}'])
        elif variable_name in results:
            data = np.array(results[variable_name])
            plot_data = data[-1, :] if data.ndim > 1 else data
        
        if plot_data is None:
            self._show_error_plot(f"No {ylabel} data available")
            return False
        
        # Create professional depth plot
        ax = self.figure.add_subplot(111)
        
        # Professional black and white styling with hollow markers
        marker_style = PlotStyle.get_marker_style(0)
        ax.plot(plot_data, depth, 
               color=PlotStyle.BLACK, 
               linewidth=PlotStyle.LINE_WIDTH,
               marker=marker_style['marker'],
               markerfacecolor=marker_style['facecolor'],
               markeredgecolor=marker_style['edgecolor'],
               markersize=marker_style['markersize'],
               markeredgewidth=marker_style['markeredgewidth'])
        
        # Format labels
        xlabel = f'{ylabel} ({units})' if units else ylabel
        title = f'{title_prefix} - {ylabel} Profile' if title_prefix else f'{ylabel} Profile'
        
        setup_depth_plot_styling(ax, xlabel, "Depth (cm)", title)
        
        self.figure.tight_layout(pad=2.5)  # Increased padding to prevent cutoff
        self.figure.subplots_adjust(bottom=0.15, top=0.90, left=0.12, right=0.95)  # Extra margin control
        
        self.current_plot_type = f"{variable_name}_depth_profile"
        self.current_data = model_data
        
        return True
    
    @plot_error_handler
    def create_multi_run_comparison_plot(self, runs_data: List[Dict[str, Any]], run_labels: List[str], 
                                       variable_name: str, ylabel: str, units: str, 
                                       overlay_data=None, plot_type: str = None) -> bool:
        """
        Create comparison plot for multiple model runs with optional overlay data.
        
        Args:
            runs_data: List of model results dictionaries
            run_labels: List of labels for each run
            variable_name: Name of variable to plot
            ylabel: Y-axis label
            units: Units for the variable
            overlay_data: Optional experimental data to overlay
            
        Returns:
            True if plot created successfully, False otherwise
        """
        if not runs_data or not run_labels:
            self._show_error_plot(f"No data provided for {ylabel} comparison")
            return False
        
        # Extract depth data from first run (assume all have same depth grid)
        first_results = runs_data[0]
        if 'depth_nodes' not in first_results:
            self._show_error_plot(f"Missing depth data for {ylabel} comparison")
            return False
        
        depth = np.array(first_results['depth_nodes'])
        
        # Create plot
        ax = self.figure.add_subplot(111)
        
        # Plot model runs with different line styles
        for i, (results, label) in enumerate(zip(runs_data, run_labels)):
            # Extract variable data
            plot_data = None
            if f'final_{variable_name}' in results:
                plot_data = np.array(results[f'final_{variable_name}'])
            elif variable_name in results:
                data = np.array(results[variable_name])
                plot_data = data[-1, :] if data.ndim > 1 else data
            
            if plot_data is not None:
                # Use different line styles for different runs
                line_style = PlotStyle.get_line_style(i)
                
                # When overlay is enabled, use lines only (no markers)
                if overlay_data is not None:
                    ax.plot(plot_data, depth,
                           color=line_style['color'],
                           linestyle=line_style['linestyle'],
                           linewidth=line_style['linewidth'])
                else:
                    # Include markers when no overlay
                    marker_style = PlotStyle.get_marker_style(i)
                    ax.plot(plot_data, depth,
                           color=line_style['color'],
                           linestyle=line_style['linestyle'],
                           linewidth=line_style['linewidth'],
                           marker=marker_style['marker'],
                           markerfacecolor=marker_style['facecolor'],
                           markeredgecolor=marker_style['edgecolor'],
                           markersize=marker_style['markersize'],
                           markeredgewidth=marker_style['markeredgewidth'])
        
        # Add overlay data if provided
        if overlay_data is not None:
            self._plot_overlay_data(ax, overlay_data, variable_name, depth)
        
        # Format labels and styling
        xlabel = f'{ylabel} ({units})' if units else ylabel
        title = f'{ylabel} Profile Comparison'
        if overlay_data is not None:
            title += ' with Data Overlay'
        
        setup_depth_plot_styling(ax, xlabel, "Depth (cm)", title)
        
        # Collect line style info for each run
        line_styles_info = []
        for i in range(len(run_labels)):
            line_style = PlotStyle.get_line_style(i)
            marker_style = PlotStyle.get_marker_style(i) if overlay_data is None else None
            line_styles_info.append((line_style, marker_style))
        
        # Add positioned text labels including overlay data info
        self._add_positioned_run_labels(ax, run_labels, plot_type, line_styles_info, overlay_data)
        
        self.figure.tight_layout(pad=2.5)  # Increased padding to prevent cutoff
        self.figure.subplots_adjust(bottom=0.15, top=0.90, left=0.12, right=0.95)  # Extra margin control
        
        self.current_plot_type = f"{variable_name}_multi_run_comparison"
        self.current_data = {'runs_data': runs_data, 'overlay_data': overlay_data}
        
        return True
    
    def _add_positioned_run_labels(self, ax, run_labels: List[str], plot_type: str, line_styles_info: List = None, overlay_data=None):
        """Add run labels in specific corners based on plot type with line style indicators."""
        if not run_labels or not plot_type:
            return
        
        # Define corner positions based on plot type
        corner_positions = {
            "δ¹⁸O vs Depth": "bottom right",
            "Δ'¹⁷O vs Depth": "bottom left", 
            "Water Content vs Depth": "bottom left",
            "Temperature vs Depth": "bottom right"
        }
        
        position = corner_positions.get(plot_type, "bottom right")
        
        # Set text position parameters based on corner
        if position == "bottom right":
            x_pos, y_pos = 0.98, 0.02
            ha, va = 'right', 'bottom'
        elif position == "bottom left":
            x_pos, y_pos = 0.02, 0.02
            ha, va = 'left', 'bottom'
        elif position == "top right":
            x_pos, y_pos = 0.98, 0.98
            ha, va = 'right', 'top'
        else:  # top left
            x_pos, y_pos = 0.02, 0.98
            ha, va = 'left', 'top'
        
        # Format each run label across 3 lines with line style indicators
        formatted_labels = []
        for i, label in enumerate(run_labels):
            # Get line style info for this run
            line_indicator = ""
            if line_styles_info and i < len(line_styles_info):
                line_style, marker_style = line_styles_info[i]
                
                # Create more prominent line style indicator
                linestyle_symbol = {
                    '-': '━━━━━━',      # Solid line - longer and thicker
                    '--': '━━ ━━ ━━',  # Dashed line - clear dashes
                    '-.': '━━ ▪ ━━ ▪', # Dash-dot line - clear pattern
                    ':': '▪ ▪ ▪ ▪ ▪ ▪' # Dotted line - clear dots
                }.get(line_style.get('linestyle', '-'), '━━━━━━')
                
                # Add larger, more prominent marker symbol if present
                marker_symbol = ""
                if marker_style:
                    marker_map = {
                        'o': ' ⬤', 's': ' ⬛', '^': ' ▲', 'v': ' ▼', 
                        'D': ' ♦', 'P': ' ★', 'X': ' ✖', '+': ' ✚',
                        'h': ' ⬢', '*': ' ✦', 'p': ' ⬟', '<': ' ◀', '>': ' ▶'
                    }
                    marker_symbol = marker_map.get(marker_style.get('marker', ''), ' ⬤')
                
                line_indicator = f"[{linestyle_symbol}{marker_symbol}] "
            
            # Split the label into parts
            parts = label.split(' | ')
            if len(parts) >= 7:  # Simplified format: Run#, duration, forcing, atm, isotope, wind, soil
                line1 = f"{line_indicator}{parts[0]} | {parts[1]} | {parts[2]}"  # Line indicator + Run #X | duration | forcing type
                line2 = f"{parts[3]} | {parts[4]}"  # atmospheric | isotope info
                line3 = f"{parts[5]} | {parts[6]}"  # wind/surface | soil props (no grid info)
                formatted_labels.append(f"{line1}\n{line2}\n{line3}")
            else:
                # Fallback for incomplete labels
                formatted_labels.append(f"{line_indicator}{label}")
        
        # Join all runs with double line breaks for separation
        label_text = '\n\n'.join(formatted_labels)
        
        # Add overlay data information if present
        if overlay_data:
            overlay_markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h', '*']
            # Map matplotlib markers to Unicode symbols for text display
            marker_symbols = {
                'o': '○',    # Circle
                's': '□',    # Square
                '^': '△',    # Triangle up
                'D': '◇',    # Diamond
                'v': '▽',    # Triangle down
                '<': '◁',    # Triangle left
                '>': '▷',    # Triangle right
                'p': '⬟',    # Pentagon
                'h': '⬢',    # Hexagon
                '*': '✦'     # Star
            }
            overlay_lines = []
            
            # Process overlay data to get filenames
            if isinstance(overlay_data, list):
                datasets = overlay_data
            else:
                datasets = [{'filename': 'Data', 'data': overlay_data}]
            
            for i, dataset in enumerate(datasets):
                filename = dataset.get('filename', f'Dataset {i+1}') if isinstance(dataset, dict) else f'Dataset {i+1}'
                marker = overlay_markers[i % len(overlay_markers)]
                # Use corresponding Unicode symbol for the marker
                marker_symbol = marker_symbols.get(marker, '○')
                overlay_lines.append(f"[{marker_symbol}] {filename}")
            
            # Add separator and overlay data section
            if overlay_lines:
                label_text += "\n\n" + "DATA FILES:\n" + '\n'.join(overlay_lines)
        
        # Add text with background box for readability
        ax.text(x_pos, y_pos, label_text, transform=ax.transAxes,
                fontsize=8, ha=ha, va=va,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', 
                         edgecolor='gray', alpha=0.9))
    
    def _plot_overlay_data(self, ax, overlay_data, variable_name, model_depth):
        """Plot experimental overlay data with color styling for multiple datasets."""
        try:
            import pandas as pd
            
            # Handle multiple overlay datasets
            if not overlay_data:
                return
            
            # Define hollow markers for overlay data (black and white professional styling)
            overlay_markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h', '*']
            
            # If overlay_data is a list of dataset dictionaries
            if isinstance(overlay_data, list):
                datasets = overlay_data
            else:
                # Legacy support - single dataset as DataFrame
                datasets = [{'filename': 'Data', 'data': overlay_data}]
            
            for i, dataset in enumerate(datasets):
                # Extract data and filename
                if isinstance(dataset, dict) and 'data' in dataset:
                    data = dataset['data']
                    filename = dataset.get('filename', f'Dataset {i+1}')
                else:
                    # Legacy support
                    data = dataset
                    filename = f'Dataset {i+1}'
                
                # Convert to DataFrame if not already
                if not isinstance(data, pd.DataFrame):
                    data = pd.DataFrame(data)
                
                # Map variable names for overlay data
                overlay_variable_name = variable_name
                if variable_name == 'delta_prime':  # Model uses 'delta_prime' for Δ'¹⁷O
                    overlay_variable_name = 'D17O'  # Overlay data uses 'D17O'
                
                # Check required columns
                required_cols = ['depth', overlay_variable_name]
                missing_cols = [col for col in required_cols if col not in data.columns]
                if missing_cols:
                    print(f"Warning: Overlay data '{filename}' missing columns: {missing_cols}")
                    continue
                
                # Extract overlay data
                overlay_depth = data['depth'].values
                overlay_values = data[overlay_variable_name].values
                
                # Use different hollow marker for each dataset
                marker = overlay_markers[i % len(overlay_markers)]
                
                # Plot with transparent markers only (no connecting lines)
                ax.scatter(overlay_values, overlay_depth,
                          facecolors='none',   # Transparent (see-through)
                          edgecolors='black',  # Black outline
                          s=60,  # Larger marker size (s is area, so 60 is quite large)
                          marker=marker,
                          linewidth=1.5,
                          label=f'{filename}',
                          alpha=1.0,
                          zorder=10)  # Ensure overlay points are on top
                   
        except Exception as e:
            print(f"Warning: Could not plot overlay data: {e}")


class HighDPINavigationToolbar(NavigationToolbar2Tk):
    """Custom navigation toolbar that saves plots at high DPI."""
    
    def save_figure(self, *args):
        """Override save to use high DPI (300) instead of figure's display DPI."""
        filetypes = self.canvas.get_supported_filetypes().copy()
        default_filetype = self.canvas.get_default_filetype()
        
        # Sort by extension for consistent dialog
        sorted_filetypes = sorted(filetypes.items())
        tk_filetypes = [(desc, f'*.{ext}') for ext, desc in sorted_filetypes]
        
        # Show save dialog
        filename = filedialog.asksaveasfilename(
            parent=self.canvas.get_tk_widget().master,
            title='Save plot as...',
            filetypes=tk_filetypes,
            defaultextension=f'.{default_filetype}'
        )
        
        if filename:
            try:
                # Save at high DPI (300) regardless of figure's display DPI
                self.canvas.figure.savefig(filename, dpi=300, bbox_inches='tight', 
                                         facecolor='white', edgecolor='none')
            except Exception as e:
                messagebox.showerror("Save Error", f"Failed to save plot:\n{str(e)}")


class PlotCanvas:
    """Wrapper for matplotlib canvas in tkinter with navigation toolbar."""
    
    def __init__(self, parent: tk.Widget, figure: Figure):
        """
        Initialize plot canvas.
        
        Args:
            parent: Parent tkinter widget
            figure: Matplotlib Figure object
        """
        self.parent = parent
        self.figure = figure
        
        # Create canvas
        self.canvas = FigureCanvasTkAgg(figure, parent)
        self.canvas_widget = self.canvas.get_tk_widget()
        
        # Create custom navigation toolbar that saves at high DPI
        self.toolbar = HighDPINavigationToolbar(self.canvas, parent)
        self.toolbar.update()
        
        # Clear any automatic geometry management from toolbar
        try:
            self.toolbar.pack_forget()
        except tk.TclError:
            pass
        
        # Track which geometry manager we're using
        self._geometry_manager = None
    
    def pack(self, **kwargs):
        """Pack canvas and toolbar."""
        if self._geometry_manager == 'grid':
            self._clear_grid()
        self._geometry_manager = 'pack'
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_widget.pack(fill=tk.BOTH, expand=True, **kwargs)
    
    def grid(self, row: int, column: int = 0, **kwargs):
        """Grid canvas and toolbar with toolbar at bottom."""
        if self._geometry_manager == 'pack':
            self._clear_pack()
        self._geometry_manager = 'grid'
        
        # Remove sticky from kwargs to avoid conflicts
        kwargs.pop('sticky', None)
        
        # Clear any existing geometry managers on toolbar first
        try:
            self.toolbar.pack_forget()
        except tk.TclError:
            pass
        
        # Configure parent grid weights to give canvas most of the space
        self.parent.rowconfigure(row, weight=1)      # Canvas gets most space
        self.parent.rowconfigure(row+1, weight=0)    # Toolbar gets minimal space
        
        # Canvas on top, toolbar on bottom
        self.canvas_widget.grid(row=row, column=column, 
                               sticky="nsew", **kwargs)
        self.toolbar.grid(row=row+1, column=column, sticky="ew", **kwargs)
    
    def _clear_pack(self):
        """Clear pack geometry manager."""
        try:
            self.canvas_widget.pack_forget()
            self.toolbar.pack_forget()
        except tk.TclError:
            pass
    
    def _clear_grid(self):
        """Clear grid geometry manager.""" 
        try:
            self.canvas_widget.grid_forget()
            self.toolbar.grid_forget()
        except tk.TclError:
            pass
    
    def destroy(self):
        """Clean up canvas and toolbar."""
        if self._geometry_manager == 'pack':
            self._clear_pack()
        elif self._geometry_manager == 'grid':
            self._clear_grid()
        self.toolbar.destroy()
        self.canvas_widget.destroy()
        self._geometry_manager = None
    
    def draw(self):
        """Refresh the canvas."""
        self.canvas.draw()


def plot_target_data_with_uncertainties(ax, target_data, isotope='d18O'):
    """
    Plot target data with both depth and isotope uncertainty error bars
    
    Args:
        ax: Matplotlib axes object
        target_data: DataFrame with target data including uncertainty columns
        isotope: 'd18O' or 'D17O' to specify which isotope to plot
    """
    depths = target_data['depth'].values
    depth_unc = target_data['depth_uncertainty'].values
    
    if isotope == 'd18O':
        values = target_data['d18O'].values
        value_unc = target_data['d18O_uncertainty'].values
        ylabel = 'δ18O (‰)'
        color = PlotStyle.BLACK
    else:  # D17O
        values = target_data['D17O'].values
        value_unc = target_data['D17O_uncertainty'].values
        ylabel = "Δ'17O (per meg)"
        color = PlotStyle.DARK_GRAY
    
    # Plot data points with error bars in both directions
    ax.errorbar(depths, values, 
                xerr=depth_unc,           # Depth uncertainty (horizontal error bars)
                yerr=value_unc,           # Isotope uncertainty (vertical error bars)
                fmt='o',                  # Circle markers
                color=color,
                markerfacecolor='white',
                markeredgecolor=color,
                markeredgewidth=PlotStyle.MARKER_EDGE_WIDTH,
                markersize=PlotStyle.MARKER_SIZE,
                capsize=3,                # Error bar cap size
                capthick=1,
                ecolor=color,
                linewidth=PlotStyle.LINE_WIDTH,
                label='Target data ± uncertainty',
                zorder=10)               # Plot on top
    
    # Optionally add uncertainty rectangles for visualization
    for i in range(len(depths)):
        rect = plt.Rectangle(
            (depths[i] - depth_unc[i], values[i] - value_unc[i]),
            2 * depth_unc[i], 
            2 * value_unc[i],
            alpha=0.1, 
            facecolor=color, 
            edgecolor='none',
            zorder=1
        )
        ax.add_patch(rect)
    
    # Apply standard styling
    setup_depth_plot_styling(ax, 'Depth (cm)', ylabel)
    ax.legend(fontsize=PlotStyle.LEGEND_SIZE)


def plot_compliant_model_outputs(ax, compliant_evaluations, target_data, isotope='d18O'):
    """
    Plot all compliant model outputs with target data and uncertainties
    
    Args:
        ax: Matplotlib axes object
        compliant_evaluations: List of evaluation records that passed uncertainty filtering
        target_data: DataFrame with target data including uncertainties
        isotope: 'd18O' or 'D17O' to specify which isotope to plot
    """
    # Plot target data with uncertainties first
    plot_target_data_with_uncertainties(ax, target_data, isotope)
    
    # Plot all compliant model runs
    alpha_val = max(0.1, min(0.3, 1.0 / len(compliant_evaluations)))  # Adjust alpha based on number of models
    
    for i, eval_record in enumerate(compliant_evaluations):
        if 'full_model_outputs' not in eval_record:
            continue
            
        model_outputs = eval_record['full_model_outputs']
        depths = model_outputs['depths']
        
        if isotope == 'd18O':
            values = model_outputs['d18O']
            color = PlotStyle.MEDIUM_GRAY
        else:
            values = model_outputs['D17O']
            color = PlotStyle.LIGHT_GRAY
        
        ax.plot(depths, values, '-', 
                color=color, 
                alpha=alpha_val, 
                linewidth=0.8, 
                zorder=2)
    
    # Add labels for clarity
    ax.plot([], [], '-', color=PlotStyle.MEDIUM_GRAY, alpha=0.5, 
            linewidth=1.5, label=f'Compliant models (n={len(compliant_evaluations)})')
    ax.legend(fontsize=PlotStyle.LEGEND_SIZE)


def create_uncertainty_comparison_plot(uncertainty_data: Dict, target_data, figsize=(12, 8)):
    """
    Create comprehensive uncertainty analysis visualization
    
    Args:
        uncertainty_data: Dictionary containing uncertainty analysis results
        target_data: DataFrame with target data including uncertainties
        figsize: Figure size tuple
        
    Returns:
        matplotlib Figure object
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
    
    compliant_evaluations = uncertainty_data['compliant_evaluations']
    
    # Top row: Model outputs vs target data
    plot_compliant_model_outputs(ax1, compliant_evaluations, target_data, 'd18O')
    ax1.set_title('δ18O: Compliant Models vs Target Data', fontsize=PlotStyle.TITLE_SIZE)
    
    plot_compliant_model_outputs(ax2, compliant_evaluations, target_data, 'D17O')
    ax2.set_title("Δ'17O: Compliant Models vs Target Data", fontsize=PlotStyle.TITLE_SIZE)
    
    # Bottom row: Parameter distributions
    param_stats = uncertainty_data['parameter_statistics']
    
    # Plot parameter ranges
    param_names = list(param_stats.keys())
    param_ranges = [param_stats[param]['range_95ci'] for param in param_names]
    param_means = [param_stats[param]['mean'] for param in param_names]
    
    y_pos = np.arange(len(param_names))
    
    # Parameter range plot
    for i, (param, (lower, upper), mean) in enumerate(zip(param_names, param_ranges, param_means)):
        ax3.barh(i, upper - lower, left=lower, 
                color=PlotStyle.LIGHT_GRAY, alpha=0.7, height=0.6)
        ax3.plot(mean, i, 'o', color=PlotStyle.BLACK, markersize=6, markerfacecolor='white')
    
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(param_names, fontsize=PlotStyle.TICK_SIZE)
    ax3.set_xlabel('Parameter Value', fontsize=PlotStyle.LABEL_SIZE)
    ax3.set_title('Parameter Uncertainty Ranges (95% CI)', fontsize=PlotStyle.TITLE_SIZE)
    ax3.grid(True, alpha=0.3)
    
    # Compliance summary
    compliance_summary = uncertainty_data.get('compliance_rate', 0) * 100
    n_compliant = uncertainty_data.get('n_compliant_samples', 0)
    n_total = uncertainty_data.get('total_samples', 1)
    
    ax4.text(0.5, 0.7, f'Uncertainty Analysis Summary', 
             ha='center', va='center', fontsize=PlotStyle.TITLE_SIZE, 
             weight='bold', transform=ax4.transAxes)
    
    ax4.text(0.5, 0.5, f'Compliant Models: {n_compliant:,} / {n_total:,}', 
             ha='center', va='center', fontsize=PlotStyle.LABEL_SIZE, 
             transform=ax4.transAxes)
    
    ax4.text(0.5, 0.4, f'Compliance Rate: {compliance_summary:.1f}%', 
             ha='center', va='center', fontsize=PlotStyle.LABEL_SIZE, 
             transform=ax4.transAxes)
    
    ax4.text(0.5, 0.2, 'Models pass if ANY point within\ndepth uncertainty has EITHER\nisotope within uncertainty bounds\nfor ALL target data points', 
             ha='center', va='center', fontsize=PlotStyle.TICK_SIZE, 
             style='italic', transform=ax4.transAxes)
    
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')
    
    plt.tight_layout()
    return fig
