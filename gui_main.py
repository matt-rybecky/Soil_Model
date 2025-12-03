#!/usr/bin/env python3
"""
Soil Evaporation Model - Main GUI Application

Interactive desktop application for soil water evaporation modeling with 
triple oxygen isotope tracking. Supports single model runs with visualization.

Authors: Dan Breecker (UT Austin), Matthew Rybecky (UNM), Catt Peshek (UNM)
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
from matplotlib.figure import Figure
from pathlib import Path
from datetime import datetime
import warnings
from typing import Dict, Any, Optional

warnings.filterwarnings('ignore')

from soil_model import SoilEvaporationModel
from gui_utils import DataPathManager, GUIUtils, StandardStyles
from plotting_utils import SoilEvaporationPlotter, PlotCanvas, PlotStyle
from config_manager import ConfigurationManager, GUIConfigManager, ModelConfiguration, load_config, ERA5Forcing
from output_data_manager import OutputDataManager



class SoilEvaporationApp:
    """Main soil evaporation model application."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Soil Evaporation Model")
        self.root.geometry("1400x800")
        self.root.minsize(1200, 700)  # Compact single-frame layout
        
        # Initialize core components
        self.output_dir = Path(__file__).parent / 'RESULTS_ARRAYS'
        self.output_dir.mkdir(exist_ok=True)
        
        self.path_manager = DataPathManager()
        self.config_manager = ConfigurationManager()
        self.gui_config_manager = GUIConfigManager(self.config_manager)
        self.config = self.config_manager.current_config
        self.output_data_manager = OutputDataManager(self.output_dir)
        
        # Initialize plotting with better aspect ratio (low DPI for compact GUI display)
        self.results_figure = Figure(figsize=(5, 6), dpi=80)  # Taller, narrower plot, low DPI for compact display
        self.results_figure.subplots_adjust(left=0.12, right=0.95, top=0.95, bottom=0.10)
        self.plotter = SoilEvaporationPlotter(self.results_figure)
        
        # State variables
        self.model_results = None
        self.current_model = None
        
        # Performance caches
        self._run_data_cache = {}
        self._run_metadata_cache = {}
        self._formatted_run_cache = {}
        
        self.create_widgets()
        self.refresh_data_sources()
    
    def refresh_data_sources(self):
        """Refresh ERA5 files and available runs."""
        self._refresh_era5_files()
        self._refresh_available_runs()
    
    def _refresh_era5_files(self):
        """Refresh ERA5 file list."""
        era5_files = []
        era5_data_dir = Path(__file__).parent / "ERA5_DATA"
        
        if era5_data_dir.exists():
            era5_files.extend([f.name for f in era5_data_dir.glob("*.csv")])
        
        # Check current directory
        current_dir = Path(__file__).parent
        era5_files.extend([f.name for f in current_dir.glob("era5*.csv")])
        era5_files.extend([f.name for f in current_dir.glob("sample_era5*.csv")])
        
        era5_files = sorted(list(set(era5_files)))
        
        if era5_files:
            self.era5_file_combo['values'] = era5_files
            if self.era5_file_var.get() not in era5_files:
                self.era5_file_var.set(era5_files[0])
        else:
            self.era5_file_combo['values'] = ["No ERA5 files found"]
            self.era5_file_var.set("No ERA5 files found")
    
    def _refresh_available_runs(self):
        """Refresh available model runs - now with lazy loading for performance."""
        try:
            # Only get the basic run list, don't load metadata yet
            raw_runs = self.output_data_manager.get_available_runs()
            
            if raw_runs:
                # Just store the basic run info with sequential numbers
                self.available_runs = []
                for i, run_info in enumerate(raw_runs, 1):
                    # Add run number without loading metadata
                    run_info_copy = run_info.copy()
                    run_info_copy['run_number'] = i
                    self.available_runs.append(run_info_copy)
                
                # Clear cached formats since runs changed
                self._formatted_run_cache.clear()
                
            else:
                self.available_runs = []
                
        except Exception as e:
            print(f"Error refreshing runs: {e}")
            self.available_runs = []
        
    
    def create_widgets(self):
        """Create consolidated single-frame GUI."""
        # Configure root grid for responsive resizing
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # Main container frame
        main_frame = ttk.Frame(self.root, padding="5")
        main_frame.grid(row=0, column=0, sticky="nsew")
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(0, weight=1)
        
        # Create tabbed interface
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.grid(row=0, column=0, sticky="nsew")
        
        # Create Model Run tab (original functionality)
        self.model_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.model_tab, text="Model Run")
        
        # Configure model tab grid weights  
        self.model_tab.columnconfigure(0, weight=2)  # Left panel - model parameters
        self.model_tab.columnconfigure(1, weight=3)  # Right panel - plot
        self.model_tab.rowconfigure(0, weight=4)     # Top area - main content
        self.model_tab.rowconfigure(1, weight=1)     # Bottom - selection controls
        
        # Create the main sections in the model tab (keeping all original functionality)
        self.create_model_section(self.model_tab)    # Left panel - all original model controls
        self.create_plot_section(self.model_tab)     # Right panel - plot area
        self.create_results_controls(self.model_tab) # Bottom - selection controls
        
        # Add Parameter Fitting tab
        self.add_parameter_fitting_tab()
        
        # Register all GUI variables for automated config synchronization
        self._register_gui_variables_for_autosync()
    
    def create_model_section(self, parent):
        """Create model controls panel."""
        model_frame = ttk.Frame(parent, padding="5")
        model_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 2), pady=(0, 2))
        
        # Configuration parameters
        config_frame = GUIUtils.create_section_frame(model_frame, "Model Parameters", row=0, columnspan=2)
        config_frame.grid(sticky=(tk.W, tk.E), pady=(0, 5))
        
        self._create_atmospheric_section(config_frame)
        self._create_soil_section(config_frame)
        self._create_numerical_section(config_frame)
        
        # Configure grid weights
        for i in range(2):
            config_frame.columnconfigure(i, weight=1)
    
    def create_plot_section(self, parent):
        """Create right panel with plot area.""" 
        # Plot area (same as original results tab plot area)
        plot_area_frame = ttk.LabelFrame(parent, text="Visualization", padding="2")
        plot_area_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 10), pady=(10, 2))
        
        # Setup plot canvas (lazy loading) - exactly like original
        self.plot_area_frame = plot_area_frame
        self.plot_canvas = None
        self._plot_canvas_created = False
        
        self.canvas_placeholder = ttk.Label(plot_area_frame, 
                                          text="Select a run and visualization option...", 
                                          font=('Arial', 12), foreground='gray')
        self.canvas_placeholder.grid(row=0, column=0, padx=20, pady=50)  # Use grid consistently
        
        # Configure plot area weights (same as original)
        plot_area_frame.columnconfigure(0, weight=1)
        plot_area_frame.rowconfigure(0, weight=1)
        
        self._show_empty_plot()
    
    def create_results_controls(self, parent):
        """Create bottom panel with results controls (same as original results tab top)."""
        controls_frame = ttk.Frame(parent, padding="5")
        controls_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        
        # Configure main results frame - same as original
        controls_frame.columnconfigure(0, weight=4)  # Data Selection - much wider
        controls_frame.columnconfigure(1, weight=1)  # Data Overlay - narrower
        controls_frame.columnconfigure(2, weight=1)  # Visualization - narrower
        
        # Exactly the same three sections as original results tab
        # Data Selection
        data_frame = ttk.LabelFrame(controls_frame, text="Data Selection", padding="3")
        data_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N), padx=(0, 2))
        data_frame.columnconfigure(0, weight=1)
        
        self._create_data_selection_controls(data_frame)
        
        # Data Overlay
        overlay_frame = ttk.LabelFrame(controls_frame, text="Data Overlay", padding="3")
        overlay_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N), padx=2)
        overlay_frame.columnconfigure(0, weight=1)
        
        self._create_data_overlay_controls(overlay_frame)
        
        # Visualization Options
        plot_frame = ttk.LabelFrame(controls_frame, text="Visualization Options", padding="3")
        plot_frame.grid(row=0, column=2, sticky=(tk.W, tk.E, tk.N), padx=(2, 0))
        plot_frame.columnconfigure(0, weight=1)
        
        self._create_visualization_controls(plot_frame)
    
    def _create_data_selection_controls(self, parent):
        """Create data selection controls (extracted from original results tab)."""
        # Model runs selection (dropdown style) - exactly as original
        self.selected_runs_var = tk.StringVar(value="Select runs...")
        
        # Get available model runs
        self.available_runs = []
        self.run_lookup = {}
        self._refresh_available_runs()
        
        self.runs_combo = ttk.Combobox(parent, textvariable=self.selected_runs_var,
                                      values=["Select runs..."] + [self._format_run_display(run) for run in self.available_runs],
                                      width=30, state="readonly")
        self.runs_combo.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 3))
        self.runs_combo.bind('<<ComboboxSelected>>', self._on_run_selected)
        
        # Refresh button
        ttk.Button(parent, text="Refresh", command=self._refresh_runs_dropdown).grid(row=1, column=0, sticky=tk.W, pady=(0, 3))
        
        # Selected runs display area (compact)
        self.selected_runs_frame = ttk.Frame(parent)
        self.selected_runs_frame.grid(row=2, column=0, sticky=(tk.W, tk.E))
        self.selected_runs_frame.columnconfigure(0, weight=1)
        
        # Store selected runs data
        self.selected_runs_data = []
        self.selected_run_names = []
    
    def _create_data_overlay_controls(self, parent):
        """Create data overlay controls (extracted from original results tab)."""
        # Data files selection (dropdown style) - exactly as original
        self.selected_data_files_var = tk.StringVar(value="Select data files...")
        self.available_data_files = self._get_available_data_files()
        
        self.data_files_combo = ttk.Combobox(parent, textvariable=self.selected_data_files_var,
                                            values=["Select data files..."] + self.available_data_files,
                                            width=30, state="readonly")
        self.data_files_combo.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 3))
        self.data_files_combo.bind('<<ComboboxSelected>>', self._on_data_file_selected)
        
        # Selected data files display area (compact)
        self.selected_data_frame = ttk.Frame(parent)
        self.selected_data_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))
        self.selected_data_frame.columnconfigure(0, weight=1)
        
        # Store overlay data
        self.overlay_data = []
        self.selected_data_files = []
    
    def _create_visualization_controls(self, parent):
        """Create visualization controls (extracted from original results tab)."""
        self.plot_types = [
            "Depth Profiles (All Variables)", "Water Content vs Depth", "Temperature vs Depth",
            "δ¹⁸O vs Depth", "Δ'¹⁷O vs Depth", "Mass Balance Tracking", 
            "Mass Change Rate Heatmap", "Vapor Saturation Heatmap", "Water Content Evolution Heatmap", "Temperature Evolution Heatmap", 
            "δ¹⁸O Evolution Heatmap", "Δ'¹⁷O Evolution Heatmap"
        ]
        
        self.plot_type_var = tk.StringVar(value=self.plot_types[0])
        self.plot_type_combo = ttk.Combobox(parent, textvariable=self.plot_type_var,
                                           values=self.plot_types, width=30, state="readonly")
        self.plot_type_combo.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 3))
        
        self.create_plot_btn = ttk.Button(parent, text="Create Plot", 
                                         command=self.create_selected_plot, state="disabled")
        self.create_plot_btn.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 3))
    
    
    def _create_atmospheric_section(self, parent):
        """Create atmospheric parameters section with environmental forcing toggle."""
        atm_frame = GUIUtils.create_section_frame(parent, "Atmospheric Conditions", row=0)
        atm_frame.grid(sticky=(tk.W, tk.E, tk.N), padx=(0, 5))
        
        # Environmental forcing toggle
        self.environmental_forcing_var = tk.BooleanVar(value=False)
        forcing_frame = ttk.Frame(atm_frame)
        forcing_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        tk.Label(forcing_frame, text="Environmental Forcing:", font=StandardStyles.HEADER_FONT).grid(row=0, column=0, sticky=tk.W)
        self.forcing_toggle = tk.Checkbutton(forcing_frame, text="Use ERA5 Data", 
                                           variable=self.environmental_forcing_var,
                                           font=StandardStyles.BODY_FONT,
                                           command=self._on_environmental_forcing_changed)
        self.forcing_toggle.grid(row=0, column=1, sticky=tk.W, padx=(10, 0))
        
        # ERA5 section (shown when environmental forcing is enabled)
        self.era5_section_frame = ttk.Frame(atm_frame)
        self.era5_section_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self._create_era5_controls()
        
        # Create remaining sections (will be positioned dynamically)
        self._create_remaining_atmospheric_sections(atm_frame)
        
        # Initialize visibility
        self._update_environmental_forcing_visibility()
    
    def _create_remaining_atmospheric_sections(self, parent):
        """Create isotope sections (will be positioned dynamically)."""
        # Store parent for dynamic repositioning
        self.atm_parent = parent
        
        # Create constant atmospheric controls section (hidden when ERA5 is enabled)
        self.constant_atm_section_frame = ttk.Frame(parent)
        self._create_constant_atmospheric_controls()
        
        # Isotope parameters separator and entries
        self.isotope_separator = ttk.Separator(parent, orient='horizontal')
        self.isotope_frame = ttk.Frame(parent)
        
        self.gui_config_manager.create_parameter_entry(self.isotope_frame, "atmospheric.d18O_rain", "Rain δ¹⁸O (‰):", row=0)
        self.gui_config_manager.create_parameter_entry(self.isotope_frame, "atmospheric.D_prime_17O_rain", "Rain Δ'¹⁷O (per meg):", row=1)
        self.gui_config_manager.create_parameter_entry(self.isotope_frame, "atmospheric.d18O_vapor", "Vapor δ¹⁸O (‰):", row=2)
        self.gui_config_manager.create_parameter_entry(self.isotope_frame, "atmospheric.D_prime_17O_vapor", "Vapor Δ'¹⁷O (per meg):", row=3)
    
    def _create_era5_controls(self):
        """Create ERA5 data controls within the ERA5 section frame."""
        frame = self.era5_section_frame
        
        # ERA5 status display
        tk.Label(frame, text="ERA5 Data Status:", font=StandardStyles.HEADER_FONT).grid(row=0, column=0, sticky=tk.W, columnspan=2)
        self.era5_status_label = GUIUtils.create_status_label(frame, "Select ERA5 file", row=1, columnspan=2)
        
        # ERA5 data displays
        self.temp_range_var = tk.StringVar(value="--")
        temp_label, self.temp_range_display = GUIUtils.create_labeled_entry(frame, "Temperature Range:", self.temp_range_var, row=2)
        self.temp_range_display.config(state="readonly")
        
        self.humidity_range_var = tk.StringVar(value="--")
        humidity_label, self.humidity_range_display = GUIUtils.create_labeled_entry(frame, "Humidity Range:", self.humidity_range_var, row=3)
        self.humidity_range_display.config(state="readonly")
        
        self.time_period_var = tk.StringVar(value="--")
        time_label, self.time_period_display = GUIUtils.create_labeled_entry(frame, "Time Period:", self.time_period_var, row=4)
        self.time_period_display.config(state="readonly")
        
        # ERA5 file selection
        self._create_era5_file_selector(frame)
    
    def _on_environmental_forcing_changed(self):
        """Handle environmental forcing toggle change."""
        self._update_environmental_forcing_visibility()
    
    def _on_timestep_mode_changed(self):
        """Handle timestep mode selection change."""
        # Remove both spinboxes first
        self.timestep_mult_spinbox.pack_forget()
        self.timestep_sec_spinbox.pack_forget()
        
        # Show the appropriate spinbox based on mode
        if self.timestep_mode_var.get() == "multiplier":
            self.timestep_mult_spinbox.pack(side=tk.LEFT)
            self.create_tooltip(self.timestep_mult_spinbox, "Backward Euler timestep multiplier\n(0.1-1 = slower/more accurate, 2+ = faster/less accurate)")
        else:  # direct mode
            self.timestep_sec_spinbox.pack(side=tk.LEFT)
            self.create_tooltip(self.timestep_sec_spinbox, "Direct timestep specification in seconds")
    
    def _update_environmental_forcing_visibility(self):
        """Show/hide environmental forcing controls and reposition other sections."""
        if self.environmental_forcing_var.get():
            # ERA5 enabled - show ERA5 section, hide constant controls
            self.era5_section_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
            self.constant_atm_section_frame.grid_remove()
            
            # Position isotope section after ERA5
            self.isotope_separator.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
            self.isotope_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        else:
            # ERA5 disabled - hide ERA5 section, show constant controls
            self.era5_section_frame.grid_remove()
            self.constant_atm_section_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
            
            # Position isotope section after constant controls
            self.isotope_separator.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
            self.isotope_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
    
    def _create_constant_atmospheric_controls(self):
        """Create constant atmospheric parameter controls for non-ERA5 mode."""
        frame = self.constant_atm_section_frame
        
        # Status label
        tk.Label(frame, text="Constant Atmospheric Conditions:", font=StandardStyles.HEADER_FONT).grid(
            row=0, column=0, sticky=tk.W, columnspan=2)
        
        # Air Temperature control
        self.constant_air_temp_var = tk.DoubleVar(value=self.config.atmospheric.mean_air_temperature)
        ttk.Label(frame, text="Air Temperature (°C):").grid(row=1, column=0, sticky=tk.W)
        ttk.Spinbox(frame, from_=-50, to=50, increment=0.5, 
                   textvariable=self.constant_air_temp_var, width=10, format="%.1f").grid(row=1, column=1, padx=(5, 0))
        
        # Relative Humidity control
        self.constant_humidity_var = tk.DoubleVar(value=self.config.atmospheric.relative_humidity)
        ttk.Label(frame, text="Relative Humidity (%):").grid(row=2, column=0, sticky=tk.W)
        ttk.Spinbox(frame, from_=0, to=100, increment=1, 
                   textvariable=self.constant_humidity_var, width=10, format="%.1f").grid(row=2, column=1, padx=(5, 0))
        
        # Air Pressure control (default to standard atmosphere)
        self.constant_pressure_var = tk.DoubleVar(value=101325.0)  # Pa
        ttk.Label(frame, text="Air Pressure (Pa):").grid(row=3, column=0, sticky=tk.W)
        ttk.Spinbox(frame, from_=90000, to=110000, increment=100, 
                   textvariable=self.constant_pressure_var, width=10, format="%.0f").grid(row=3, column=1, padx=(5, 0))
        
        # Wind Speed control
        self.wind_speed_var = tk.DoubleVar(value=self.config.atmospheric.wind_speed)
        ttk.Label(frame, text="Wind Speed (m/s):").grid(row=4, column=0, sticky=tk.W)
        ttk.Spinbox(frame, from_=0.1, to=20, increment=0.1, 
                   textvariable=self.wind_speed_var, width=10, format="%.1f").grid(row=4, column=1, padx=(5, 0))
        
        # Surface Roughness control
        self.surface_roughness_var = tk.DoubleVar(value=self.config.atmospheric.surface_roughness)
        ttk.Label(frame, text="Surface Roughness (cm):").grid(row=5, column=0, sticky=tk.W)
        ttk.Spinbox(frame, from_=0.001, to=10, increment=0.001, 
                   textvariable=self.surface_roughness_var, width=10, format="%.3f").grid(row=5, column=1, padx=(5, 0))
    
    def _create_era5_file_selector(self, parent):
        """Create ERA5 file selection widgets."""
        ttk.Label(parent, text="ERA5 Dataset:").grid(row=5, column=0, columnspan=2, sticky=tk.W)
        era5_frame = ttk.Frame(parent)
        era5_frame.grid(row=6, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=(5, 0))
        
        self.era5_file_var = tk.StringVar(value="sample_era5_summer2023.csv")
        self.era5_file_combo = ttk.Combobox(era5_frame, textvariable=self.era5_file_var, 
                                           width=25, state="readonly")
        self.era5_file_combo.grid(row=0, column=0, sticky=tk.W)
        self.era5_file_combo.bind('<<ComboboxSelected>>', self.on_era5_selection_changed)
        
        ttk.Button(era5_frame, text="↻", width=3, command=self._refresh_era5_files).grid(row=0, column=1, padx=(2, 0))
        ttk.Button(era5_frame, text="Browse...", command=self.browse_era5_file).grid(row=0, column=2, padx=(2, 0))
    
    def _create_soil_section(self, parent):
        """Create soil parameters section."""
        soil_frame = ttk.LabelFrame(parent, text="Soil Properties", padding="5")
        soil_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N), padx=(5, 0))
        
        # Basic soil parameters (excluding water content - now handled by profile section)
        basic_params = [
            ("Soil Depth (cm):", "depth_var", self.config.soil.depth, 50, 300, 1),
            ("Total Porosity:", "porosity_var", self.config.soil.total_porosity, 0.1, 0.9, 0.01),
            ("Tortuosity:", "tortuosity_var", self.config.soil.tortuosity, 0.1, 1.0, 0.01),
            ("Theta Diffusion:", "theta_diff_var", self.config.constants.theta_diff, 0.500, 0.520, 0.001),
            ("Water Threshold:", "water_threshold_var", self.config.soil.water_content_threshold, 0.00001, 0.001, 0.00001),
            ("Depth Step (cm):", "depth_step_var", self.config.numerical.depth_step, 0.5, 5.0, 0.5)
        ]
        
        for i, (label, var_name, default, min_val, max_val, increment) in enumerate(basic_params):
            ttk.Label(soil_frame, text=label).grid(row=i, column=0, sticky=tk.W)
            var = tk.DoubleVar(value=default)
            setattr(self, var_name, var)
            
            format_str = "%.5f" if increment < 0.001 else "%.3f" if increment == 0.001 else None
            spin = ttk.Spinbox(soil_frame, from_=min_val, to=max_val, increment=increment, 
                              textvariable=var, width=10, format=format_str)
            spin.grid(row=i, column=1, sticky=tk.W, padx=(5, 0))
        
        # Water Content Profile Section
        water_content_rows = 4  # separator, header, type selection, params frame
        self._create_water_content_profile_section(soil_frame, start_row=len(basic_params))
        
        # Temperature Profile Section 
        temp_profile_start_row = len(basic_params) + water_content_rows
        self._create_temperature_profile_section(soil_frame, start_row=temp_profile_start_row)
    

    def _create_water_content_profile_section(self, parent, start_row):
        """Create water content profile initialization section."""
        # Section separator
        ttk.Separator(parent, orient='horizontal').grid(row=start_row, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        # Profile type selection
        ttk.Label(parent, text="Water Content Profile:", font=StandardStyles.HEADER_FONT).grid(row=start_row+1, column=0, columnspan=2, sticky=tk.W)
        
        profile_config = self.config.soil.water_content_profile
        self.profile_type_var = tk.StringVar(value=profile_config.profile_type)
        
        profile_frame = ttk.Frame(parent)
        profile_frame.grid(row=start_row+2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(profile_frame, text="Profile Type:").grid(row=0, column=0, sticky=tk.W)
        self.profile_type_combo = ttk.Combobox(profile_frame, 
                                             textvariable=self.profile_type_var,
                                             values=["constant", "linear", "exponential", "from_file"],
                                             state="readonly", width=12)
        self.profile_type_combo.grid(row=0, column=1, padx=(5, 0), sticky=tk.W)
        self.profile_type_combo.bind('<<ComboboxSelected>>', self._on_profile_type_changed)
        
        # Dynamic parameter frames
        self.profile_params_frame = ttk.Frame(parent)
        self.profile_params_frame.grid(row=start_row+3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self._create_profile_parameter_frames()
        self._update_profile_visibility()
    
    def _create_profile_parameter_frames(self):
        """Create parameter input frames for each profile type."""
        profile_config = self.config.soil.water_content_profile
        
        # Constant profile frame
        self.constant_frame = ttk.Frame(self.profile_params_frame)
        self.constant_value_var = tk.DoubleVar(value=profile_config.constant_value)
        ttk.Label(self.constant_frame, text="Water Content:").grid(row=0, column=0, sticky=tk.W)
        ttk.Spinbox(self.constant_frame, from_=0.001, to=0.1, increment=0.001, 
                   textvariable=self.constant_value_var, width=10, format="%.3f").grid(row=0, column=1, padx=(5, 0))
        ttk.Label(self.constant_frame, text="cm³/cm³").grid(row=0, column=2, padx=(5, 0))
        
        # Linear profile frame
        self.linear_frame = ttk.Frame(self.profile_params_frame)
        self.surface_value_var = tk.DoubleVar(value=profile_config.surface_value)
        self.bottom_value_var = tk.DoubleVar(value=profile_config.bottom_value)
        
        ttk.Label(self.linear_frame, text="Surface Value:").grid(row=0, column=0, sticky=tk.W)
        ttk.Spinbox(self.linear_frame, from_=0.001, to=0.1, increment=0.001,
                   textvariable=self.surface_value_var, width=10, format="%.3f").grid(row=0, column=1, padx=(5, 0))
        ttk.Label(self.linear_frame, text="cm³/cm³").grid(row=0, column=2, padx=(5, 0))
        
        ttk.Label(self.linear_frame, text="Bottom Value:").grid(row=1, column=0, sticky=tk.W)
        ttk.Spinbox(self.linear_frame, from_=0.001, to=0.1, increment=0.001,
                   textvariable=self.bottom_value_var, width=10, format="%.3f").grid(row=1, column=1, padx=(5, 0))
        ttk.Label(self.linear_frame, text="cm³/cm³").grid(row=1, column=2, padx=(5, 0))
        
        # Exponential profile frame
        self.exponential_frame = ttk.Frame(self.profile_params_frame)
        self.surface_value_exp_var = tk.DoubleVar(value=profile_config.surface_value_exp)
        self.decay_length_var = tk.DoubleVar(value=profile_config.decay_length)
        self.background_value_var = tk.DoubleVar(value=profile_config.background_value)
        
        ttk.Label(self.exponential_frame, text="Surface Value:").grid(row=0, column=0, sticky=tk.W)
        ttk.Spinbox(self.exponential_frame, from_=0.001, to=0.1, increment=0.001,
                   textvariable=self.surface_value_exp_var, width=10, format="%.3f").grid(row=0, column=1, padx=(5, 0))
        ttk.Label(self.exponential_frame, text="cm³/cm³").grid(row=0, column=2, padx=(5, 0))
        
        ttk.Label(self.exponential_frame, text="Decay Length:").grid(row=1, column=0, sticky=tk.W)
        ttk.Spinbox(self.exponential_frame, from_=1.0, to=100.0, increment=1.0,
                   textvariable=self.decay_length_var, width=10, format="%.1f").grid(row=1, column=1, padx=(5, 0))
        ttk.Label(self.exponential_frame, text="cm").grid(row=1, column=2, padx=(5, 0))
        
        ttk.Label(self.exponential_frame, text="Background:").grid(row=2, column=0, sticky=tk.W)
        ttk.Spinbox(self.exponential_frame, from_=0.0001, to=0.01, increment=0.0001,
                   textvariable=self.background_value_var, width=10, format="%.4f").grid(row=2, column=1, padx=(5, 0))
        ttk.Label(self.exponential_frame, text="cm³/cm³").grid(row=2, column=2, padx=(5, 0))
        
        # From file frame
        self.file_frame = ttk.Frame(self.profile_params_frame)
        self.profile_file_var = tk.StringVar(value=profile_config.profile_file or "No file selected")
        
        ttk.Label(self.file_frame, text="CSV File:").grid(row=0, column=0, sticky=tk.W)
        file_display = ttk.Label(self.file_frame, textvariable=self.profile_file_var, 
                               foreground=StandardStyles.PRIMARY_COLOR, wraplength=200)
        file_display.grid(row=0, column=1, sticky=tk.W, padx=(5, 0))
        
        ttk.Button(self.file_frame, text="Browse...", 
                  command=self._browse_profile_file).grid(row=1, column=0, pady=(5, 0), sticky=tk.W)
        
        ttk.Label(self.file_frame, text="Format: depth (cm), water_content (cm³/cm³)", 
                 font=("Arial", 8), foreground="gray").grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))
    
    def _on_profile_type_changed(self, event=None):
        """Handle profile type selection change."""
        self._update_profile_visibility()
    
    def _update_generic_profile_visibility(self, type_var, frame_dict):
        """Generic function to show/hide parameter frames based on profile type."""
        profile_type = type_var.get()
        
        # Hide all frames first
        for frame in frame_dict.values():
            frame.grid_remove()
        
        # Show the selected frame
        if profile_type in frame_dict:
            frame_dict[profile_type].grid(row=0, column=0, sticky=(tk.W, tk.E))
    
    def _update_profile_visibility(self):
        """Show/hide parameter frames based on selected profile type."""
        frame_dict = {
            "constant": self.constant_frame,
            "linear": self.linear_frame, 
            "exponential": self.exponential_frame,
            "from_file": self.file_frame
        }
        self._update_generic_profile_visibility(self.profile_type_var, frame_dict)
    
    def _browse_csv_file(self, title, file_var):
        """Generic CSV file browser."""
        file_path = filedialog.askopenfilename(
            title=title,
            filetypes=[
                ("CSV files", "*.csv"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            file_var.set(file_path)
    
    def create_tooltip(self, widget, text):
        """Create a tooltip for a widget."""
        def on_enter(event):
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+10}+{event.y_root+10}")
            label = tk.Label(tooltip, text=text, background="lightyellow", font=("Arial", "9"))
            label.pack()
            widget.tooltip = tooltip
        def on_leave(event):
            if hasattr(widget, 'tooltip'):
                widget.tooltip.destroy()
                del widget.tooltip
        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)
    
    def get_cached_run_data(self, filepath):
        """Get run data from cache or load if not cached."""
        if filepath not in self._run_data_cache:
            self._run_data_cache[filepath] = self.output_data_manager.load_complete_run(filepath)
        return self._run_data_cache[filepath]
    
    def get_cached_run_metadata(self, run_info):
        """Get run metadata from cache or load if not cached."""
        filepath = run_info.get('filepath', str(run_info))
        if filepath not in self._run_metadata_cache:
            self._run_metadata_cache[filepath] = self.output_data_manager.load_run_metadata(run_info)
        return self._run_metadata_cache[filepath]
    
    def clear_run_caches(self):
        """Clear all run caches (call when runs change)."""
        self._run_data_cache.clear()
        self._run_metadata_cache.clear()
        self._formatted_run_cache.clear()
    
    def _browse_profile_file(self):
        """Open file browser for water content profile CSV."""
        self._browse_csv_file("Select Water Content Profile CSV", self.profile_file_var)
    
    def _create_temperature_profile_section(self, parent, start_row):
        """Create temperature profile initialization section."""
        # Profile type selection
        tk.Label(parent, text="Temperature Profile:", font=StandardStyles.HEADER_FONT).grid(row=start_row, column=0, columnspan=2, sticky=tk.W)
        
        profile_config = self.config.temperature.temperature_profile
        self.temp_profile_type_var = tk.StringVar(value=profile_config.profile_type)
        
        profile_frame = ttk.Frame(parent)
        profile_frame.grid(row=start_row+1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        tk.Label(profile_frame, text="Profile Type:").grid(row=0, column=0, sticky=tk.W)
        self.temp_profile_type_combo = ttk.Combobox(profile_frame, 
                                                   textvariable=self.temp_profile_type_var,
                                                   values=["constant", "linear", "exponential", "from_file"],
                                                   state="readonly", width=12)
        self.temp_profile_type_combo.grid(row=0, column=1, padx=(5, 0), sticky=tk.W)
        self.temp_profile_type_combo.bind('<<ComboboxSelected>>', self._on_temp_profile_type_changed)
        
        # Dynamic parameter frames
        self.temp_profile_params_frame = ttk.Frame(parent)
        self.temp_profile_params_frame.grid(row=start_row+2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self._create_temp_profile_parameter_frames()
        self._update_temp_profile_visibility()
    
    def _create_temp_profile_parameter_frames(self):
        """Create parameter input frames for each temperature profile type."""
        profile_config = self.config.temperature.temperature_profile
        
        # Constant profile frame
        self.temp_constant_frame = ttk.Frame(self.temp_profile_params_frame)
        self.temp_constant_value_var = tk.DoubleVar(value=profile_config.constant_value)
        tk.Label(self.temp_constant_frame, text="Temperature:").grid(row=0, column=0, sticky=tk.W)
        ttk.Spinbox(self.temp_constant_frame, from_=-20, to=50, increment=0.5, 
                   textvariable=self.temp_constant_value_var, width=10, format="%.1f").grid(row=0, column=1, padx=(5, 0))
        tk.Label(self.temp_constant_frame, text="°C").grid(row=0, column=2, padx=(5, 0))
        
        # Linear profile frame
        self.temp_linear_frame = ttk.Frame(self.temp_profile_params_frame)
        self.temp_surface_value_var = tk.DoubleVar(value=profile_config.surface_value)
        self.temp_bottom_value_var = tk.DoubleVar(value=profile_config.bottom_value)
        
        tk.Label(self.temp_linear_frame, text="Surface Temp:").grid(row=0, column=0, sticky=tk.W)
        ttk.Spinbox(self.temp_linear_frame, from_=-20, to=50, increment=0.5,
                   textvariable=self.temp_surface_value_var, width=10, format="%.1f").grid(row=0, column=1, padx=(5, 0))
        tk.Label(self.temp_linear_frame, text="°C").grid(row=0, column=2, padx=(5, 0))
        
        tk.Label(self.temp_linear_frame, text="Bottom Temp:").grid(row=1, column=0, sticky=tk.W)
        ttk.Spinbox(self.temp_linear_frame, from_=-20, to=50, increment=0.5,
                   textvariable=self.temp_bottom_value_var, width=10, format="%.1f").grid(row=1, column=1, padx=(5, 0))
        tk.Label(self.temp_linear_frame, text="°C").grid(row=1, column=2, padx=(5, 0))
        
        # Exponential profile frame
        self.temp_exponential_frame = ttk.Frame(self.temp_profile_params_frame)
        self.temp_surface_value_exp_var = tk.DoubleVar(value=profile_config.surface_value_exp)
        self.temp_decay_length_var = tk.DoubleVar(value=profile_config.decay_length)
        self.temp_background_value_var = tk.DoubleVar(value=profile_config.background_value)
        
        tk.Label(self.temp_exponential_frame, text="Surface Temp:").grid(row=0, column=0, sticky=tk.W)
        ttk.Spinbox(self.temp_exponential_frame, from_=-20, to=50, increment=0.5,
                   textvariable=self.temp_surface_value_exp_var, width=10, format="%.1f").grid(row=0, column=1, padx=(5, 0))
        tk.Label(self.temp_exponential_frame, text="°C").grid(row=0, column=2, padx=(5, 0))
        
        tk.Label(self.temp_exponential_frame, text="Decay Length:").grid(row=1, column=0, sticky=tk.W)
        ttk.Spinbox(self.temp_exponential_frame, from_=5.0, to=200.0, increment=5.0,
                   textvariable=self.temp_decay_length_var, width=10, format="%.1f").grid(row=1, column=1, padx=(5, 0))
        tk.Label(self.temp_exponential_frame, text="cm").grid(row=1, column=2, padx=(5, 0))
        
        tk.Label(self.temp_exponential_frame, text="Background:").grid(row=2, column=0, sticky=tk.W)
        ttk.Spinbox(self.temp_exponential_frame, from_=-20, to=50, increment=0.5,
                   textvariable=self.temp_background_value_var, width=10, format="%.1f").grid(row=2, column=1, padx=(5, 0))
        tk.Label(self.temp_exponential_frame, text="°C").grid(row=2, column=2, padx=(5, 0))
        
        # From file frame
        self.temp_file_frame = ttk.Frame(self.temp_profile_params_frame)
        self.temp_profile_file_var = tk.StringVar(value=profile_config.profile_file or "No file selected")
        
        tk.Label(self.temp_file_frame, text="CSV File:").grid(row=0, column=0, sticky=tk.W)
        file_display = tk.Label(self.temp_file_frame, textvariable=self.temp_profile_file_var, 
                               foreground=StandardStyles.PRIMARY_COLOR, wraplength=200)
        file_display.grid(row=0, column=1, sticky=tk.W, padx=(5, 0))
        
        ttk.Button(self.temp_file_frame, text="Browse...", 
                  command=self._browse_temp_profile_file).grid(row=1, column=0, pady=(5, 0), sticky=tk.W)
        
        tk.Label(self.temp_file_frame, text="Format: depth (cm), temperature (°C)", 
                 font=("Arial", 8), foreground="gray").grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))
    
    def _on_temp_profile_type_changed(self, event=None):
        """Handle temperature profile type selection change."""
        self._update_temp_profile_visibility()
    
    def _update_temp_profile_visibility(self):
        """Show/hide parameter frames based on selected temperature profile type."""
        frame_dict = {
            "constant": self.temp_constant_frame,
            "linear": self.temp_linear_frame,
            "exponential": self.temp_exponential_frame,
            "from_file": self.temp_file_frame
        }
        self._update_generic_profile_visibility(self.temp_profile_type_var, frame_dict)
    
    def _browse_temp_profile_file(self):
        """Open file browser for temperature profile CSV."""
        self._browse_csv_file("Select Temperature Profile CSV", self.temp_profile_file_var)
    
    def _create_numerical_section(self, parent):
        """Create run model section with numerical parameters and run button."""
        num_frame = ttk.LabelFrame(parent, text="Run Model", padding="10")
        num_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Run parameters and button
        params_frame = ttk.Frame(num_frame)
        params_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        # Run days parameter
        self.run_days_var = tk.DoubleVar(value=self.config.numerical.run_days)
        ttk.Label(params_frame, text="Run Days:").grid(row=0, column=0, sticky=tk.W)
        ttk.Spinbox(params_frame, from_=1, to=365, textvariable=self.run_days_var, width=10).grid(row=0, column=1, padx=(5, 0))
        
        # Timestep mode selection
        ttk.Label(params_frame, text="Timestep Mode:").grid(row=1, column=0, sticky=tk.W)
        timestep_mode_frame = ttk.Frame(params_frame)
        timestep_mode_frame.grid(row=1, column=1, sticky=tk.W, padx=(5, 0))
        
        self.timestep_mode_var = tk.StringVar(value=self.config.numerical.timestep_mode if hasattr(self.config.numerical, 'timestep_mode') else 'multiplier')
        ttk.Radiobutton(timestep_mode_frame, text="Multiplier", variable=self.timestep_mode_var, 
                       value="multiplier", command=self._on_timestep_mode_changed).pack(side=tk.LEFT)
        ttk.Radiobutton(timestep_mode_frame, text="Direct (s)", variable=self.timestep_mode_var, 
                       value="direct", command=self._on_timestep_mode_changed).pack(side=tk.LEFT, padx=(10, 0))
        
        # Timestep value (changes based on mode)
        ttk.Label(params_frame, text="Timestep Value:").grid(row=2, column=0, sticky=tk.W)
        self.timestep_frame = ttk.Frame(params_frame)
        self.timestep_frame.grid(row=2, column=1, sticky=tk.W, padx=(5, 0))
        
        # Create both spinboxes but only show one at a time
        timestep_mult_default = self.config.numerical.timestep_multiplier if self.config.numerical.timestep_multiplier is not None else 2.0
        self.timestep_multiplier_var = tk.DoubleVar(value=timestep_mult_default)
        self.timestep_mult_spinbox = ttk.Spinbox(self.timestep_frame, from_=0.1, to=100.0, increment=0.1,
                                                 textvariable=self.timestep_multiplier_var, width=10, format="%.1f")
        
        timestep_sec_default = self.config.numerical.timestep_seconds if hasattr(self.config.numerical, 'timestep_seconds') else 60.0
        self.timestep_seconds_var = tk.DoubleVar(value=timestep_sec_default)
        self.timestep_sec_spinbox = ttk.Spinbox(self.timestep_frame, from_=1.0, to=3600.0, increment=1.0,
                                                textvariable=self.timestep_seconds_var, width=10, format="%.1f")
        
        # Initialize visibility based on current mode
        self._on_timestep_mode_changed()
        
        # Temperature diffusion control (for both ERA5 and constant forcing)
        ttk.Separator(params_frame, orient='horizontal').grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 5))
        
        ttk.Label(params_frame, text="Temperature Model:", font=StandardStyles.HEADER_FONT).grid(row=5, column=0, sticky=tk.W)
        
        self.disable_temp_diffusion_var = tk.BooleanVar(value=False)
        temp_diffusion_check = tk.Checkbutton(params_frame, text="Disable Temperature Diffusion", 
                      variable=self.disable_temp_diffusion_var,
                      font=StandardStyles.BODY_FONT)
        temp_diffusion_check.grid(row=5, column=1, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        # Tooltip for temperature diffusion
        self.create_tooltip(temp_diffusion_check, 
                          "When checked: Soil temperature remains constant at initial profile\n"
                          "When unchecked: Temperature evolves via heat diffusion\n"
                          "Works with both ERA5 and constant atmospheric forcing")
        
        # Run model button (positioned to the right of the controls)
        self.run_model_btn = ttk.Button(params_frame, text="Run Model", 
                                       command=self.start_model_run, style="Accent.TButton")
        self.run_model_btn.grid(row=0, column=3, rowspan=6, padx=(20, 0), sticky="n")
        
        # Progress status (minimal, no progress bar)
        self.progress_var = tk.StringVar(value="Ready to run model")
        ttk.Label(num_frame, textvariable=self.progress_var, font=("Arial", 9)).grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(10, 0))
    
    
    
    def _format_run_display(self, run_info, for_plot=False):
        """Format run info for display with comprehensive metadata - now cached for performance.
        
        Args:
            run_info: Run information dictionary
            for_plot: If True, excludes water content, dz, n for cleaner plot labels
        """
        try:
            # Create cache key
            filepath = run_info.get('filepath', str(run_info))
            cache_key = f"{filepath}_{for_plot}"
            
            # Check cache first
            if cache_key in self._formatted_run_cache:
                return self._formatted_run_cache[cache_key]
            
            # Get run number (prominently displayed for legend matching)
            run_number = run_info.get('run_number', '?')
            
            # Use cached metadata loading
            loaded_run_info = self.get_cached_run_metadata(run_info)
            config = loaded_run_info.get('configuration', {})
            
            if not config:
                # Try to load complete data if configuration is missing - use cache
                try:
                    complete_data = self.get_cached_run_data(run_info['filepath'])
                    config = complete_data.get('configuration', {})
                except:
                    config = {}
            
            if config:
                # Get simulation duration - try multiple locations
                duration_days = config.get('simulation', {}).get('duration_days')
                if duration_days is None:
                    duration_days = config.get('numerical', {}).get('run_days', '?')
                
                # Get atmospheric properties
                atm_config = config.get('atmospheric', {})
                temp = atm_config.get('mean_air_temperature', '?')
                humidity = atm_config.get('relative_humidity', '?')
                
                # Get forcing type
                temp_config = config.get('temperature', {})
                forcing_type = "ERA5" if temp_config.get('use_era5_forcing', False) else "Const"
                
                # Get soil properties
                soil_config = config.get('soil', {})
                porosity = soil_config.get('total_porosity', '?')
                tortuosity = soil_config.get('tortuosity', '?')
                
                # Get isotope properties from atmospheric config
                d18O_vapor = atm_config.get('d18O_vapor', '?')
                d17O_vapor = atm_config.get('D_prime_17O_vapor', '?')
                
                # Get wind and surface properties
                wind_speed = atm_config.get('wind_speed', '?')
                surface_roughness = atm_config.get('surface_roughness', '?')
                
                # Format atmospheric conditions
                if temp != '?' and humidity != '?':
                    atm_conditions = f"{temp}°C/{humidity}%RH"
                else:
                    atm_conditions = "Custom"
                
                # Format isotope info
                if d18O_vapor != '?' and d17O_vapor != '?':
                    isotope_info = f"δ¹⁸O:{d18O_vapor}‰/Δ'¹⁷O:{d17O_vapor}‰"
                else:
                    isotope_info = "No-iso"
                
                # Format wind and surface info
                if wind_speed != '?' and surface_roughness != '?':
                    wind_info = f"W:{wind_speed}m/s/R:{surface_roughness}cm"
                else:
                    wind_info = "Custom"
                
                # Build display string
                parts = [f"Run #{run_number}", f"{duration_days}d", forcing_type, atm_conditions, 
                        isotope_info, wind_info]
                
                if for_plot:
                    # For plots: only porosity and tortuosity
                    if porosity != '?' and tortuosity != '?':
                        soil_props = f"φ={porosity}/τ={tortuosity}"
                    else:
                        soil_props = "Custom"
                    parts.append(soil_props)
                else:
                    # For dropdown: include water content and grid info
                    wc_profile = soil_config.get('water_content_profile', {})
                    if wc_profile.get('profile_type') == 'constant':
                        water_content = wc_profile.get('constant_value', '?')
                    else:
                        water_content = 'Var'
                    
                    if porosity != '?' and water_content != '?' and tortuosity != '?':
                        soil_props = f"φ={porosity}/θ={water_content}/τ={tortuosity}"
                    else:
                        soil_props = "Custom"
                    parts.append(soil_props)
                    
                    # Add grid info for dropdown display
                    num_config = config.get('numerical', {})
                    depth_step = num_config.get('depth_step', '?')
                    soil_depth = soil_config.get('depth', '?')
                    
                    if depth_step != '?' and soil_depth != '?':
                        num_nodes = int(soil_depth / depth_step) + 1
                        grid_info = f"dz={depth_step}cm/n={num_nodes}"
                    else:
                        grid_info = "Custom"
                    parts.append(grid_info)
                
                result = " | ".join(parts)
            else:
                # Fallback to original format
                timestamp = loaded_run_info.get('timestamp', 'Unknown')
                if len(timestamp) > 16:
                    timestamp = timestamp[:16]
                result = f"Run #{run_number} | {timestamp} | No config"
            
            # Cache the result
            self._formatted_run_cache[cache_key] = result
            return result
            
        except Exception as e:
            print(f"Error formatting run display: {e}")
            run_number = run_info.get('run_number', '?')
            result = f"Run #{run_number} | Error loading metadata"
            # Cache error result too to avoid repeated failures
            if 'cache_key' in locals():
                self._formatted_run_cache[cache_key] = result
            return result
    
    def _refresh_runs_dropdown(self):
        """Refresh the runs dropdown with latest data."""
        self._refresh_available_runs()
        run_displays = [self._format_run_display(run) for run in self.available_runs]
        self.runs_combo['values'] = ["Select model runs..."] + run_displays
        self.runs_combo.set("Select model runs...")
    
    def _on_run_selected(self, event=None):
        """Handle model run selection from dropdown."""
        selected_display = self.runs_combo.get()
        if selected_display == "Select model runs...":
            return
        
        # Find the corresponding run info
        for run_info in self.available_runs:
            if self._format_run_display(run_info) == selected_display:
                if run_info not in self.selected_runs_data:
                    self.selected_runs_data.append(run_info)
                    self.selected_run_names.append(selected_display)
                    self._update_selected_runs_display()
                    self._update_plot_button_state()
                break
        
        # Reset combobox to default
        self.runs_combo.set("Select model runs...")
    
    def _update_generic_selection_display(self, data_list, names_list, parent_frame, 
                                          clear_command, remove_command, color="green", 
                                          extra_buttons=None, name_transformer=None):
        """Generic function to update selection display for any list."""
        # Clear existing display
        for widget in parent_frame.winfo_children():
            widget.destroy()
        
        if not data_list:
            return
        
        # Create header with count and buttons
        header_frame = ttk.Frame(parent_frame)
        header_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 2))
        header_frame.columnconfigure(0, weight=1)
        
        ttk.Label(header_frame, text=f"Selected ({len(data_list)}):", 
                 font=('Arial', 8, 'bold')).grid(row=0, column=0, sticky=tk.W)
        
        button_frame = ttk.Frame(header_frame)
        button_frame.grid(row=0, column=1, sticky=tk.E)
        
        # Add extra buttons if provided
        col = 0
        if extra_buttons:
            for btn_text, btn_command in extra_buttons:
                ttk.Button(button_frame, text=btn_text, width=4,
                          command=btn_command).grid(row=0, column=col, sticky=tk.E, padx=(0, 2))
                col += 1
        
        ttk.Button(button_frame, text="Clear", width=5,
                  command=clear_command).grid(row=0, column=col, sticky=tk.E)
        
        # Create compact list of selected items
        for i, item in enumerate(data_list):
            if names_list and i < len(names_list):
                display_name = names_list[i]
            else:
                display_name = str(item)
            
            # Apply name transformer if provided
            if name_transformer:
                compact_name = name_transformer(display_name, i)
            else:
                compact_name = display_name[:20] + "..." if len(display_name) > 20 else display_name
            
            item_frame = ttk.Frame(parent_frame)
            item_frame.grid(row=i+1, column=0, sticky=(tk.W, tk.E), pady=1)
            item_frame.columnconfigure(0, weight=1)
            
            ttk.Label(item_frame, text=f"✓ {compact_name}",
                     foreground=color, font=('Arial', 8)).grid(row=0, column=0, sticky=tk.W)
            
            # Compact remove button
            remove_btn = ttk.Button(item_frame, text="×", width=3,
                                   command=lambda idx=i: remove_command(idx))
            remove_btn.grid(row=0, column=1, sticky=tk.E)

    def _update_selected_runs_display(self):
        """Update the display of selected model runs (compact)."""
        def runs_name_transformer(display_name, index):
            # Extract Run # and duration for compact display
            parts = display_name.split(' | ')
            if len(parts) >= 2:
                run_number = parts[0]  # "Run #X"
                duration = parts[1]    # "Xd"
                return f"{run_number} ({duration})"
            else:
                return display_name[:20] + "..." if len(display_name) > 20 else display_name
        
        self._update_generic_selection_display(
            self.selected_runs_data, self.selected_run_names, self.selected_runs_frame,
            self._clear_run_selection, self._remove_run, color="green",
            extra_buttons=[("All", self._select_all_runs)],
            name_transformer=runs_name_transformer
        )
    
    def _remove_item(self, index, data_list, names_list=None, update_display_func=None, update_button_func=None):
        """Generic remove function for lists."""
        if 0 <= index < len(data_list):
            data_list.pop(index)
            if names_list is not None:
                names_list.pop(index)
            if update_display_func:
                update_display_func()
            if update_button_func:
                update_button_func()
    
    def _clear_list(self, data_list, names_list=None, update_display_func=None, update_button_func=None):
        """Generic clear function for lists."""
        data_list.clear()
        if names_list is not None:
            names_list.clear()
        if update_display_func:
            update_display_func()
        if update_button_func:
            update_button_func()
    
    def _remove_run(self, index):
        """Remove a specific model run."""
        self._remove_item(index, self.selected_runs_data, self.selected_run_names, 
                         self._update_selected_runs_display, self._update_plot_button_state)
    
    def _select_all_runs(self):
        """Select all available model runs."""
        self.selected_runs_data = self.available_runs.copy()
        self.selected_run_names = [self._format_run_display(run) for run in self.available_runs]
        self._update_selected_runs_display()
        self._update_plot_button_state()
    
    def _clear_run_selection(self):
        """Clear all selected model runs."""
        self._clear_list(self.selected_runs_data, self.selected_run_names,
                        self._update_selected_runs_display, self._update_plot_button_state)
    
    def _update_plot_button_state(self):
        """Update the state of the create plot button."""
        if hasattr(self, 'create_plot_btn'):
            if self.selected_runs_data:
                self.create_plot_btn.config(state="normal")
            else:
                self.create_plot_btn.config(state="disabled")
    
    
    def _get_available_data_files(self):
        """Get list of available data files from PROFILE_DATA directory."""
        import os
        profile_data_dir = Path("PROFILE_DATA")
        if not profile_data_dir.exists():
            return []
        
        csv_files = []
        for file in profile_data_dir.glob("*.csv"):
            csv_files.append(file.name)
        
        return sorted(csv_files)
    
    def _on_data_file_selected(self, event=None):
        """Handle data file selection from dropdown."""
        selected_file = self.data_files_combo.get()
        if selected_file == "Select data files..." or selected_file in self.selected_data_files:
            return
        
        # Load and validate the data file
        file_path = Path("PROFILE_DATA") / selected_file
        if self._load_data_file(file_path, selected_file):
            self.selected_data_files.append(selected_file)
            self._update_selected_data_display()
            
        # Reset combobox to default
        self.data_files_combo.set("Select data files...")
    
    def _load_data_file(self, file_path, filename):
        """Load and validate a data file."""
        import pandas as pd
        try:
            data = pd.read_csv(file_path)
            required_columns = ['depth', 'water_content', 'd18O', 'D17O', 'temperature']
            
            if not all(col in data.columns for col in required_columns):
                missing = [col for col in required_columns if col not in data.columns]
                messagebox.showerror("Invalid File", 
                                   f"CSV file '{filename}' missing required columns: {missing}\n\n"
                                   f"Required: {required_columns}")
                return False
            
            # Store data with filename for identification
            data_dict = {
                'filename': filename,
                'data': data[required_columns].copy()
            }
            self.overlay_data.append(data_dict)
            return True
            
        except Exception as e:
            messagebox.showerror("File Error", f"Error loading '{filename}':\n{str(e)}")
            return False
    
    def _update_selected_data_display(self):
        """Update the display of selected data files (compact)."""
        def data_name_transformer(display_name, index):
            # Get point count for this file
            data_points = len(self.overlay_data[index]['data']) if index < len(self.overlay_data) else 0
            
            # Compact filename (remove .csv extension)
            clean_name = display_name.replace('.csv', '')
            if len(clean_name) > 15:
                clean_name = clean_name[:12] + "..."
            
            return f"{clean_name} ({data_points})"
        
        self._update_generic_selection_display(
            self.selected_data_files, None, self.selected_data_frame,
            self._clear_all_data_files, self._remove_data_file, color="blue",
            name_transformer=data_name_transformer
        )
    
    def _remove_data_file(self, index):
        """Remove a specific data file."""
        self._remove_item(index, self.selected_data_files, None, self._update_selected_data_display)
        # Also remove from overlay_data at same index
        if 0 <= index < len(self.overlay_data):
            self.overlay_data.pop(index)
    
    def _clear_all_data_files(self):
        """Clear all selected data files."""
        self._clear_list(self.selected_data_files, None, self._update_selected_data_display)
        self.overlay_data.clear()
    
    
    def _ensure_plot_canvas_created(self):
        """Create plot canvas if needed."""
        if self._plot_canvas_created and hasattr(self, 'plot_canvas'):
            return
        
        try:
            # Destroy existing plot canvas if it exists
            if hasattr(self, 'plot_canvas') and self.plot_canvas:
                self.plot_canvas.destroy()
            
            # Destroy placeholder
            if hasattr(self, 'canvas_placeholder'):
                self.canvas_placeholder.destroy()
                
            self.plot_canvas = PlotCanvas(self.plot_area_frame, self.results_figure)
            self.plot_canvas.grid(row=0, column=0)  # Remove conflicting sticky parameter
            self._plot_canvas_created = True
            
        except Exception as e:
            print(f"Error creating plot canvas: {e}")
            self._plot_canvas_created = False
    
    def _show_empty_plot(self):
        """Show empty plot with instructions."""
        if self._plot_canvas_created:
            self.results_figure.clear()
            ax = self.results_figure.add_subplot(111)
            ax.text(0.5, 0.5, 'Run a model to see results\n\nSelect visualization options above', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title("Soil Evaporation Model")
            ax.axis('off')
            if hasattr(self, 'plot_canvas') and self.plot_canvas:
                self.plot_canvas.draw()
    
    def _show_error_plot(self, message):
        """Show error message in plot area."""
        self.results_figure.clear()
        ax = self.results_figure.add_subplot(111)
        ax.text(0.5, 0.5, message, ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('Error')
        self._ensure_plot_canvas_created()
        if hasattr(self, 'plot_canvas') and self.plot_canvas:
            self.plot_canvas.draw()
    
    def browse_era5_file(self):
        """Browse for ERA5 data file."""
        file_path = self.path_manager.browse_era5_data(parent=self.root)
        if file_path:
            self.path_manager.set_selected_file('era5_file', file_path)
            self.era5_file_var.set(file_path.name)
            self.update_era5_display()
    
    def on_era5_selection_changed(self, event):
        """Handle ERA5 file selection change."""
        self.update_era5_display()
    
    def update_era5_display(self):
        """Update ERA5 data summary display."""
        try:
            
            selected_file = self.era5_file_var.get()
            if not selected_file or selected_file == "No ERA5 files found":
                self.era5_status_label.config(text="No ERA5 file selected", foreground="orange")
                return
            
            # Find file path
            era5_file_path = self.path_manager.get_selected_file('era5_file')
            if not era5_file_path:
                era5_file_path = self.path_manager.era5_data_dir / selected_file
                if not era5_file_path.exists():
                    self.era5_status_label.config(text="❌ ERA5 file not found", foreground="red")
                    return
            
            # Load and display ERA5 data
            era5_forcing = ERA5Forcing(era5_file_path)
            stats = era5_forcing.get_summary_statistics()
            time_range = era5_forcing.get_time_range_days()
            
            self.era5_status_label.config(text="✓ Loaded successfully", foreground="green")
            
            temp_min, temp_max = stats['temperature_2m']['min'], stats['temperature_2m']['max']
            self.temp_range_var.set(f"{temp_min:.1f} to {temp_max:.1f}°C")
            
            rh_min, rh_max = stats['relative_humidity']['min'], stats['relative_humidity']['max']
            self.humidity_range_var.set(f"{rh_min:.1f} to {rh_max:.1f}%")
            
            self.time_period_var.set(f"{time_range:.1f} days")
            
        except Exception as e:
            self.era5_status_label.config(text="✗ Error loading", foreground="red")
            for var in [self.temp_range_var, self.humidity_range_var, self.time_period_var]:
                var.set("--")
    
    def _register_gui_variables_for_autosync(self):
        """Register all GUI variables with GUIConfigManager for automatic synchronization."""
        # Mapping of GUI variable names to their config parameter paths
        variable_mappings = {
            # Soil parameters
            'depth_var': 'soil.depth',
            'porosity_var': 'soil.total_porosity', 
            'tortuosity_var': 'soil.tortuosity',
            'water_threshold_var': 'soil.water_content_threshold',
            
            # Temperature profile parameters
            'temp_profile_type_var': 'temperature.temperature_profile.profile_type',
            'temp_constant_value_var': 'temperature.temperature_profile.constant_value',
            'temp_surface_value_var': 'temperature.temperature_profile.surface_value',
            'temp_bottom_value_var': 'temperature.temperature_profile.bottom_value',
            'temp_surface_value_exp_var': 'temperature.temperature_profile.surface_value_exp',
            'temp_decay_length_var': 'temperature.temperature_profile.decay_length',
            'temp_background_value_var': 'temperature.temperature_profile.background_value',
            'temp_profile_file_var': 'temperature.temperature_profile.profile_file',
            
            # Water content profile parameters
            'profile_type_var': 'soil.water_content_profile.profile_type',
            'constant_value_var': 'soil.water_content_profile.constant_value',
            'surface_value_var': 'soil.water_content_profile.surface_value',
            'bottom_value_var': 'soil.water_content_profile.bottom_value',
            'surface_value_exp_var': 'soil.water_content_profile.surface_value_exp',
            'decay_length_var': 'soil.water_content_profile.decay_length',
            'background_value_var': 'soil.water_content_profile.background_value',
            'profile_file_var': 'soil.water_content_profile.profile_file',
            
            # Numerical parameters
            'run_days_var': 'numerical.run_days',
            'depth_step_var': 'numerical.depth_step',
            'timestep_mode_var': 'numerical.timestep_mode',
            'timestep_multiplier_var': 'numerical.timestep_multiplier',
            'timestep_seconds_var': 'numerical.timestep_seconds',
            
            # Physical constants
            'theta_diff_var': 'constants.theta_diff'
        }
        
        # Register each variable that exists
        for var_name, config_path in variable_mappings.items():
            if hasattr(self, var_name):
                gui_variable = getattr(self, var_name)
                self.gui_config_manager.register_gui_variable(config_path, gui_variable)
    
    def update_config_from_gui(self):
        """Update configuration from GUI values using automated sync."""
        # Use automated synchronization for all registered variables
        self.gui_config_manager.sync_config_from_gui()
        
        # Handle special cases that need manual processing
        # Temperature diffusion flag (applies to both ERA5 and constant forcing)
        self.config.temperature.disable_diffusion = self.disable_temp_diffusion_var.get()
        
        # Check if environmental forcing is disabled
        if not self.environmental_forcing_var.get():
            # Update config with constant atmospheric values
            self.config.atmospheric.mean_air_temperature = self.constant_air_temp_var.get()
            self.config.atmospheric.relative_humidity = self.constant_humidity_var.get()
            # Store pressure in config (we'll add this field to config)
            self.config.atmospheric.air_pressure = self.constant_pressure_var.get()
            # Store boundary layer parameters
            self.config.atmospheric.wind_speed = self.wind_speed_var.get()
            self.config.atmospheric.surface_roughness = self.surface_roughness_var.get()
        else:
            # ERA5 file (requires path validation)
            selected_file = self.era5_file_var.get()
            if selected_file != "No ERA5 files found":
                self.config.temperature.era5_data_file = selected_file
                self.config.temperature.era5_data_directory = "ERA5_DATA"
                # Note: Wind speed will be taken from ERA5 data when available
        
        # Store environmental forcing state
        self.config.temperature.use_era5_forcing = self.environmental_forcing_var.get()
        
        # Water content profile file validation
        if hasattr(self, 'profile_file_var'):
            profile_file = self.profile_file_var.get()
            if profile_file and profile_file != "No file selected":
                # Validate file exists
                file_path = Path(profile_file)
                if file_path.exists():
                    self.config.soil.water_content_profile.profile_file = str(file_path)
                else:
                    print(f"Warning: Water content profile file not found: {profile_file}")
                    self.config.soil.water_content_profile.profile_file = None
        
        # Temperature profile file validation
        if hasattr(self, 'temp_profile_file_var'):
            temp_profile_file = self.temp_profile_file_var.get()
            if temp_profile_file and temp_profile_file != "No file selected":
                # Validate file exists
                file_path = Path(temp_profile_file)
                if file_path.exists():
                    self.config.temperature.temperature_profile.profile_file = str(file_path)
                else:
                    print(f"Warning: Temperature profile file not found: {temp_profile_file}")
                    self.config.temperature.temperature_profile.profile_file = None
    
    def start_model_run(self):
        """Start model run."""
        self.update_config_from_gui()
        
        self.run_model_btn.config(state="disabled")
        self.progress_var.set("Running soil evaporation model...")
        self.root.update()
        
        self.run_model()
    
    def run_model(self):
        """Run the soil evaporation model."""
        try:
            print("Starting model run...")
            
            # Clear previous run data
            for attr in ['current_run_config', 'current_run_metadata']:
                if hasattr(self, attr):
                    delattr(self, attr)
            
            # Run model
            model = SoilEvaporationModel(self.config)
            results = model.run_simulation()
            
            self.model_results = model.results
            self.current_model = model
            
            # Save results
            self.output_data_manager.save_complete_run(
                config=self.config,
                model_results=self.model_results,
                run_type="single_run",
                execution_time=0.0,
                success=True
            )
            
            # Clear caches since new run was added
            self.clear_run_caches()
            
            self.progress_var.set("✓ Model run completed!")
            self.enable_visualization_controls()
            self._update_results_info()
            self._refresh_available_runs()
            messagebox.showinfo("Success", "Model run completed successfully!")
            
        except Exception as e:
            print(f"Model run failed: {e}")
            self.model_results = None
            self.current_model = None
            self.progress_var.set("❌ Model run failed")
            messagebox.showerror("Error", f"Model run failed: {str(e)}")
        
        finally:
            self.run_model_btn.config(state="normal")
    
    def enable_visualization_controls(self):
        """Enable visualization controls."""
        self.create_plot_btn.config(state="normal")
    
    def create_selected_plot(self):
        """Create the selected plot type with multiple runs and optional overlay."""
        plot_type = self.plot_type_var.get()
        
        self.results_figure.clear()
        
        try:
            # Get selected runs data
            selected_runs = getattr(self, 'selected_runs_data', [])
            if not selected_runs:
                self._show_no_data_message(plot_type)
                return
            
            # Get overlay data if any selected
            overlay_data = getattr(self, 'overlay_data', [])
            
            # Create multi-run plot with optional overlay
            self._create_multi_run_plot(plot_type, selected_runs, overlay_data)
            
            try:
                self._ensure_plot_canvas_created()
                if hasattr(self, 'plot_canvas') and self.plot_canvas:
                    self.plot_canvas.draw()
            except Exception as e:
                print(f"Error drawing plot canvas: {e}")
            
        except Exception as e:
            print(f"Error creating plot: {e}")
            messagebox.showerror("Plot Error", f"Failed to create plot: {str(e)}")
    
    def _create_multi_run_plot(self, plot_type, selected_runs, overlay_data=None):
        """Create plot with multiple runs and optional overlay data."""
        # Load complete data for all selected runs
        runs_data = []
        run_labels = []
        
        for run_info in selected_runs:
            try:
                # Use cached data loading
                complete_data = self.get_cached_run_data(run_info['filepath'])
                if complete_data['metadata']['success']:
                    runs_data.append(complete_data['results'])
                    # Create simplified label for plots (exclude water content, dz, n) - cached
                    simplified_label = self._format_run_display(run_info, for_plot=True)
                    run_labels.append(simplified_label)
            except Exception as e:
                print(f"Error loading run {run_info.get('filepath', 'unknown')}: {e}")
        
        if not runs_data:
            self._show_no_data_message(plot_type)
            return
        
        # Check if this plot type supports multi-run comparison
        multi_run_plot_types = [
            "Water Content vs Depth", "Temperature vs Depth", "δ¹⁸O vs Depth", "Δ'¹⁷O vs Depth"
        ]
        
        if plot_type in multi_run_plot_types:
            # Use new multi-run plotting function
            variable_map = {
                "Water Content vs Depth": ("water_content", "Water Content", "cm³/cm³"),
                "Temperature vs Depth": ("temperature", "Temperature", "°C"),
                "δ¹⁸O vs Depth": ("d18O", "δ¹⁸O", "‰"),
                "Δ'¹⁷O vs Depth": ("delta_prime", "Δ'¹⁷O", "per meg")
            }
            
            variable, title, units = variable_map[plot_type]
            success = self.plotter.create_multi_run_comparison_plot(
                runs_data, run_labels, variable, title, units, overlay_data, plot_type
            )
            
            if not success:
                self._show_error_plot(f"Failed to create {plot_type} comparison plot")
        else:
            # For single-run plot types, use first selected run
            if len(runs_data) > 1:
                messagebox.showwarning("Plot Type Limitation", 
                                     f"'{plot_type}' does not support multi-run comparison.\n"
                                     f"Using first selected run only.")
            
            # Use existing single-run plotting logic
            wrapped_data = {'results': runs_data[0]}
            self._create_plot(plot_type, wrapped_data)
    
    def _create_plot(self, plot_type, data):
        """Create plot based on type and data."""
        # Wrap data if needed
        wrapped_data = {'results': data} if 'results' not in data else data
        
        plot_map = {
            "Depth Profiles (All Variables)": self.plotter.create_depth_profiles_plot,
            "Water Content vs Depth": lambda d: self.plotter.create_single_variable_depth_plot(d, 'water_content', 'Water Content', 'cm³/cm³'),
            "Temperature vs Depth": lambda d: self.plotter.create_single_variable_depth_plot(d, 'temperature', 'Temperature', '°C'),
            "δ¹⁸O vs Depth": lambda d: self.plotter.create_single_variable_depth_plot(d, 'd18O', 'δ¹⁸O', '‰'),
            "Δ'¹⁷O vs Depth": lambda d: self.plotter.create_single_variable_depth_plot(d, 'delta_prime', "Δ'¹⁷O", 'per meg'),
            "Mass Balance Tracking": self.plotter.create_mass_balance_plot,
            "Mass Change Rate Heatmap": self.plotter.create_mass_change_rate_heatmap,
            "Vapor Saturation Heatmap": self.plotter.create_vapor_saturation_heatmap,
            "Water Content Evolution Heatmap": self.plotter.create_soil_drying_heatmap,
            "Temperature Evolution Heatmap": self.plotter.create_temperature_evolution_heatmap,
            "δ¹⁸O Evolution Heatmap": lambda d: self.plotter.create_isotope_evolution_heatmap(d, 'd18O'),
            "Δ'¹⁷O Evolution Heatmap": lambda d: self.plotter.create_isotope_evolution_heatmap(d, 'delta_prime')
        }
        
        plot_func = plot_map.get(plot_type)
        if plot_func:
            success = plot_func(wrapped_data)
            if not success:
                self._show_no_data_message(plot_type)
        else:
            self._show_not_implemented_message(plot_type)
    
    def _show_no_data_message(self, plot_type):
        """Show no data available message."""
        self.results_figure.clear()
        ax = self.results_figure.add_subplot(111)
        ax.text(0.5, 0.5, f"No data available for {plot_type}", 
                transform=ax.transAxes, ha='center', va='center', fontsize=14, color='gray')
        ax.axis('off')
    
    def _show_not_implemented_message(self, plot_type):
        """Show not implemented message."""
        self.results_figure.clear()
        ax = self.results_figure.add_subplot(111)
        ax.text(0.5, 0.5, f"Plot type '{plot_type}' not yet implemented", 
                transform=ax.transAxes, ha='center', va='center', fontsize=14, color='orange')
        ax.axis('off')

    def _update_results_info(self):
        """Update results information panel."""
        if not hasattr(self, 'results_info_text'):
            return
        
        self.results_info_text.config(state='normal')
        self.results_info_text.delete(1.0, tk.END)
        
        # Display run information
        if hasattr(self, 'current_run_config') and hasattr(self, 'current_run_metadata'):
            info_text = self.output_data_manager.create_detailed_config_info(
                self.current_run_config, self.current_run_metadata)
            
            if self.model_results:
                info_text += "\nRESULTS SUMMARY\n" + "="*40 + "\n"
                info_text += f"Time steps: {len(self.model_results['times_days'])}\n"
                info_text += f"Final day: {self.model_results['times_days'][-1]:.1f}\n"
                info_text += f"Depth nodes: {len(self.model_results['depth_nodes'])}\n"
                info_text += f"Max depth: {self.model_results['depth_nodes'][-1]:.1f} cm\n"
                
        elif self.model_results:
            info_text = "CURRENT MODEL RUN\n" + "="*40 + "\n"
            info_text += f"Time steps: {len(self.model_results['times_days'])}\n"
            info_text += f"Final day: {self.model_results['times_days'][-1]:.1f}\n"
            info_text += f"Depth nodes: {len(self.model_results['depth_nodes'])}\n"
            info_text += f"Max depth: {self.model_results['depth_nodes'][-1]:.1f} cm\n"
            
        else:
            info_text = "SOIL EVAPORATION MODEL\n" + "="*40 + "\n"
            info_text += "No results available. Run a model to see results.\n\n"
            info_text += "AVAILABLE VISUALIZATIONS:\n" + "="*40 + "\n"
            info_text += "• Depth profiles\n• Time series evolution\n• Isotope plots\n• Evolution heatmaps\n"
        
        self.results_info_text.insert(1.0, info_text)
        self.results_info_text.config(state='disabled')
    
    def add_parameter_fitting_tab(self):
        """Add parameter fitting tab to the notebook."""
        try:
            from parameter_fitting_gui import ParameterFittingTab
            
            # Create the parameter fitting tab
            self.parameter_fitting_tab = ParameterFittingTab(
                parent_notebook=self.notebook,
                config_manager=self.config_manager,
                gui_config_manager=self.gui_config_manager
            )
            
            print("✓ Parameter fitting tab added successfully")
            
        except ImportError as e:
            print(f"⚠️ Could not import parameter fitting GUI: {e}")
            messagebox.showwarning(
                "Feature Unavailable", 
                "Parameter fitting functionality is not available.\n\n"
                f"Error: {e}"
            )
        except Exception as e:
            print(f"❌ Error adding parameter fitting tab: {e}")
            messagebox.showerror(
                "Error", 
                f"Failed to add parameter fitting tab:\n{e}"
            )


def main():
    """Main application entry point."""
    print("Starting Soil Evaporation Model")
    print("="*50)
    
    try:
        # Test that imports are working (already imported at module level)
        SoilEvaporationModel
        print("✓ Model modules loaded")
    except NameError as e:
        print(f"❌ Failed to import modules: {e}")
        return
    
    root = tk.Tk()
    app = SoilEvaporationApp(root)
    print("✓ Application ready")
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\n✓ Application closed")
    except Exception as e:
        print(f"❌ Application error: {e}")


if __name__ == "__main__":
    main()