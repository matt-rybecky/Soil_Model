"""
Parameter Fitting GUI Integration
================================

GUI interface for parameter fitting functionality integrated with
the existing soil evaporation model interface.

Author: Parameter Fitting Implementation for Soil Evaporation Research
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import threading
from pathlib import Path
import traceback

from config_manager import ParameterFittingConfig, ModelConfiguration
from mcmc_parallel import ParallelMCMC, MCMCResults
from fitting_utils import load_target_data, format_parameter_value
from gui_utils import StandardStyles
import mcmc_visualization as mcmc_viz

class ParameterFittingTab:
    """
    GUI tab for parameter fitting functionality
    """
    
    def __init__(self, parent_notebook, config_manager, gui_config_manager):
        """
        Initialize parameter fitting tab
        
        Args:
            parent_notebook: Parent notebook widget
            config_manager: ConfigurationManager instance
            gui_config_manager: GUIConfigManager instance
        """
        self.parent_notebook = parent_notebook
        self.config_manager = config_manager
        self.gui_config_manager = gui_config_manager
        
        # Create tab
        self.tab_frame = ttk.Frame(parent_notebook)
        parent_notebook.add(self.tab_frame, text="Parameter Fitting")
        
        # State variables
        self.fitting_config = ParameterFittingConfig()
        self.target_data_file = None
        self.target_data = None
        self.fitting_results = None
        self.fitter = None
        self.fitting_thread = None
        self.stop_requested = False
        
        # GUI variables
        self.target_file_var = tk.StringVar(value="No file selected")
        self.progress_var = tk.StringVar(value="Ready to start fitting")
        self.status_var = tk.StringVar(value="Select target data file to begin")
        
        # Parameter selection variables
        self.param_vars = {}
        self.bound_vars = {}
        
        # MCMC option variables
        self.n_chains_var = tk.IntVar(value=4)
        self.n_warmup_var = tk.IntVar(value=2000)
        self.n_samples_var = tk.IntVar(value=5000)
        self.prior_type_var = tk.StringVar(value='uniform')
        self.auto_convergence_var = tk.BooleanVar(value=True)
        
        self.create_widgets()
        
    def create_widgets(self):
        """Create all GUI widgets for parameter fitting"""
        # Configure main frame
        self.tab_frame.columnconfigure(0, weight=1)
        self.tab_frame.columnconfigure(1, weight=2)
        self.tab_frame.rowconfigure(0, weight=1)
        
        # Left panel - Configuration
        left_panel = ttk.Frame(self.tab_frame, padding="5")
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        
        # Right panel - Results
        right_panel = ttk.Frame(self.tab_frame, padding="5")
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        
        self.create_configuration_panel(left_panel)
        self.create_results_panel(right_panel)
    
    def create_configuration_panel(self, parent):
        """Create configuration panel with parameter selection and options"""
        # Configure scrollable frame for left panel
        canvas = tk.Canvas(parent)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Inherited model settings display
        inherited_frame = ttk.LabelFrame(scrollable_frame, text="Inherited Model Settings", padding="5")
        inherited_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(inherited_frame, text="Configuration inherited from Model Run tab:", 
                 font=StandardStyles.BODY_FONT, foreground="blue").pack(anchor="w")
        
        # Display current settings
        self.inherited_settings_label = ttk.Label(inherited_frame, text="", 
                                                 font=("Arial", 9), foreground="gray", wraplength=350)
        self.inherited_settings_label.pack(anchor="w", pady=(5, 0))
        
        # Refresh button to update inherited settings
        ttk.Button(inherited_frame, text="Refresh from Model Tab", 
                  command=self.update_inherited_settings_display).pack(anchor="w", pady=(5, 0))
        
        # Target data selection
        data_frame = ttk.LabelFrame(scrollable_frame, text="Target Data", padding="5")
        data_frame.pack(fill="x", pady=(10, 10))
        
        ttk.Label(data_frame, text="Experimental Data File:", 
                 font=StandardStyles.HEADER_FONT).pack(anchor="w")
        file_frame = ttk.Frame(data_frame)
        file_frame.pack(fill="x", pady=5)
        
        self.target_file_label = ttk.Label(file_frame, textvariable=self.target_file_var, 
                                         relief="sunken", width=35, font=StandardStyles.BODY_FONT)
        self.target_file_label.pack(side="left", fill="x", expand=True)
        ttk.Button(file_frame, text="Browse...", 
                  command=self.browse_target_data).pack(side="right", padx=(5, 0))
        
        # Data info display
        self.data_info_label = ttk.Label(data_frame, text="", 
                                        font=("Arial", 9), foreground="gray")
        self.data_info_label.pack(anchor="w", pady=(5, 0))
        
        # Parameter selection
        param_frame = ttk.LabelFrame(scrollable_frame, text="Parameters to Fit", padding="5")
        param_frame.pack(fill="x", pady=(0, 10))
        
        self.create_parameter_selection(param_frame)
        
        # Fitting options
        options_frame = ttk.LabelFrame(scrollable_frame, text="Optimization Settings", padding="5")
        options_frame.pack(fill="x", pady=(0, 10))
        
        self.create_fitting_options(options_frame)
        
        # Control buttons
        control_frame = ttk.Frame(scrollable_frame)
        control_frame.pack(fill="x", pady=10)
        
        self.start_button = ttk.Button(control_frame, text="Start Fitting",
                                      command=self.start_fitting, style="Accent.TButton")
        self.start_button.pack(side="left", padx=(0, 5))
        
        self.stop_button = ttk.Button(control_frame, text="Stop",
                                     command=self.stop_fitting, state="disabled")
        self.stop_button.pack(side="left", padx=5)
        
        # Progress and status
        progress_frame = ttk.LabelFrame(scrollable_frame, text="Progress", padding="5")
        progress_frame.pack(fill="x", pady=(10, 0))
        
        ttk.Label(progress_frame, textvariable=self.status_var, 
                 font=StandardStyles.BODY_FONT).pack(anchor="w")
        ttk.Label(progress_frame, textvariable=self.progress_var,
                 font=("Arial", 9), foreground="blue").pack(anchor="w")
        
        self.progress_bar = ttk.Progressbar(progress_frame, mode='indeterminate')
        self.progress_bar.pack(fill="x", pady=5)
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
    
    def create_parameter_selection(self, parent):
        """Create parameter selection widgets with bounds"""
        # Parameter definitions with default bounds organized by category
        atmospheric_parameters = {
            'relative_humidity': ('Relative Humidity (%)', (10.0, 90.0)),
            'temperature': ('Air Temperature (°C)', (15.0, 35.0)),
            'wind_speed': ('Wind Speed (m/s)', (0.1, 10.0)),
            'd18O_rain': ('Rain δ¹⁸O (‰)', (-25.0, -5.0)),
            'D_prime_17O_rain': ('Rain Δ\'¹⁷O (per meg)', (0.0, 100.0)),
            'd18O_vapor': ('Vapor δ¹⁸O (‰)', (-20.0, 0.0)),
            'D_prime_17O_vapor': ('Vapor Δ\'¹⁷O (per meg)', (-10.0, 50.0)),
        }
        
        physical_parameters = {
            'porosity': ('Soil Porosity', (0.1, 0.6)),
            'tortuosity': ('Soil Tortuosity', (0.3, 0.9)),
            'theta_diff': ('Theta Diffusion', (0.500, 0.520)),
            'water_threshold': ('Water Threshold (cm³/cm³)', (1e-6, 1e-3)),
        }
        
        numerical_parameters = {
            'depth': ('Soil Depth (cm)', (20.0, 200.0)),
            'depth_step': ('Depth Step (cm)', (0.5, 5.0)),
            'timestep_seconds': ('Timestep (seconds)', (10.0, 300.0)),
            'timestep_multiplier': ('Timestep Multiplier', (0.5, 10.0)),
        }
        
        # Select all / None buttons
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill="x", pady=(0, 5))
        
        ttk.Button(button_frame, text="Select All", 
                  command=self.select_all_parameters).pack(side="left", padx=(0, 5))
        ttk.Button(button_frame, text="Select None", 
                  command=self.select_no_parameters).pack(side="left")
        
        # Create header
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill="x", pady=(5, 5))
        
        ttk.Label(header_frame, text="Parameter", width=22, 
                 font=StandardStyles.HEADER_FONT).pack(side="left")
        ttk.Label(header_frame, text="Fit", width=5, 
                 font=StandardStyles.HEADER_FONT).pack(side="left")
        ttk.Label(header_frame, text="Min", width=10, 
                 font=StandardStyles.HEADER_FONT).pack(side="left")
        ttk.Label(header_frame, text="Max", width=10, 
                 font=StandardStyles.HEADER_FONT).pack(side="left")
        
        # Create parameter sections
        parameter_sections = [
            ("Atmospheric Parameters", atmospheric_parameters),
            ("Physical Parameters", physical_parameters),  
            ("Numerical Parameters", numerical_parameters)
        ]
        
        for section_title, parameters in parameter_sections:
            # Section separator
            separator = ttk.Separator(parent, orient='horizontal')
            separator.pack(fill='x', pady=(10, 5))
            
            # Section title
            title_frame = ttk.Frame(parent)
            title_frame.pack(fill="x", pady=(0, 5))
            ttk.Label(title_frame, text=section_title, 
                     font=StandardStyles.HEADER_FONT).pack(anchor="w")
            
            # Create parameter rows for this section
            for param_key, (param_name, default_bounds) in parameters.items():
                row_frame = ttk.Frame(parent)
                row_frame.pack(fill="x", pady=2)
                
                # Parameter name
                ttk.Label(row_frame, text=param_name, width=22, 
                         font=StandardStyles.BODY_FONT).pack(side="left")
                
                # Fit checkbox - default to False for numerical parameters
                default_checked = param_key not in numerical_parameters
                fit_var = tk.BooleanVar(value=default_checked)
                self.param_vars[param_key] = fit_var
                fit_check = ttk.Checkbutton(row_frame, variable=fit_var, 
                                           command=self.update_inherited_settings_display)
                fit_check.pack(side="left", padx=(15, 0))
                
                # Bounds entries
                min_var = tk.DoubleVar(value=default_bounds[0])
                max_var = tk.DoubleVar(value=default_bounds[1])
                
                # Special formatting for very small numbers (water threshold)
                if param_key == 'water_threshold':
                    format_str = "%.2e"
                    width = 12
                else:
                    format_str = None
                    width = 10
                
                min_entry = ttk.Entry(row_frame, textvariable=min_var, width=width, 
                                     font=StandardStyles.BODY_FONT)
                min_entry.pack(side="left", padx=(10, 5))
                
                max_entry = ttk.Entry(row_frame, textvariable=max_var, width=width,
                                     font=StandardStyles.BODY_FONT)
                max_entry.pack(side="left")
                
                # Format display for scientific notation if needed
                if param_key == 'water_threshold':
                    min_var.trace('w', lambda *args, v=min_var, e=min_entry: self._format_scientific_entry(v, e))
                    max_var.trace('w', lambda *args, v=max_var, e=max_entry: self._format_scientific_entry(v, e))
                
                self.bound_vars[param_key] = (min_var, max_var)
    
    def _format_scientific_entry(self, var, entry):
        """Format entry display for scientific notation"""
        try:
            value = var.get()
            if value != 0:
                formatted = f"{value:.2e}"
                # Only update if different to avoid infinite recursion
                if entry.get() != formatted:
                    entry.delete(0, tk.END)
                    entry.insert(0, formatted)
        except:
            pass  # Ignore formatting errors during editing
    
    def create_fitting_options(self, parent):
        """Create MCMC fitting options widgets"""
        # Create two columns for options
        left_col = ttk.Frame(parent)
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        right_col = ttk.Frame(parent)
        right_col.pack(side="right", fill="both", expand=True)
        
        # Left column - MCMC Chain Settings
        # Number of chains
        chains_frame = ttk.Frame(left_col)
        chains_frame.pack(fill="x", pady=2)
        ttk.Label(chains_frame, text="Parallel Chains:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Spinbox(chains_frame, from_=2, to=8, textvariable=self.n_chains_var,
                   width=5, font=StandardStyles.BODY_FONT).pack(side="right")
        
        # Warmup samples
        warmup_frame = ttk.Frame(left_col)
        warmup_frame.pack(fill="x", pady=2)
        ttk.Label(warmup_frame, text="Warmup Samples:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Spinbox(warmup_frame, from_=500, to=10000, increment=500,
                   textvariable=self.n_warmup_var, width=8,
                   font=StandardStyles.BODY_FONT).pack(side="right")
        
        # Production samples
        samples_frame = ttk.Frame(left_col)
        samples_frame.pack(fill="x", pady=2)
        ttk.Label(samples_frame, text="MCMC Samples:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Spinbox(samples_frame, from_=1000, to=20000, increment=1000,
                   textvariable=self.n_samples_var, width=8,
                   font=StandardStyles.BODY_FONT).pack(side="right")
        
        # Right column - Prior and Convergence Settings
        # Prior distribution type
        prior_frame = ttk.Frame(right_col)
        prior_frame.pack(fill="x", pady=2)
        ttk.Label(prior_frame, text="Prior Distribution:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        
        prior_menu_frame = ttk.Frame(right_col)
        prior_menu_frame.pack(fill="x", pady=2)
        ttk.Radiobutton(prior_menu_frame, text="Uniform", 
                       variable=self.prior_type_var, value='uniform',
                       command=self.update_prior_description).pack(side="left", padx=5)
        ttk.Radiobutton(prior_menu_frame, text="Gaussian", 
                       variable=self.prior_type_var, value='gaussian',
                       command=self.update_prior_description).pack(side="left", padx=5)
        
        # Prior description
        self.prior_description = ttk.Label(right_col, 
                                          text="Uniform: Equal probability within bounds",
                                          font=("Arial", 9), foreground="gray")
        self.prior_description.pack(anchor="w", pady=(0, 5))
        
        # Auto convergence stop
        convergence_frame = ttk.Frame(right_col)
        convergence_frame.pack(fill="x", pady=2)
        ttk.Label(convergence_frame, text="Auto-stop on convergence:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Checkbutton(convergence_frame, 
                       variable=self.auto_convergence_var).pack(side="right")
        
        # Convergence note
        conv_note = ttk.Label(right_col, 
                             text="Convergence: R̂ < 1.01, ESS > 100",
                             font=("Arial", 9), foreground="gray")
        conv_note.pack(anchor="w", pady=(0, 5))
    
    def update_prior_description(self):
        """Update prior distribution description"""
        if self.prior_type_var.get() == 'uniform':
            self.prior_description.config(text="Uniform: Equal probability within bounds")
        else:
            self.prior_description.config(text="Gaussian: Centered at midpoint, σ = range/6")
    
    def create_results_panel(self, parent):
        """Create results display panel"""
        # Results notebook for different views
        self.results_notebook = ttk.Notebook(parent)
        self.results_notebook.pack(fill="both", expand=True)
        
        # Model comparison plot tab
        self.comparison_frame = ttk.Frame(self.results_notebook)
        self.results_notebook.add(self.comparison_frame, text="Model vs Target")
        
        # Parameter results tab  
        self.parameters_frame = ttk.Frame(self.results_notebook)
        self.results_notebook.add(self.parameters_frame, text="Parameter Results")
        
        # Uncertainty tab
        self.uncertainty_frame = ttk.Frame(self.results_notebook)
        self.results_notebook.add(self.uncertainty_frame, text="Uncertainty Analysis")
        
        self.create_comparison_plot()
        self.create_parameters_display()
        self.create_uncertainty_display()
        
        # Initialize inherited settings display
        self.update_inherited_settings_display()
    
    def create_comparison_plot(self):
        """Create model vs target comparison plot"""
        self.comparison_fig = Figure(figsize=(10, 6), dpi=100, tight_layout=True)
        self.comparison_canvas = FigureCanvasTkAgg(self.comparison_fig, self.comparison_frame)
        self.comparison_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        
        # Add navigation toolbar
        self.comparison_toolbar = NavigationToolbar2Tk(self.comparison_canvas, self.comparison_frame)
        self.comparison_toolbar.pack(side="bottom", fill="x")
        self.comparison_toolbar.update()
        
        # Initial empty plot
        ax = self.comparison_fig.add_subplot(111)
        ax.text(0.5, 0.5, 'Run parameter fitting to see results', 
                ha='center', va='center', transform=ax.transAxes, fontsize=14)
        ax.set_title('Model vs Target Data Comparison')
        ax.axis('off')
    
    def create_parameters_display(self):
        """Create parameter results display"""
        # Text widget for parameter results
        text_frame = ttk.Frame(self.parameters_frame)
        text_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.param_results_text = tk.Text(text_frame, wrap="word", state="disabled",
                                         font=("Courier", 10))
        param_scrollbar = ttk.Scrollbar(text_frame, orient="vertical", 
                                       command=self.param_results_text.yview)
        self.param_results_text.configure(yscrollcommand=param_scrollbar.set)
        
        self.param_results_text.pack(side="left", fill="both", expand=True)
        param_scrollbar.pack(side="right", fill="y")
    
    def create_uncertainty_display(self):
        """Create uncertainty analysis display"""
        self.uncertainty_fig = Figure(figsize=(10, 8), dpi=100, tight_layout=True)
        self.uncertainty_canvas = FigureCanvasTkAgg(self.uncertainty_fig, self.uncertainty_frame)
        self.uncertainty_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        
        # Add navigation toolbar
        self.uncertainty_toolbar = NavigationToolbar2Tk(self.uncertainty_canvas, self.uncertainty_frame)
        self.uncertainty_toolbar.pack(side="bottom", fill="x")
        self.uncertainty_toolbar.update()
        
        # Initial empty plot
        ax = self.uncertainty_fig.add_subplot(111)
        ax.text(0.5, 0.5, 'Enable uncertainty analysis to see results', 
                ha='center', va='center', transform=ax.transAxes, fontsize=14)
        ax.set_title('Parameter Uncertainty Analysis')
        ax.axis('off')
    
    def select_all_parameters(self):
        """Select all parameters for fitting"""
        for var in self.param_vars.values():
            var.set(True)
    
    def select_no_parameters(self):
        """Deselect all parameters"""
        for var in self.param_vars.values():
            var.set(False)
    
    def update_inherited_settings_display(self):
        """Update the display of inherited model settings from the Model Run tab"""
        try:
            # Sync configuration from GUI to get latest settings
            self.gui_config_manager.sync_config_from_gui()
            config = self.config_manager.current_config
            
            settings_text = []
            
            # ERA5 or constant forcing
            if hasattr(config.temperature, 'era5_data_file') and config.temperature.era5_data_file:
                settings_text.append(f"ERA5 Forcing: {Path(config.temperature.era5_data_file).name}")
            else:
                settings_text.append("Atmospheric Forcing: Constant conditions")
            
            # Key atmospheric parameters
            settings_text.append(f"Air Temperature: {config.atmospheric.mean_air_temperature}°C")
            settings_text.append(f"Relative Humidity: {config.atmospheric.relative_humidity}%")
            settings_text.append(f"Wind Speed: {config.atmospheric.wind_speed} m/s")
            settings_text.append(f"Rain δ18O: {config.atmospheric.d18O_rain}‰")
            settings_text.append(f"Rain Δ'17O: {config.atmospheric.D_prime_17O_rain} per meg")
            
            # Soil parameters
            settings_text.append(f"Soil Depth: {config.soil.depth} cm")
            settings_text.append(f"Soil Porosity: {config.soil.total_porosity}")
            settings_text.append(f"Tortuosity: {config.soil.tortuosity}")
            
            # Numerical settings
            settings_text.append(f"Run Duration: {config.numerical.run_days} days")
            settings_text.append(f"Depth Step: {config.numerical.depth_step} cm")
            
            # Check for potential conflicts with fitted parameters
            warnings = []
            if self.param_vars.get('relative_humidity', tk.BooleanVar()).get():
                warnings.append("Note: Fitting relative humidity will override inherited value")
            if self.param_vars.get('temperature', tk.BooleanVar()).get():
                warnings.append("Note: Fitting temperature will override inherited value") 
            if self.param_vars.get('porosity', tk.BooleanVar()).get():
                warnings.append("Note: Fitting porosity will override inherited value")
            if self.param_vars.get('tortuosity', tk.BooleanVar()).get():
                warnings.append("Note: Fitting tortuosity will override inherited value")
            
            if warnings:
                settings_text.extend(["", "FITTING NOTES:"] + warnings)
            
            display_text = "\n".join([f"• {setting}" if not setting.startswith("FITTING") and setting != "" 
                                     else setting for setting in settings_text])
            self.inherited_settings_label.config(text=display_text, foreground="green")
            
        except Exception as e:
            error_text = f"Error reading model settings: {str(e)}"
            self.inherited_settings_label.config(text=error_text, foreground="red")
    
    def browse_target_data(self):
        """Browse for target data file"""
        initial_dir = Path.cwd() / "PROFILE_DATA"
        if not initial_dir.exists():
            initial_dir = Path.cwd()
        
        file_path = filedialog.askopenfilename(
            title="Select Target Data File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=initial_dir
        )
        
        if file_path:
            try:
                # Validate target data
                self.target_data = load_target_data(Path(file_path))
                self.target_data_file = Path(file_path)
                self.target_file_var.set(self.target_data_file.name)
                
                # Update status and data info
                n_points = len(self.target_data)
                depth_range = f"{self.target_data['depth'].min():.1f}-{self.target_data['depth'].max():.1f}"
                d18O_range = f"{self.target_data['d18O'].min():.1f} to {self.target_data['d18O'].max():.1f}"
                D17O_range = f"{self.target_data['D17O'].min():.1f} to {self.target_data['D17O'].max():.1f}"
                
                info_text = (f"✓ {n_points} data points, depth {depth_range} cm\\n"
                           f"δ¹⁸O: {d18O_range} ‰, Δ'¹⁷O: {D17O_range} per meg")
                self.data_info_label.config(text=info_text, foreground="green")
                self.status_var.set("Target data loaded successfully")
                
            except Exception as e:
                messagebox.showerror("Data Loading Error", 
                                   f"Failed to load target data:\\n{str(e)}")
                self.target_data_file = None
                self.target_data = None
                self.target_file_var.set("No file selected")
                self.data_info_label.config(text="", foreground="gray")
                self.status_var.set("Failed to load target data")
    
    def start_fitting(self):
        """Start parameter fitting in background thread"""
        # Validate inputs
        if self.target_data_file is None:
            messagebox.showerror("Error", "Please select target data file")
            return
        
        # Check at least one parameter is selected
        if not any(var.get() for var in self.param_vars.values()):
            messagebox.showerror("Error", "Please select at least one parameter to fit")
            return
        
        # Validate parameter bounds
        try:
            self.update_fitting_config()
        except Exception as e:
            messagebox.showerror("Configuration Error", f"Invalid configuration:\\n{str(e)}")
            return
        
        # Disable start button, enable stop button
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.progress_bar.start()
        
        # Clear previous results
        self.fitting_results = None
        self.stop_requested = False
        self.clear_result_displays()
        
        # Start fitting in background thread
        self.fitting_thread = threading.Thread(target=self.run_fitting)
        self.fitting_thread.daemon = True
        self.fitting_thread.start()
    
    def update_fitting_config(self):
        """Update fitting configuration from GUI for MCMC"""
        # Parameter selection
        for param_key, var in self.param_vars.items():
            setattr(self.fitting_config, f'fit_{param_key}', var.get())
        
        # Parameter bounds - validate them
        for param_key, (min_var, max_var) in self.bound_vars.items():
            min_val = min_var.get()
            max_val = max_var.get()
            
            if min_val >= max_val:
                raise ValueError(f"Parameter {param_key}: minimum bound must be less than maximum")
            
            setattr(self.fitting_config, f'bounds_{param_key}', (min_val, max_val))
        
        # Store target data file
        self.fitting_config.target_data_file = str(self.target_data_file)
    
    def run_fitting(self):
        """Run parameter fitting (background thread)"""
        try:
            self.status_var.set("Initializing parameter fitting...")
            
            # Sync configuration from GUI first to inherit current settings
            self.gui_config_manager.sync_config_from_gui()
            
            # Get the current configuration from GUI (includes atmospheric settings, ERA5 data, etc.)
            base_config = self.config_manager.current_config
            
            print(f"Using configuration from Model Run tab:")
            print(f"=" * 50)
            
            # Atmospheric forcing mode
            if hasattr(base_config.temperature, 'use_era5_forcing') and base_config.temperature.use_era5_forcing:
                print(f"  Forcing mode: ERA5 (time-varying)")
                if hasattr(base_config.temperature, 'era5_data_file'):
                    print(f"  ERA5 file: {Path(base_config.temperature.era5_data_file).name}")
                print(f"  Note: Wind speed will be taken from ERA5 data")
            else:
                print(f"  Forcing mode: Constant atmospheric conditions")
                print(f"  Wind speed: {base_config.atmospheric.wind_speed} m/s")
            
            # Common atmospheric parameters
            print(f"  Mean air temperature: {base_config.atmospheric.mean_air_temperature}°C")
            print(f"  Relative humidity: {base_config.atmospheric.relative_humidity}%")
            
            # Temperature model
            if hasattr(base_config.temperature, 'disable_diffusion'):
                if base_config.temperature.disable_diffusion:
                    print(f"  Temperature model: DISABLED (constant profile)")
                else:
                    print(f"  Temperature model: Enabled (with diffusion)")
            
            # Isotope parameters
            print(f"  Rain δ¹⁸O: {base_config.atmospheric.d18O_rain}‰")
            print(f"  Rain Δ'¹⁷O: {base_config.atmospheric.D_prime_17O_rain} per meg")
            print(f"  Vapor δ¹⁸O: {base_config.atmospheric.d18O_vapor}‰")
            print(f"  Vapor Δ'¹⁷O: {base_config.atmospheric.D_prime_17O_vapor} per meg")
            
            # Soil parameters
            print(f"  Soil depth: {base_config.soil.depth} cm")
            print(f"  Soil porosity: {base_config.soil.total_porosity}")
            print(f"  Tortuosity: {base_config.soil.tortuosity}")
            print(f"  Theta diffusion: {base_config.constants.theta_diff}")
            
            # Numerical parameters
            print(f"  Run duration: {base_config.numerical.run_days} days")
            print(f"  Depth step: {base_config.numerical.depth_step} cm")
            if base_config.numerical.timestep_mode == 'direct':
                print(f"  Timestep: {base_config.numerical.timestep_seconds} seconds (direct)")
            else:
                print(f"  Timestep multiplier: {base_config.numerical.timestep_multiplier}")
            print(f"=" * 50)
            
            # Initialize MCMC fitter
            self.fitter = ParallelMCMC(
                base_config=base_config,
                target_data_file=self.target_data_file,
                fitting_config=self.fitting_config
            )
            
            # Configure MCMC settings
            self.fitter.n_chains = self.n_chains_var.get()
            self.fitter.n_warmup = self.n_warmup_var.get()
            self.fitter.n_samples = self.n_samples_var.get()
            self.fitter.auto_stop = self.auto_convergence_var.get()
            
            # Set prior type
            self.fitter.set_prior_type(self.prior_type_var.get())
            
            # Store reference for stop functionality
            self.current_fitter = self.fitter
            
            # Progress callback for MCMC
            def progress_callback(event_type, data):
                if event_type == 'chain_complete':
                    progress_text = f"Chain {data['chain']}/{data['total']} completed"
                    self.progress_var.set(progress_text)
                elif event_type == 'convergence_check':
                    progress_text = f"R-hat: {data['r_hat']:.3f}, ESS: {data['min_ess']:.0f}"
                    self.progress_var.set(progress_text)
            
            self.status_var.set(f"Running MCMC with {self.n_chains_var.get()} parallel chains...")
            self.progress_var.set(f"Prior: {self.prior_type_var.get()}, Warmup: {self.n_warmup_var.get()}, Samples: {self.n_samples_var.get()}")
            
            # Run MCMC
            self.fitting_results = self.fitter.run_mcmc(progress_callback)
            
            # Update GUI with results (must use main thread)
            self.tab_frame.after(0, self.fitting_completed)
            
        except Exception as e:
            error_msg = f"Fitting failed: {str(e)}"
            print(f"Fitting error: {error_msg}")
            traceback.print_exc()
            self.tab_frame.after(0, lambda: self.fitting_failed(error_msg))
    
    def fitting_completed(self):
        """Handle MCMC fitting completion (main thread)"""
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.progress_bar.stop()
        
        # Check convergence status
        converged = self.fitting_results.convergence_diagnostics['converged']
        max_rhat = self.fitting_results.convergence_diagnostics['max_r_hat']
        
        if converged:
            self.status_var.set("✓ MCMC completed and converged successfully!")
        else:
            self.status_var.set(f"⚠️ MCMC completed but not fully converged (R̂={max_rhat:.3f})")
        
        self.progress_var.set(f"Total samples: {self.fitting_results.n_chains * self.fitting_results.n_samples}")
        
        # Update result displays
        try:
            self.update_comparison_plot()
            self.update_parameter_results()
            self.update_uncertainty_analysis()
                
        except Exception as e:
            print(f"Error updating displays: {e}")
            traceback.print_exc()
        
        # Show appropriate message based on convergence
        if converged:
            messagebox.showinfo("MCMC Complete", 
                              "MCMC sampling completed successfully!\\n\\n"
                              f"Chains: {self.fitting_results.n_chains}\\n"
                              f"Total samples: {self.fitting_results.n_chains * self.fitting_results.n_samples}\\n"
                              f"Max R-hat: {max_rhat:.3f} (< 1.01 = converged)\\n"
                              f"Runtime: {self.fitting_results.runtime_seconds:.1f} seconds")
        else:
            messagebox.showwarning("MCMC Complete - Check Convergence", 
                                 "MCMC sampling completed but may not have fully converged.\\n\\n"
                                 f"Max R-hat: {max_rhat:.3f} (target < 1.01)\\n\\n"
                                 "Consider running with more warmup samples or longer chains.")
    
    def fitting_failed(self, error_msg):
        """Handle fitting failure (main thread)"""
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.progress_bar.stop()
        
        self.status_var.set("❌ Parameter fitting failed!")
        self.progress_var.set("Error occurred")
        
        messagebox.showerror("Fitting Failed", error_msg)
    
    def stop_fitting(self):
        """Stop parameter fitting"""
        self.stop_requested = True
        self.status_var.set("Stop requested - waiting for current evaluation to complete...")
        self.stop_button.config(state="disabled")
        
        # Request stop from the parameter fitter if it exists
        if hasattr(self, 'current_fitter') and self.current_fitter:
            self.current_fitter.stop_fitting()
        
        # Set a timeout mechanism
        def force_stop():
            if self.fitting_thread and self.fitting_thread.is_alive():
                self.tab_frame.after(0, self.fitting_force_stopped)
        
        # Give the optimization 30 seconds to stop gracefully
        self.tab_frame.after(30000, force_stop)
    
    def fitting_force_stopped(self):
        """Handle forced stopping of fitting"""
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.progress_bar.stop()
        
        self.status_var.set("❌ Fitting stopped by user")
        self.progress_var.set("Optimization interrupted")
        
        messagebox.showwarning("Fitting Stopped", 
                             "Parameter fitting was stopped by user request.\n\n"
                             "Partial results may not be available.")
    
    def clear_result_displays(self):
        """Clear all result displays"""
        # Clear comparison plot
        self.comparison_fig.clear()
        ax = self.comparison_fig.add_subplot(111)
        ax.text(0.5, 0.5, 'Running parameter fitting...', 
                ha='center', va='center', transform=ax.transAxes, fontsize=14)
        ax.set_title('Model vs Target Data Comparison')
        ax.axis('off')
        self.comparison_canvas.draw()
        
        # Clear parameter results
        self.param_results_text.config(state="normal")
        self.param_results_text.delete(1.0, tk.END)
        self.param_results_text.insert(1.0, "Running parameter fitting...\\n\\nResults will appear here when complete.")
        self.param_results_text.config(state="disabled")
        
        # Clear uncertainty plot
        self.uncertainty_fig.clear()
        ax = self.uncertainty_fig.add_subplot(111)
        # Show MCMC uncertainty will be calculated
        ax.text(0.5, 0.5, 'MCMC will provide parameter uncertainties...', 
                ha='center', va='center', transform=ax.transAxes, fontsize=14)
        ax.set_title('Parameter Uncertainty Analysis')
        ax.axis('off')
        self.uncertainty_canvas.draw()
    
    def update_comparison_plot(self):
        """Update model vs target comparison plot with MCMC confidence envelope"""
        if self.fitting_results is None:
            return
        
        self.comparison_fig.clear()
        
        # Get target data
        target_depths = self.target_data['depth'].values
        target_d18O = self.target_data['d18O'].values
        target_D17O = self.target_data['D17O'].values
        
        # Check for uncertainties
        has_uncertainties = all(col in self.target_data.columns 
                              for col in ['depth_uncertainty', 'd18O_uncertainty', 'D17O_uncertainty'])
        
        if has_uncertainties:
            depth_unc = self.target_data['depth_uncertainty'].values
            d18O_unc = self.target_data['d18O_uncertainty'].values
            D17O_unc = self.target_data['D17O_uncertainty'].values
        
        # Create subplots
        ax1 = self.comparison_fig.add_subplot(121)
        ax2 = self.comparison_fig.add_subplot(122)
        
        # Get best fit model results for full depth range
        try:
            model_results = self.fitting_results.get_best_fit_model_output()
            if 'full_model_results' in model_results:
                full_results = model_results['full_model_results']
                model_depths = full_results['depth_nodes']
                time_idx = model_results.get('target_time_idx', -1)
                model_d18O_full = full_results['d18O'][time_idx, :]
                model_D17O_full = full_results['delta_prime'][time_idx, :]
                
                # Plot full depth model curves in black
                ax1.plot(model_d18O_full, model_depths, 'k-', linewidth=2, label='Best fit model')
                ax2.plot(model_D17O_full, model_depths, 'k-', linewidth=2, label='Best fit model')
        except Exception as e:
            print(f"Error plotting full model curves: {e}")
            # Fallback to interpolated values
            try:
                model_results = self.fitting_results.get_best_fit_model_output()
                if 'interpolated_d18O' in model_results:
                    ax1.plot(model_results['interpolated_d18O'], target_depths,
                            'k-', linewidth=2, label='Best fit')
                    ax2.plot(model_results['interpolated_D17O'], target_depths,
                            'k-', linewidth=2, label='Best fit')
            except:
                pass
        
        # Plot prediction envelope if available - in transparent grey
        if hasattr(self.fitting_results, 'prediction_envelope') and self.fitting_results.prediction_envelope:
            envelope = self.fitting_results.prediction_envelope
            if 'd18O_median' in envelope:
                pred_depths = envelope['depths']
                
                # d18O envelope in transparent grey
                ax1.fill_betweenx(pred_depths,
                                 envelope['d18O_lower'], envelope['d18O_upper'],
                                 alpha=0.3, color='grey', label='95% Confidence envelope')
                
                # D17O envelope in transparent grey
                ax2.fill_betweenx(pred_depths,
                                 envelope['D17O_lower'], envelope['D17O_upper'],
                                 alpha=0.3, color='grey', label='95% Confidence envelope')
        else:
            # Try to create envelope from model outputs if available
            try:
                self._create_envelope_from_stored_outputs(ax1, ax2, target_depths)
            except Exception as e:
                print(f"Could not create envelope from stored outputs: {e}")
        
        # Add uncertainty error bars if available (black and white style)
        if has_uncertainties:
            # Plot error bars for both x and y uncertainties
            ax1.errorbar(target_d18O, target_depths, 
                        xerr=d18O_unc, yerr=depth_unc,
                        fmt='none', color='black', capsize=3, capthick=1, 
                        elinewidth=1, alpha=0.7, label='Measurement uncertainties')
            ax2.errorbar(target_D17O, target_depths,
                        xerr=D17O_unc, yerr=depth_unc,
                        fmt='none', color='black', capsize=3, capthick=1,
                        elinewidth=1, alpha=0.7, label='Measurement uncertainties')
        
        # Plot target data points in black and white
        ax1.plot(target_d18O, target_depths, 'o', markersize=6, 
                label='Target data', markeredgecolor='black', markerfacecolor='white', 
                markeredgewidth=2)
        ax2.plot(target_D17O, target_depths, 'o', markersize=6,
                label='Target data', markeredgecolor='black', markerfacecolor='white',
                markeredgewidth=2)
        
        # Format d18O plot
        ax1.set_xlabel('δ¹⁸O (‰)', fontsize=11)
        ax1.set_ylabel('Depth (cm)', fontsize=11)
        ax1.set_title('δ¹⁸O Profile Comparison', fontsize=12, fontweight='bold')
        ax1.invert_yaxis()
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='best', fontsize=9)
        
        # Format D17O plot
        ax2.set_xlabel("Δ'¹⁷O (per meg)", fontsize=11)
        ax2.set_ylabel('Depth (cm)', fontsize=11)
        ax2.set_title("Δ'¹⁷O Profile Comparison", fontsize=12, fontweight='bold')
        ax2.invert_yaxis()
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='best', fontsize=9)
        
        # Add convergence indicator in title
        if hasattr(self.fitting_results, 'convergence_diagnostics'):
            if self.fitting_results.convergence_diagnostics.get('converged', False):
                self.comparison_fig.suptitle('MCMC Model Fit with 95% Confidence Envelope (Converged)', 
                                           fontsize=13, fontweight='bold', color='green')
            else:
                max_rhat = self.fitting_results.convergence_diagnostics.get('max_r_hat', 0)
                self.comparison_fig.suptitle(f'MCMC Model Fit with 95% Confidence Envelope (R̂={max_rhat:.3f})', 
                                           fontsize=13, fontweight='bold', color='orange')
        
        self.comparison_fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        self.comparison_canvas.draw()
    
    def _create_envelope_from_stored_outputs(self, ax1, ax2, target_depths):
        """Create confidence envelope from stored MCMC model outputs"""
        try:
            if not hasattr(self.fitting_results, 'model_outputs') or not self.fitting_results.model_outputs:
                return
            
            # Extract model predictions from stored outputs
            d18O_predictions = []
            D17O_predictions = []
            
            for output in self.fitting_results.model_outputs:
                if 'model_results' in output:
                    results = output['model_results']
                    if 'interpolated_d18O' in results:
                        d18O_predictions.append(results['interpolated_d18O'])
                        D17O_predictions.append(results['interpolated_D17O'])
            
            if len(d18O_predictions) >= 3:  # Need at least 3 samples for meaningful envelope
                d18O_array = np.array(d18O_predictions)
                D17O_array = np.array(D17O_predictions)
                
                # Calculate percentiles
                d18O_lower = np.percentile(d18O_array, 2.5, axis=0)
                d18O_upper = np.percentile(d18O_array, 97.5, axis=0)
                D17O_lower = np.percentile(D17O_array, 2.5, axis=0)
                D17O_upper = np.percentile(D17O_array, 97.5, axis=0)
                
                # Plot envelopes in transparent grey
                ax1.fill_betweenx(target_depths, d18O_lower, d18O_upper,
                                 alpha=0.3, color='grey', label='95% Confidence envelope')
                ax2.fill_betweenx(target_depths, D17O_lower, D17O_upper,
                                 alpha=0.3, color='grey', label='95% Confidence envelope')
                
        except Exception as e:
            print(f"Error creating envelope from stored outputs: {e}")
    
    def _create_simple_comparison_plot(self):
        """Create simple comparison plot as fallback"""
        ax1 = self.comparison_fig.add_subplot(121)
        ax2 = self.comparison_fig.add_subplot(122)
        
        # Get data
        target_depths = self.target_data['depth'].values
        target_d18O = self.target_data['d18O'].values
        target_D17O = self.target_data['D17O'].values
        
        # Get best-fit model results
        model_results = self.fitting_results.get_best_fit_model_output()
        model_depths = model_results['depth_nodes']
        model_d18O = model_results['d18O'][-1, :]  # Final day
        model_D17O = model_results['delta_prime'][-1, :]
        
        # Plot d18O comparison
        ax1.plot(target_d18O, target_depths, 'ro-', label='Target Data', markersize=6)
        ax1.plot(model_d18O, model_depths, 'b-', label='Best Fit Model', linewidth=2)
        ax1.set_xlabel('δ¹⁸O (‰)')
        ax1.set_ylabel('Depth (cm)')
        ax1.invert_yaxis()
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_title('δ¹⁸O Profile')
        
        # Plot D17O comparison
        ax2.plot(target_D17O, target_depths, 'ro-', label='Target Data', markersize=6)
        ax2.plot(model_D17O, model_depths, 'b-', label='Best Fit Model', linewidth=2)
        ax2.set_xlabel('Δ\'¹⁷O (per meg)')
        ax2.set_ylabel('Depth (cm)')
        ax2.invert_yaxis()
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_title('Δ\'¹⁷O Profile')
    
    def update_parameter_results(self):
        """Update parameter results text display with comprehensive MCMC analysis"""
        if self.fitting_results is None:
            return
        
        # Clear existing text
        self.param_results_text.config(state="normal")
        self.param_results_text.delete(1.0, tk.END)
        
        # Format comprehensive MCMC results
        results_text = "COMPREHENSIVE MCMC ANALYSIS RESULTS\\n"
        results_text += "=" * 70 + "\\n\\n"
        
        # Run summary
        results_text += "RUN SUMMARY\\n"
        results_text += "-" * 20 + "\\n"
        results_text += f"Chains:                {self.fitting_results.n_chains} parallel chains\\n"
        results_text += f"Samples per chain:     {self.fitting_results.n_warmup} warmup + {self.fitting_results.n_samples} production\\n"
        results_text += f"Parameters fitted:     {len(self.fitting_results.best_params)} ({', '.join(self.fitting_results.best_params.keys())})\\n"
        results_text += f"Model evaluations:     {len(self.fitting_results.model_outputs)}\\n"
        results_text += f"Runtime:               {self.fitting_results.runtime_seconds:.1f} seconds\\n"
        results_text += f"Efficiency:            {len(self.fitting_results.model_outputs)/self.fitting_results.runtime_seconds:.2f} models/sec\\n\\n"
        
        # Convergence analysis
        results_text += "CONVERGENCE DIAGNOSTICS\\n"
        results_text += "-" * 30 + "\\n"
        converged = self.fitting_results.convergence_diagnostics['converged']
        max_rhat = self.fitting_results.convergence_diagnostics['max_r_hat']
        results_text += f"Status:                {'✓ CONVERGED' if converged else '✗ NOT CONVERGED'}\\n"
        results_text += f"Max R-hat:             {max_rhat:.4f} (target < 1.02)\\n\\n"
        
        results_text += f"{'Parameter':<20} {'R-hat':<8} {'ESS':<6} {'Status'}\\n"
        results_text += "-" * 45 + "\\n"
        for param in self.fitting_results.best_params.keys():
            rhat = self.fitting_results.convergence_diagnostics['r_hat'].get(param, np.inf)
            ess = self.fitting_results.effective_sample_sizes.get(param, 0)
            status = "✓" if rhat < 1.02 and ess >= 100 else "⚠"
            results_text += f"{param:<20} {rhat:<8.4f} {ess:<6.0f} {status}\\n"
        results_text += "\\n"
        
        # Acceptance rate analysis
        results_text += "ACCEPTANCE RATE ANALYSIS\\n"
        results_text += "-" * 30 + "\\n"
        rates = list(self.fitting_results.acceptance_rates.values())
        mean_rate = np.mean(rates)
        results_text += f"Mean acceptance:       {mean_rate:.2%} (target: 20-60%)\\n"
        for chain_id, rate in self.fitting_results.acceptance_rates.items():
            status = "✓" if 0.15 <= rate <= 0.7 else "⚠"
            results_text += f"  Chain {chain_id}:            {rate:6.2%} {status}\\n"
        results_text += "\\n"
        
        # Parameter estimates with uncertainties
        results_text += "PARAMETER ESTIMATES (MAP ± 95% CI)\\n"
        results_text += "-" * 50 + "\\n"
        results_text += f"{'Parameter':<20} {'MAP':<10} {'95% CI':<20} {'Width':<8}\\n"
        results_text += "-" * 60 + "\\n"
        
        for param in self.fitting_results.best_params.keys():
            map_val = self.fitting_results.best_params[param]
            low, high = self.fitting_results.param_intervals[param]
            width = high - low
            results_text += f"{param:<20} {map_val:<10.4f} [{low:8.4f}, {high:8.4f}] {width:<8.4f}\\n"
        results_text += "\\n"
        
        # Chi-squared and fit quality analysis
        if self.fitting_results.chi_squared_components:
            results_text += "FIT QUALITY ANALYSIS\\n"
            results_text += "-" * 25 + "\\n"
            
            chi2_total = self.fitting_results.chi_squared_components['total']
            dof = self.fitting_results.residual_statistics['overall']['effective_degrees_freedom']
            reduced_chi2 = chi2_total['mean'] / dof
            
            results_text += f"Total χ²:              {chi2_total['mean']:.2f} ± {chi2_total['std']:.2f}\\n"
            results_text += f"Degrees of freedom:    {dof}\\n"
            results_text += f"Reduced χ² (χ²/dof):   {reduced_chi2:.3f}\\n"
            
            if reduced_chi2 < 0.5:
                results_text += "  → Model may be overfitting\\n"
            elif reduced_chi2 > 3.0:
                results_text += "  → Poor fit or underestimated uncertainties\\n"
            else:
                results_text += "  → Reasonable model fit quality\\n"
            
            results_text += "\\nComponent breakdown:\\n"
            for comp in ['d18O', 'D17O']:
                if comp in self.fitting_results.chi_squared_components:
                    stats = self.fitting_results.chi_squared_components[comp]
                    contrib = stats['mean'] / chi2_total['mean'] * 100
                    results_text += f"  {comp:5s}: {stats['mean']:8.2f} ± {stats['std']:6.2f} ({contrib:4.1f}%)\\n"
            results_text += "\\n"
        
        # Residual analysis by depth
        if self.fitting_results.residual_statistics and len(self.fitting_results.target_depths) > 0:
            results_text += "RESIDUAL ANALYSIS BY DEPTH\\n"
            results_text += "-" * 35 + "\\n"
            results_text += f"{'Depth':<6} {'d18O RMSE':<10} {'D17O RMSE':<11}\\n"
            results_text += "-" * 30 + "\\n"
            
            for depth_idx in range(len(self.fitting_results.target_depths)):
                depth = self.fitting_results.target_depths[depth_idx]
                d18O_stats = self.fitting_results.residual_statistics['d18O_by_depth'].get(depth_idx, {})
                D17O_stats = self.fitting_results.residual_statistics['D17O_by_depth'].get(depth_idx, {})
                
                d18O_rmse = d18O_stats.get('rmse', np.nan)
                D17O_rmse = D17O_stats.get('rmse', np.nan)
                
                results_text += f"{depth:<6.1f} {d18O_rmse:<10.3f} {D17O_rmse:<11.2f}\\n"
            results_text += "\\n"
        
        # Overall quality assessment
        results_text += "OVERALL ASSESSMENT\\n"
        results_text += "-" * 25 + "\\n"
        quality_issues = []
        if not converged:
            quality_issues.append("Not converged")
        min_ess = min(self.fitting_results.effective_sample_sizes.values()) if self.fitting_results.effective_sample_sizes else 0
        if min_ess < 100:
            quality_issues.append(f"Low ESS ({min_ess:.0f})")
        if not (0.15 <= mean_rate <= 0.7):
            quality_issues.append(f"Suboptimal acceptance ({mean_rate:.2%})")
        if len(self.fitting_results.model_outputs) < 10:
            quality_issues.append("Few stored models")
        
        if not quality_issues:
            results_text += "✓ High-quality results suitable for publication\\n"
        else:
            results_text += f"⚠ Issues to consider: {', '.join(quality_issues)}\\n"
        
        results_text += "\\nAll model outputs have been stored for comprehensive\\n"
        results_text += "uncertainty analysis and further investigation.\\n"
        
        # Insert text and disable editing
        self.param_results_text.insert(1.0, results_text)
        self.param_results_text.config(state="disabled")
    
    def update_uncertainty_analysis(self):
        """Update comprehensive MCMC diagnostic plots with trace plots, posteriors, and fit quality"""
        if self.fitting_results is None:
            return
        
        self.uncertainty_fig.clear()
        
        # Create comprehensive diagnostic plots
        try:
            active_params = self.fitter.active_params
            n_params = len(active_params)
            
            # Create layout: top row for trace plots, bottom row for posteriors/diagnostics
            if n_params <= 3:
                # Layout: 2 rows, up to 3 columns
                n_cols = min(3, max(2, n_params))
                
                # Top row: Trace plots
                for i, param in enumerate(active_params):
                    ax = self.uncertainty_fig.add_subplot(2, n_cols, i+1)
                    
                    # Plot traces for each chain
                    for chain_id in range(self.fitting_results.n_chains):
                        ax.plot(self.fitting_results.chains[chain_id, :, i], 
                               alpha=0.7, linewidth=1, label=f'Chain {chain_id}')
                    
                    ax.set_title(f'{param} Trace', fontsize=10)
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel(param)
                    ax.grid(True, alpha=0.3)
                    if i == 0:
                        ax.legend(fontsize=8)
                
                # Bottom row: Posterior distributions
                posterior = self.fitting_results.get_posterior_samples()
                for i, param in enumerate(active_params):
                    ax = self.uncertainty_fig.add_subplot(2, n_cols, n_cols + i + 1)
                    
                    # Histogram of posterior samples
                    samples = posterior[:, i]
                    ax.hist(samples, bins=30, density=True, alpha=0.7, color='skyblue', edgecolor='black')
                    
                    # Mark MAP estimate and credible interval
                    map_val = self.fitting_results.best_params[param]
                    low, high = self.fitting_results.param_intervals[param]
                    
                    ax.axvline(map_val, color='red', linestyle='--', linewidth=2, label='MAP')
                    ax.axvline(low, color='orange', linestyle=':', alpha=0.8, label='95% CI')
                    ax.axvline(high, color='orange', linestyle=':', alpha=0.8)
                    
                    ax.set_title(f'{param} Posterior', fontsize=10)
                    ax.set_xlabel(param)
                    ax.set_ylabel('Density')
                    ax.grid(True, alpha=0.3)
                    if i == 0:
                        ax.legend(fontsize=8)
                
                # Add chi-squared evolution in remaining space if available
                if n_params < 3 and self.fitting_results.chi_squared_components:
                    ax = self.uncertainty_fig.add_subplot(2, n_cols, 2*n_cols)
                    
                    chi2_values = self.fitting_results.chi_squared_components['total']['values']
                    ax.plot(chi2_values, 'b-', alpha=0.8, linewidth=1)
                    ax.axhline(np.mean(chi2_values), color='red', linestyle='--', 
                              label=f'Mean = {np.mean(chi2_values):.1f}')
                    
                    ax.set_title('χ² Evolution', fontsize=10)
                    ax.set_xlabel('Sample')
                    ax.set_ylabel('Total χ²')
                    ax.grid(True, alpha=0.3)
                    ax.legend(fontsize=8)
            
            else:
                # Too many parameters - show summary plots
                # Plot 1: All trace plots overlaid
                ax1 = self.uncertainty_fig.add_subplot(2, 2, 1)
                for i, param in enumerate(active_params):
                    for chain_id in range(self.fitting_results.n_chains):
                        alpha = 0.5 if i > 0 else 0.8
                        ax1.plot(self.fitting_results.chains[chain_id, :, i], 
                                alpha=alpha, linewidth=1, label=f'{param}' if chain_id == 0 else "")
                ax1.set_title('Parameter Traces', fontsize=10)
                ax1.set_xlabel('Iteration')
                ax1.set_ylabel('Normalized Value')
                ax1.legend(fontsize=8)
                ax1.grid(True, alpha=0.3)
                
                # Plot 2: R-hat convergence
                ax2 = self.uncertainty_fig.add_subplot(2, 2, 2)
                r_hat_values = [self.fitting_results.convergence_diagnostics['r_hat'][param] for param in active_params]
                ax2.bar(range(len(active_params)), r_hat_values, alpha=0.7)
                ax2.axhline(1.01, color='red', linestyle='--', label='Convergence threshold')
                ax2.set_title('R-hat Values', fontsize=10)
                ax2.set_xlabel('Parameter')
                ax2.set_ylabel('R-hat')
                ax2.set_xticks(range(len(active_params)))
                ax2.set_xticklabels([p[:8] + '...' if len(p) > 8 else p for p in active_params], rotation=45)
                ax2.legend(fontsize=8)
                ax2.grid(True, alpha=0.3)
                
                # Plot 3: Effective Sample Sizes
                ax3 = self.uncertainty_fig.add_subplot(2, 2, 3)
                ess_values = [self.fitting_results.effective_sample_sizes[param] for param in active_params]
                ax3.bar(range(len(active_params)), ess_values, alpha=0.7, color='green')
                ax3.axhline(100, color='red', linestyle='--', label='Minimum ESS')
                ax3.set_title('Effective Sample Sizes', fontsize=10)
                ax3.set_xlabel('Parameter')
                ax3.set_ylabel('ESS')
                ax3.set_xticks(range(len(active_params)))
                ax3.set_xticklabels([p[:8] + '...' if len(p) > 8 else p for p in active_params], rotation=45)
                ax3.legend(fontsize=8)
                ax3.grid(True, alpha=0.3)
                
                # Plot 4: Chi-squared evolution
                if self.fitting_results.chi_squared_components:
                    ax4 = self.uncertainty_fig.add_subplot(2, 2, 4)
                    chi2_values = self.fitting_results.chi_squared_components['total']['values']
                    ax4.plot(chi2_values, 'b-', alpha=0.8, linewidth=1)
                    ax4.axhline(np.mean(chi2_values), color='red', linestyle='--', 
                               label=f'Mean = {np.mean(chi2_values):.1f}')
                    ax4.set_title('χ² Evolution', fontsize=10)
                    ax4.set_xlabel('Sample')
                    ax4.set_ylabel('Total χ²')
                    ax4.grid(True, alpha=0.3)
                    ax4.legend(fontsize=8)
                else:
                    # Summary statistics
                    ax4 = self.uncertainty_fig.add_subplot(2, 2, 4)
                    converged = self.fitting_results.convergence_diagnostics['converged']
                    total_samples = self.fitting_results.n_chains * self.fitting_results.n_samples
                    runtime = self.fitting_results.runtime_seconds
                    
                    summary_text = f"MCMC Summary\\n\\n"
                    summary_text += f"Status: {'✓ Converged' if converged else '✗ Not converged'}\\n"
                    summary_text += f"Parameters: {len(active_params)}\\n"
                    summary_text += f"Total samples: {total_samples}\\n"
                    summary_text += f"Runtime: {runtime:.1f}s\\n"
                    summary_text += f"Efficiency: {len(self.fitting_results.model_outputs)/runtime:.1f} models/s"
                    
                    ax4.text(0.5, 0.5, summary_text, ha='center', va='center', 
                            transform=ax4.transAxes, fontsize=10)
                    ax4.set_title('Run Summary', fontsize=10)
                    ax4.axis('off')
            
        except Exception as e:
            print(f"Error creating comprehensive uncertainty plots: {e}")
            import traceback
            traceback.print_exc()
            
            # Fallback to simple display
            ax = self.uncertainty_fig.add_subplot(111)
            
            # Show basic summary
            converged = self.fitting_results.convergence_diagnostics['converged']
            max_rhat = self.fitting_results.convergence_diagnostics['max_r_hat']
            n_stored = len(self.fitting_results.model_outputs)
            
            summary_text = f"COMPREHENSIVE MCMC ANALYSIS COMPLETE\\n\\n"
            summary_text += f"Status: {'✓ CONVERGED' if converged else '✗ NOT CONVERGED'}\\n"
            summary_text += f"Max R-hat: {max_rhat:.4f}\\n"
            summary_text += f"Parameters: {len(active_params)}\\n"
            summary_text += f"Model evaluations stored: {n_stored}\\n\\n"
            summary_text += f"All results available in the Parameter Results tab\\n"
            summary_text += f"including comprehensive uncertainty analysis\\n"
            summary_text += f"and fit quality diagnostics."
            
            ax.text(0.5, 0.5, summary_text, ha='center', va='center', 
                   transform=ax.transAxes, fontsize=12, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
            ax.set_title('MCMC Analysis Complete', fontsize=14, fontweight='bold')
            ax.axis('off')
        
        # Set overall title
        converged = self.fitting_results.convergence_diagnostics.get('converged', False)
        title_color = 'green' if converged else 'orange'
        self.uncertainty_fig.suptitle(
            f'MCMC Diagnostic Analysis - {"CONVERGED" if converged else "CHECK CONVERGENCE"}',
            fontsize=12, fontweight='bold', color=title_color
        )
        self.uncertainty_fig.tight_layout()
        self.uncertainty_canvas.draw()
        
        return
        
        n_params = len(self.fitting_results.best_params)
        
        if n_params > 1:
            # Parameter correlation matrix
            ax1 = self.uncertainty_fig.add_subplot(221)
            
            if self.fitting_results.correlation_matrix is not None:
                corr_matrix = self.fitting_results.correlation_matrix
                param_names = list(self.fitting_results.best_fit_params.keys())
                
                # Abbreviate parameter names for display
                abbrev_names = [name.replace('_', ' ').replace('relative', 'rel').replace('temperature', 'temp')
                               [:8] for name in param_names]
                
                im = ax1.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
                ax1.set_xticks(range(len(param_names)))
                ax1.set_yticks(range(len(param_names)))
                ax1.set_xticklabels(abbrev_names, rotation=45, ha='right', fontsize=8)
                ax1.set_yticklabels(abbrev_names, fontsize=8)
                ax1.set_title('Parameter Correlation')
                
                # Add correlation values as text
                for i in range(len(param_names)):
                    for j in range(len(param_names)):
                        text_color = "black" if abs(corr_matrix[i, j]) < 0.5 else "white"
                        ax1.text(j, i, f'{corr_matrix[i, j]:.2f}',
                               ha="center", va="center", color=text_color, fontsize=6)
        
        # Sensitivity indices bar plot
        ax2 = self.uncertainty_fig.add_subplot(222)
        
        if self.fitting_results.sensitivity_indices:
            params = list(self.fitting_results.sensitivity_indices.keys())
            sensitivities = list(self.fitting_results.sensitivity_indices.values())
            
            # Abbreviate parameter names
            abbrev_params = [p.replace('_', ' ')[:10] for p in params]
            
            bars = ax2.barh(abbrev_params, sensitivities)
            ax2.set_xlabel('Sensitivity Index')
            ax2.set_title('Parameter Sensitivity')
            ax2.grid(True, alpha=0.3)
            
            # Color bars by sensitivity level
            max_sens = max(sensitivities) if sensitivities else 1.0
            for bar, sens in zip(bars, sensitivities):
                normalized_sens = sens / max_sens if max_sens > 0 else 0
                bar.set_color(plt.cm.viridis(normalized_sens))
        
        # Parameter uncertainty ranges
        if len(self.fitting_results.best_fit_params) <= 6:
            ax3 = self.uncertainty_fig.add_subplot(223)
            
            param_names = list(self.fitting_results.best_fit_params.keys())
            best_values = list(self.fitting_results.best_fit_params.values())
            
            if self.fitting_results.parameter_uncertainties:
                uncertainties = [self.fitting_results.parameter_uncertainties[p] for p in param_names]
                lower_bounds = [u[0] for u in uncertainties]
                upper_bounds = [u[1] for u in uncertainties]
                
                # Create error bars (ensure non-negative)
                errors_lower = [max(0, best - lower) for best, lower in zip(best_values, lower_bounds)]
                errors_upper = [max(0, upper - best) for best, upper in zip(best_values, upper_bounds)]
                
                abbrev_names = [name.replace('_', ' ')[:10] for name in param_names]
                
                ax3.errorbar(range(len(param_names)), best_values, 
                           yerr=[errors_lower, errors_upper], 
                           fmt='o', capsize=5, capthick=2, markersize=6)
                ax3.set_xticks(range(len(param_names)))
                ax3.set_xticklabels(abbrev_names, rotation=45, ha='right')
                ax3.set_ylabel('Parameter Value')
                ax3.set_title('Parameter Uncertainties')
                ax3.grid(True, alpha=0.3)
        
        self.uncertainty_fig.tight_layout()
        self.uncertainty_canvas.draw()


# Integration function for main GUI
def add_parameter_fitting_tab(main_app):
    """
    Add parameter fitting tab to main GUI application
    
    Args:
        main_app: Main GUI application instance with notebook widget
        
    Returns:
        ParameterFittingTab instance
    """
    # Assume main_app has these attributes from existing GUI
    # main_app.notebook (ttk.Notebook)
    # main_app.config_manager (ConfigurationManager) 
    # main_app.gui_config_manager (GUIConfigManager)
    
    fitting_tab = ParameterFittingTab(
        parent_notebook=main_app.notebook if hasattr(main_app, 'notebook') else main_app.parent_notebook,
        config_manager=main_app.config_manager,
        gui_config_manager=main_app.gui_config_manager
    )
    
    return fitting_tab