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
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading
from pathlib import Path
import traceback

from config_manager import ParameterFittingConfig, ModelConfiguration
from parameter_fitting import SoilParameterFitter
from fitting_utils import load_target_data, format_parameter_value
from gui_utils import StandardStyles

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
        
        # Fitting option variables
        self.n_workers_var = tk.IntVar(value=4)
        self.max_iterations_var = tk.IntVar(value=1000)
        self.population_size_var = tk.IntVar(value=15)
        self.uncertainty_analysis_var = tk.BooleanVar(value=True)
        self.uncertainty_samples_var = tk.IntVar(value=500)
        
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
        # Parameter definitions with default bounds
        parameters = {
            'relative_humidity': ('Relative Humidity (%)', (10.0, 90.0)),
            'temperature': ('Air Temperature (°C)', (15.0, 35.0)),
            'wind_speed': ('Wind Speed (m/s)', (0.1, 10.0)),
            'd18O_rain': ('Rain δ¹⁸O (‰)', (-25.0, -5.0)),
            'D_prime_17O_rain': ('Rain Δ\'¹⁷O (per meg)', (0.0, 100.0)),
            'd18O_vapor': ('Vapor δ¹⁸O (‰)', (-20.0, 0.0)),
            'D_prime_17O_vapor': ('Vapor Δ\'¹⁷O (per meg)', (-10.0, 50.0)),
            'porosity': ('Soil Porosity', (0.1, 0.6)),
            'tortuosity': ('Soil Tortuosity', (0.3, 0.9))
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
        
        # Create parameter rows
        for param_key, (param_name, default_bounds) in parameters.items():
            row_frame = ttk.Frame(parent)
            row_frame.pack(fill="x", pady=2)
            
            # Parameter name
            ttk.Label(row_frame, text=param_name, width=22, 
                     font=StandardStyles.BODY_FONT).pack(side="left")
            
            # Fit checkbox
            fit_var = tk.BooleanVar(value=True)
            self.param_vars[param_key] = fit_var
            fit_check = ttk.Checkbutton(row_frame, variable=fit_var, 
                                       command=self.update_inherited_settings_display)
            fit_check.pack(side="left", padx=(15, 0))
            
            # Bounds entries
            min_var = tk.DoubleVar(value=default_bounds[0])
            max_var = tk.DoubleVar(value=default_bounds[1])
            
            min_entry = ttk.Entry(row_frame, textvariable=min_var, width=10, 
                                 font=StandardStyles.BODY_FONT)
            min_entry.pack(side="left", padx=(10, 5))
            
            max_entry = ttk.Entry(row_frame, textvariable=max_var, width=10,
                                 font=StandardStyles.BODY_FONT)
            max_entry.pack(side="left")
            
            self.bound_vars[param_key] = (min_var, max_var)
    
    def create_fitting_options(self, parent):
        """Create fitting options widgets"""
        # Create two columns for options
        left_col = ttk.Frame(parent)
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        right_col = ttk.Frame(parent)
        right_col.pack(side="right", fill="both", expand=True)
        
        # Left column options
        # Number of workers
        workers_frame = ttk.Frame(left_col)
        workers_frame.pack(fill="x", pady=2)
        ttk.Label(workers_frame, text="Parallel Workers:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Spinbox(workers_frame, from_=1, to=16, textvariable=self.n_workers_var,
                   width=5, font=StandardStyles.BODY_FONT).pack(side="right")
        
        # Note about progress tracking
        note_label = ttk.Label(left_col, 
                              text="Note: Detailed progress only available with 1 worker", 
                              font=("Arial", 8), foreground="gray")
        note_label.pack(anchor="w", pady=(0, 5))
        
        # Max iterations
        iterations_frame = ttk.Frame(left_col)
        iterations_frame.pack(fill="x", pady=2)
        ttk.Label(iterations_frame, text="Max Iterations:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Spinbox(iterations_frame, from_=100, to=5000, increment=100,
                   textvariable=self.max_iterations_var, width=8,
                   font=StandardStyles.BODY_FONT).pack(side="right")
        
        # Population size
        pop_frame = ttk.Frame(left_col)
        pop_frame.pack(fill="x", pady=2)
        ttk.Label(pop_frame, text="Population Size:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Spinbox(pop_frame, from_=5, to=50, increment=5,
                   textvariable=self.population_size_var, width=5,
                   font=StandardStyles.BODY_FONT).pack(side="right")
        
        # Right column options
        # Uncertainty analysis
        uncertainty_frame = ttk.Frame(right_col)
        uncertainty_frame.pack(fill="x", pady=2)
        ttk.Label(uncertainty_frame, text="Uncertainty Analysis:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Checkbutton(uncertainty_frame, 
                       variable=self.uncertainty_analysis_var).pack(side="right")
        
        # Uncertainty samples
        samples_frame = ttk.Frame(right_col)
        samples_frame.pack(fill="x", pady=2)
        ttk.Label(samples_frame, text="Uncertainty Samples:", 
                 font=StandardStyles.BODY_FONT).pack(side="left")
        ttk.Spinbox(samples_frame, from_=100, to=2000, increment=100,
                   textvariable=self.uncertainty_samples_var, width=8,
                   font=StandardStyles.BODY_FONT).pack(side="right")
    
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
        self.comparison_fig = Figure(figsize=(10, 6), dpi=100)
        self.comparison_canvas = FigureCanvasTkAgg(self.comparison_fig, self.comparison_frame)
        self.comparison_canvas.get_tk_widget().pack(fill="both", expand=True)
        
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
        self.uncertainty_fig = Figure(figsize=(10, 8), dpi=100)
        self.uncertainty_canvas = FigureCanvasTkAgg(self.uncertainty_fig, self.uncertainty_frame)
        self.uncertainty_canvas.get_tk_widget().pack(fill="both", expand=True)
        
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
        """Update fitting configuration from GUI"""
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
        
        # Fitting options
        self.fitting_config.n_workers = self.n_workers_var.get()
        self.fitting_config.max_iterations = self.max_iterations_var.get()
        self.fitting_config.population_size = self.population_size_var.get()
        self.fitting_config.enable_uncertainty_analysis = self.uncertainty_analysis_var.get()
        self.fitting_config.uncertainty_samples = self.uncertainty_samples_var.get()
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
            if hasattr(base_config.temperature, 'era5_data_file') and base_config.temperature.era5_data_file:
                print(f"  ERA5 forcing: {Path(base_config.temperature.era5_data_file).name}")
            else:
                print(f"  Atmospheric forcing: Constant conditions")
            print(f"  Mean air temperature: {base_config.atmospheric.mean_air_temperature}°C")
            print(f"  Relative humidity: {base_config.atmospheric.relative_humidity}%")
            print(f"  Wind speed: {base_config.atmospheric.wind_speed} m/s")
            print(f"  Soil depth: {base_config.soil.depth} cm")
            print(f"  Soil porosity: {base_config.soil.total_porosity}")
            
            self.fitter = SoilParameterFitter(
                base_config=base_config,
                target_data_file=self.target_data_file,
                fitting_config=self.fitting_config
            )
            # Store reference for stop functionality
            self.current_fitter = self.fitter
            
            # Progress callback (only works with single worker due to pickling)
            if self.fitting_config.n_workers == 1:
                def progress_callback(n_eval, current_residual, best_residual):
                    progress_text = (f"Evaluation {n_eval}: "
                                   f"Current={current_residual:.2e}, "
                                   f"Best={best_residual:.2e}")
                    self.progress_var.set(progress_text)
            else:
                progress_callback = None
                self.progress_var.set(f"Optimizing with {self.fitting_config.n_workers} workers... (detailed progress not available)")
            
            self.status_var.set("Running optimization...")
            
            # Run optimization
            self.fitting_results = self.fitter.run_optimization(progress_callback)
            
            # Update GUI with results (must use main thread)
            self.tab_frame.after(0, self.fitting_completed)
            
        except Exception as e:
            error_msg = f"Fitting failed: {str(e)}"
            print(f"Fitting error: {error_msg}")
            traceback.print_exc()
            self.tab_frame.after(0, lambda: self.fitting_failed(error_msg))
    
    def fitting_completed(self):
        """Handle fitting completion (main thread)"""
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.progress_bar.stop()
        
        self.status_var.set("✓ Parameter fitting completed successfully!")
        self.progress_var.set(f"Best residual: {self.fitting_results.best_fit_residual:.2e}")
        
        # Update result displays
        try:
            self.update_comparison_plot()
            self.update_parameter_results()
            
            if self.fitting_results.parameter_uncertainties:
                self.update_uncertainty_analysis()
                
        except Exception as e:
            print(f"Error updating displays: {e}")
            traceback.print_exc()
        
        messagebox.showinfo("Fitting Complete", 
                          "Parameter fitting completed successfully!\\n\\n"
                          f"Best residual: {self.fitting_results.best_fit_residual:.2e}\\n"
                          f"Evaluations: {self.fitting_results.n_evaluations}")
    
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
        if self.uncertainty_analysis_var.get():
            ax.text(0.5, 0.5, 'Running uncertainty analysis...', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=14)
        else:
            ax.text(0.5, 0.5, 'Uncertainty analysis disabled', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=14)
        ax.set_title('Parameter Uncertainty Analysis')
        ax.axis('off')
        self.uncertainty_canvas.draw()
    
    def update_comparison_plot(self):
        """Update model vs target comparison plot"""
        if self.fitting_results is None:
            return
        
        self.comparison_fig.clear()
        
        # Create comparison plot using the fitter's method
        try:
            temp_fig = self.fitter.create_comparison_plot(self.fitting_results)
            
            # Copy plots to our figure
            temp_axes = temp_fig.get_axes()
            if len(temp_axes) >= 2:
                ax1 = self.comparison_fig.add_subplot(121)
                ax2 = self.comparison_fig.add_subplot(122)
                
                # Copy content from temp figure
                for line in temp_axes[0].get_lines():
                    ax1.plot(line.get_xdata(), line.get_ydata(), 
                            color=line.get_color(), linestyle=line.get_linestyle(),
                            marker=line.get_marker(), linewidth=line.get_linewidth(),
                            markersize=line.get_markersize(), label=line.get_label())
                
                for line in temp_axes[1].get_lines():
                    ax2.plot(line.get_xdata(), line.get_ydata(), 
                            color=line.get_color(), linestyle=line.get_linestyle(),
                            marker=line.get_marker(), linewidth=line.get_linewidth(),
                            markersize=line.get_markersize(), label=line.get_label())
                
                # Copy filled areas (uncertainty bands) - recreate instead of copying artists
                for collection in temp_axes[0].collections:
                    if hasattr(collection, 'get_paths') and collection.get_paths():
                        # Get the fill data and recreate the fill_between
                        try:
                            # Extract vertices from the collection paths
                            path = collection.get_paths()[0]
                            vertices = path.vertices
                            if len(vertices) > 0:
                                x_fill = vertices[:, 0]
                                y_fill = vertices[:, 1]
                                ax1.fill(x_fill, y_fill, alpha=collection.get_alpha() or 0.3, 
                                        color=collection.get_facecolor()[0] if len(collection.get_facecolor()) > 0 else 'gray')
                        except:
                            pass  # Skip if extraction fails
                
                for collection in temp_axes[1].collections:
                    if hasattr(collection, 'get_paths') and collection.get_paths():
                        try:
                            path = collection.get_paths()[0]
                            vertices = path.vertices
                            if len(vertices) > 0:
                                x_fill = vertices[:, 0]
                                y_fill = vertices[:, 1]
                                ax2.fill(x_fill, y_fill, alpha=collection.get_alpha() or 0.3,
                                        color=collection.get_facecolor()[0] if len(collection.get_facecolor()) > 0 else 'gray')
                        except:
                            pass  # Skip if extraction fails
                
                # Copy axis properties
                ax1.set_xlabel(temp_axes[0].get_xlabel())
                ax1.set_ylabel(temp_axes[0].get_ylabel())
                ax1.set_title(temp_axes[0].get_title())
                ax1.invert_yaxis()
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                ax2.set_xlabel(temp_axes[1].get_xlabel())
                ax2.set_ylabel(temp_axes[1].get_ylabel())
                ax2.set_title(temp_axes[1].get_title())
                ax2.invert_yaxis()
                ax2.legend()
                ax2.grid(True, alpha=0.3)
            
            # Close temporary figure
            plt.close(temp_fig)
            
        except Exception as e:
            # Fallback simple plot
            print(f"Error creating detailed comparison plot: {e}")
            self._create_simple_comparison_plot()
        
        self.comparison_fig.tight_layout()
        self.comparison_canvas.draw()
    
    def _create_simple_comparison_plot(self):
        """Create simple comparison plot as fallback"""
        ax1 = self.comparison_fig.add_subplot(121)
        ax2 = self.comparison_fig.add_subplot(122)
        
        # Get data
        target_depths = self.target_data['depth'].values
        target_d18O = self.target_data['d18O'].values
        target_D17O = self.target_data['D17O'].values
        
        # Get best-fit model results
        model_results = self.fitting_results.best_fit_model_output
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
        """Update parameter results text display"""
        if self.fitting_results is None:
            return
        
        # Clear existing text
        self.param_results_text.config(state="normal")
        self.param_results_text.delete(1.0, tk.END)
        
        # Format results
        results_text = "PARAMETER FITTING RESULTS\\n"
        results_text += "=" * 60 + "\\n\\n"
        
        # Optimization summary
        results_text += "OPTIMIZATION SUMMARY\\n"
        results_text += "-" * 30 + "\\n"
        results_text += f"Success:               {'✓' if self.fitting_results.optimization_success else '✗'}\\n"
        results_text += f"Best Residual:         {self.fitting_results.best_fit_residual:.6e}\\n"
        results_text += f"Function Evaluations:  {self.fitting_results.n_evaluations}\\n"
        results_text += f"Message:               {self.fitting_results.optimization_message}\\n\\n"
        
        # Best-fit parameters
        results_text += "BEST-FIT PARAMETERS\\n"
        results_text += "-" * 30 + "\\n"
        
        for param, value in self.fitting_results.best_fit_params.items():
            formatted_value = format_parameter_value(param, value)
            results_text += f"{param:22s}: {formatted_value}\\n"
        
        # Parameter uncertainties if available
        if self.fitting_results.parameter_uncertainties:
            results_text += "\\nPARAMETER UNCERTAINTIES (95% CI)\\n"
            results_text += "-" * 60 + "\\n"
            results_text += f"{'Parameter':<20} {'Best Value':<12} {'Min (95%)':<12} {'Max (95%)':<12}\\n"
            results_text += "-" * 60 + "\\n"
            
            for param, (lower, upper) in self.fitting_results.parameter_uncertainties.items():
                best_value = self.fitting_results.best_fit_params[param]
                results_text += f"{param:<20} {best_value:<12.4g} {lower:<12.4g} {upper:<12.4g}\\n"
        
        # Residual statistics if available
        if self.fitting_results.residual_statistics:
            results_text += "\\nRESIDUAL STATISTICS\\n"
            results_text += "-" * 25 + "\\n"
            
            d18O_stats = self.fitting_results.residual_statistics['d18O']
            D17O_stats = self.fitting_results.residual_statistics['D17O']
            
            results_text += f"δ¹⁸O RMSE:             {d18O_stats['rmse']:.4f} ‰\\n"
            results_text += f"δ¹⁸O MAE:              {d18O_stats['mae']:.4f} ‰\\n"
            results_text += f"Δ'¹⁷O RMSE:            {D17O_stats['rmse']:.2f} per meg\\n"
            results_text += f"Δ'¹⁷O MAE:             {D17O_stats['mae']:.2f} per meg\\n"
        
        # Sensitivity analysis if available
        if self.fitting_results.sensitivity_indices:
            results_text += "\\nSENSITIVITY ANALYSIS\\n"
            results_text += "-" * 25 + "\\n"
            
            # Sort by sensitivity (highest first)
            sorted_sensitivity = sorted(
                self.fitting_results.sensitivity_indices.items(),
                key=lambda x: x[1], reverse=True
            )
            
            for param, sensitivity in sorted_sensitivity:
                results_text += f"{param:22s}: {sensitivity:8.4f}\\n"
        
        # Insert text and disable editing
        self.param_results_text.insert(1.0, results_text)
        self.param_results_text.config(state="disabled")
    
    def update_uncertainty_analysis(self):
        """Update uncertainty analysis plots"""
        if (self.fitting_results is None or 
            self.fitting_results.parameter_uncertainties is None):
            return
        
        self.uncertainty_fig.clear()
        
        n_params = len(self.fitting_results.best_fit_params)
        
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