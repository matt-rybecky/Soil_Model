"""
Historical Results GUI Browser
=============================

Interactive GUI for browsing, analyzing, and comparing historical parameter
fitting results. Provides comprehensive visualization and analysis tools
for historical data exploration.

Author: Enhanced Parameter Fitting Implementation for Soil Evaporation Research
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
import threading
import json

from historical_results import HistoricalResultsManager, HistoricalFitRecord
from historical_visualization import HistoricalVisualizationTools
from plotting_utils import PlotCanvas


class HistoricalResultsBrowser:
    """GUI browser for historical parameter fitting results"""
    
    def __init__(self, parent_frame, base_directory: str = "HISTORICAL_RESULTS"):
        """
        Initialize historical results browser
        
        Args:
            parent_frame: Parent tkinter frame
            base_directory: Base directory for historical results
        """
        self.parent_frame = parent_frame
        self.manager = HistoricalResultsManager(base_directory)
        self.visualizer = HistoricalVisualizationTools(self.manager)
        
        # GUI state
        self.selected_fits = []
        self.current_records = []
        
        self.setup_gui()
        self.load_historical_data()
    
    def setup_gui(self):
        """Setup the GUI components"""
        
        # Main container
        self.main_frame = ttk.Frame(self.parent_frame)
        self.main_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Top section: Controls and filters
        self.controls_frame = ttk.LabelFrame(self.main_frame, text="Historical Results Browser")
        self.controls_frame.pack(fill="x", padx=5, pady=5)
        
        # Filter controls
        filter_frame = ttk.Frame(self.controls_frame)
        filter_frame.pack(fill="x", padx=5, pady=5)
        
        # Target data filter
        ttk.Label(filter_frame, text="Target Data File:").grid(row=0, column=0, sticky="w", padx=(0, 5))
        self.target_file_var = tk.StringVar(value="All")
        self.target_file_combo = ttk.Combobox(filter_frame, textvariable=self.target_file_var, 
                                            state="readonly", width=25)
        self.target_file_combo.grid(row=0, column=1, padx=5)
        
        # Success filter
        ttk.Label(filter_frame, text="Show:").grid(row=0, column=2, sticky="w", padx=(10, 5))
        self.success_filter_var = tk.StringVar(value="All")
        self.success_filter_combo = ttk.Combobox(filter_frame, textvariable=self.success_filter_var,
                                               values=["All", "Successful Only", "Failed Only"],
                                               state="readonly", width=15)
        self.success_filter_combo.grid(row=0, column=3, padx=5)
        
        # Refresh and filter buttons
        ttk.Button(filter_frame, text="Apply Filters", 
                  command=self.apply_filters).grid(row=0, column=4, padx=10)
        ttk.Button(filter_frame, text="Refresh", 
                  command=self.load_historical_data).grid(row=0, column=5, padx=5)
        
        # Results table
        self.setup_results_table()
        
        # Bottom section: Analysis and visualization controls
        self.analysis_frame = ttk.LabelFrame(self.main_frame, text="Analysis & Visualization")
        self.analysis_frame.pack(fill="x", padx=5, pady=5)
        
        # Analysis buttons
        buttons_frame = ttk.Frame(self.analysis_frame)
        buttons_frame.pack(fill="x", padx=5, pady=5)
        
        ttk.Button(buttons_frame, text="View Timeline", 
                  command=self.show_timeline).pack(side="left", padx=5)
        ttk.Button(buttons_frame, text="Compare Selected", 
                  command=self.compare_selected).pack(side="left", padx=5)
        ttk.Button(buttons_frame, text="Parameter Evolution", 
                  command=self.show_parameter_evolution).pack(side="left", padx=5)
        ttk.Button(buttons_frame, text="Load Compliant Data", 
                  command=self.load_compliant_data).pack(side="left", padx=5)
        
        # Additional analysis options
        analysis_options_frame = ttk.Frame(self.analysis_frame)
        analysis_options_frame.pack(fill="x", padx=5, pady=5)
        
        ttk.Label(analysis_options_frame, text="Parameter for Evolution:").pack(side="left")
        self.parameter_var = tk.StringVar()
        self.parameter_combo = ttk.Combobox(analysis_options_frame, textvariable=self.parameter_var,
                                          state="readonly", width=20)
        self.parameter_combo.pack(side="left", padx=5)
        
        # Export options
        ttk.Button(analysis_options_frame, text="Export Selected Data", 
                  command=self.export_selected_data).pack(side="right", padx=5)
        ttk.Button(analysis_options_frame, text="Delete Selected", 
                  command=self.delete_selected).pack(side="right", padx=5)
        
        # Plot display area
        self.plot_frame = ttk.LabelFrame(self.main_frame, text="Visualization")
        self.plot_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.plot_canvas = None
        self.setup_plot_area()
    
    def setup_results_table(self):
        """Setup the results table with fit records"""
        
        table_frame = ttk.LabelFrame(self.main_frame, text="Historical Fits")
        table_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Create treeview for results
        columns = ["Fit ID", "Date", "Target File", "Parameters", "Success", 
                  "Residual", "Evaluations", "Compliance Rate", "Description"]
        
        self.tree = ttk.Treeview(table_frame, columns=columns, show="tree headings", height=12)
        
        # Configure columns
        self.tree.column("#0", width=30, stretch=False)  # Checkbox column
        for col in columns:
            self.tree.heading(col, text=col, anchor="center")
            if col == "Fit ID":
                self.tree.column(col, width=80, stretch=False)
            elif col == "Date":
                self.tree.column(col, width=100, stretch=False)
            elif col == "Target File":
                self.tree.column(col, width=150)
            elif col == "Parameters":
                self.tree.column(col, width=80, stretch=False)
            elif col == "Success":
                self.tree.column(col, width=70, stretch=False)
            elif col == "Residual":
                self.tree.column(col, width=100, stretch=False)
            elif col == "Evaluations":
                self.tree.column(col, width=90, stretch=False)
            elif col == "Compliance Rate":
                self.tree.column(col, width=100, stretch=False)
            else:
                self.tree.column(col, width=200)
        
        # Add scrollbars
        v_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        h_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        
        # Pack components
        self.tree.pack(side="left", fill="both", expand=True)
        v_scroll.pack(side="right", fill="y")
        h_scroll.pack(side="bottom", fill="x")
        
        # Bind events
        self.tree.bind("<Double-1>", self.on_double_click)
        self.tree.bind("<Button-1>", self.on_single_click)
    
    def setup_plot_area(self):
        """Setup the plot display area"""
        if self.plot_canvas:
            self.plot_canvas.destroy()
        
        # Default empty plot
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, 'Select fits and choose visualization option', 
               ha='center', va='center', transform=ax.transAxes, fontsize=14)
        ax.axis('off')
        
        self.plot_canvas = PlotCanvas(self.plot_frame, fig)
        self.plot_canvas.pack(fill="both", expand=True)
    
    def load_historical_data(self):
        """Load historical fitting data"""
        try:
            # Get all historical fits
            all_records = self.manager.list_historical_fits()
            self.current_records = all_records
            
            # Update target file filter options
            target_files = ["All"] + list(set(record.target_data_file for record in all_records))
            self.target_file_combo['values'] = target_files
            
            # Update parameter combo with all parameters
            all_parameters = set()
            for record in all_records:
                all_parameters.update(record.active_parameters)
            self.parameter_combo['values'] = sorted(list(all_parameters))
            
            # Update table
            self.update_table()
            
            print(f"Loaded {len(all_records)} historical fitting records")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load historical data: {e}")
    
    def apply_filters(self):
        """Apply filters to the historical data"""
        try:
            target_file = self.target_file_var.get()
            success_filter = self.success_filter_var.get()
            
            # Start with all records
            filtered_records = self.manager.list_historical_fits()
            
            # Apply target file filter
            if target_file != "All":
                filtered_records = [r for r in filtered_records if r.target_data_file == target_file]
            
            # Apply success filter
            if success_filter == "Successful Only":
                filtered_records = [r for r in filtered_records if r.optimization_success]
            elif success_filter == "Failed Only":
                filtered_records = [r for r in filtered_records if not r.optimization_success]
            
            self.current_records = filtered_records
            self.update_table()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply filters: {e}")
    
    def update_table(self):
        """Update the results table with current records"""
        # Clear existing items
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        # Add records to table
        for record in self.current_records:
            # Format values
            fit_id = record.fit_id[:8]
            date = record.timestamp[:10]
            target_file = Path(record.target_data_file).name
            n_params = len(record.active_parameters)
            success = "✓" if record.optimization_success else "✗"
            residual = f"{record.best_fit_residual:.2e}" if record.optimization_success else "N/A"
            evaluations = str(record.n_evaluations)
            compliance = f"{record.compliance_rate*100:.1f}%" if record.compliance_rate else "N/A"
            description = record.description[:50] if record.description else "No description"
            
            # Insert into tree
            item_id = self.tree.insert("", "end", values=[
                fit_id, date, target_file, n_params, success,
                residual, evaluations, compliance, description
            ])
            
            # Store full fit ID for reference
            self.tree.set(item_id, "#0", record.fit_id)
    
    def get_selected_fit_ids(self) -> List[str]:
        """Get fit IDs of selected table rows"""
        selected_items = self.tree.selection()
        return [self.tree.set(item, "#0") for item in selected_items]
    
    def on_single_click(self, event):
        """Handle single click on table row"""
        self.selected_fits = self.get_selected_fit_ids()
    
    def on_double_click(self, event):
        """Handle double click on table row - show detailed info"""
        selected_fits = self.get_selected_fit_ids()
        if len(selected_fits) == 1:
            self.show_fit_details(selected_fits[0])
    
    def show_fit_details(self, fit_id: str):
        """Show detailed information for a specific fit"""
        record = self.manager.get_fit_record(fit_id)
        if not record:
            messagebox.showerror("Error", f"Fit record {fit_id} not found")
            return
        
        # Create detail window
        detail_window = tk.Toplevel(self.parent_frame)
        detail_window.title(f"Fit Details - {fit_id}")
        detail_window.geometry("600x500")
        
        # Create text widget with scrollbar
        text_frame = ttk.Frame(detail_window)
        text_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        text_widget = tk.Text(text_frame, wrap="word", font=("Courier", 10))
        scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        # Generate detailed info text
        detail_text = self.generate_fit_detail_text(record)
        text_widget.insert("1.0", detail_text)
        text_widget.config(state="disabled")
        
        text_widget.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
    
    def generate_fit_detail_text(self, record: HistoricalFitRecord) -> str:
        """Generate detailed text information for a fit record"""
        text_lines = [
            f"FIT DETAILS - {record.fit_id}",
            "=" * 50,
            "",
            f"Date/Time: {record.timestamp}",
            f"Target Data: {record.target_data_file}",
            f"Description: {record.description or 'No description'}",
            f"Tags: {', '.join(record.tags) if record.tags else 'None'}",
            "",
            "OPTIMIZATION RESULTS:",
            "-" * 25,
            f"Success: {'Yes' if record.optimization_success else 'No'}",
            f"Best Residual: {record.best_fit_residual:.6e}",
            f"Function Evaluations: {record.n_evaluations:,}",
            f"Optimization Time: {record.optimization_time:.1f} seconds",
            "",
            "FITTED PARAMETERS:",
            "-" * 20
        ]
        
        for param, value in record.best_fit_params.items():
            uncertainty_text = ""
            if record.parameter_uncertainties and param in record.parameter_uncertainties:
                lower, upper = record.parameter_uncertainties[param]
                uncertainty_text = f" [{lower:.4g}, {upper:.4g}]"
            
            text_lines.append(f"  {param:20s}: {value:10.4g}{uncertainty_text}")
        
        if record.compliance_rate is not None:
            text_lines.extend([
                "",
                "UNCERTAINTY ANALYSIS:",
                "-" * 22,
                f"Compliance Rate: {record.compliance_rate*100:.1f}%",
                f"Compliant Samples: {record.n_compliant_samples:,}",
                f"Method: {record.uncertainty_method}"
            ])
        
        if record.fitting_config:
            text_lines.extend([
                "",
                "FITTING CONFIGURATION:",
                "-" * 25
            ])
            
            # Show key configuration parameters
            config = record.fitting_config
            if 'max_iterations' in config:
                text_lines.append(f"  Max Iterations: {config['max_iterations']}")
            if 'population_size' in config:
                text_lines.append(f"  Population Size: {config['population_size']}")
            if 'confidence_level' in config:
                text_lines.append(f"  Confidence Level: {config['confidence_level']:.1%}")
        
        return "\n".join(text_lines)
    
    def show_timeline(self):
        """Show timeline visualization of all visible fits"""
        try:
            if not self.current_records:
                messagebox.showwarning("Warning", "No historical fits to display")
                return
            
            fig = self.visualizer.create_fits_timeline_plot(self.current_records)
            self.update_plot(fig)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to create timeline: {e}")
    
    def compare_selected(self):
        """Compare selected fits"""
        try:
            selected_fits = self.get_selected_fit_ids()
            if len(selected_fits) < 2:
                messagebox.showwarning("Warning", "Select at least 2 fits for comparison")
                return
            
            # Create comparison plot
            fig = self.visualizer.create_fits_comparison_plot(selected_fits)
            self.update_plot(fig)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to compare fits: {e}")
    
    def show_parameter_evolution(self):
        """Show parameter evolution over time"""
        try:
            parameter = self.parameter_var.get()
            if not parameter:
                messagebox.showwarning("Warning", "Please select a parameter")
                return
            
            fig = self.visualizer.create_parameter_evolution_plot(self.current_records, parameter)
            self.update_plot(fig)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to show parameter evolution: {e}")
    
    def load_compliant_data(self):
        """Load compliant parameter data for additional analysis"""
        try:
            selected_fits = self.get_selected_fit_ids()
            if len(selected_fits) != 1:
                messagebox.showwarning("Warning", "Select exactly one fit to load compliant data")
                return
            
            fit_id = selected_fits[0]
            compliant_df = self.manager.load_compliant_parameters(fit_id)
            
            if compliant_df is None:
                messagebox.showwarning("Warning", "No compliant parameter data available for this fit")
                return
            
            # Show data in new window
            self.show_compliant_data_window(fit_id, compliant_df)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load compliant data: {e}")
    
    def show_compliant_data_window(self, fit_id: str, compliant_df: pd.DataFrame):
        """Show compliant data in a new window"""
        data_window = tk.Toplevel(self.parent_frame)
        data_window.title(f"Compliant Parameters - {fit_id}")
        data_window.geometry("800x600")
        
        # Create frame for data display
        data_frame = ttk.LabelFrame(data_window, text=f"Compliant Parameters ({len(compliant_df)} samples)")
        data_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Create treeview for data
        columns = list(compliant_df.columns)
        tree = ttk.Treeview(data_frame, columns=columns, show="headings", height=15)
        
        # Configure columns
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        
        # Add data
        for _, row in compliant_df.head(100).iterrows():  # Limit to first 100 rows
            tree.insert("", "end", values=list(row))
        
        # Add scrollbars
        v_scroll = ttk.Scrollbar(data_frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=v_scroll.set)
        
        tree.pack(side="left", fill="both", expand=True)
        v_scroll.pack(side="right", fill="y")
        
        # Add statistics
        stats_frame = ttk.LabelFrame(data_window, text="Statistics")
        stats_frame.pack(fill="x", padx=10, pady=5)
        
        stats_text = tk.Text(stats_frame, height=8, font=("Courier", 9))
        stats_text.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Generate statistics
        stats_info = []
        stats_info.append(f"Total compliant samples: {len(compliant_df):,}")
        stats_info.append("")
        stats_info.append("Parameter Statistics:")
        stats_info.append("-" * 25)
        
        for col in compliant_df.columns:
            if col not in ['evaluation_id', 'residual']:
                mean_val = compliant_df[col].mean()
                std_val = compliant_df[col].std()
                min_val = compliant_df[col].min()
                max_val = compliant_df[col].max()
                stats_info.append(f"{col:15s}: mean={mean_val:8.3f}, std={std_val:8.3f}, range=[{min_val:8.3f}, {max_val:8.3f}]")
        
        stats_text.insert("1.0", "\n".join(stats_info))
        stats_text.config(state="disabled")
        
        # Export button
        export_frame = ttk.Frame(data_window)
        export_frame.pack(fill="x", padx=10, pady=5)
        
        ttk.Button(export_frame, text="Export to CSV", 
                  command=lambda: self.export_compliant_data(fit_id, compliant_df)).pack(side="right")
    
    def export_compliant_data(self, fit_id: str, compliant_df: pd.DataFrame):
        """Export compliant data to CSV"""
        try:
            filename = filedialog.asksaveasfilename(
                title="Save Compliant Parameters",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                initialname=f"compliant_parameters_{fit_id[:8]}.csv"
            )
            
            if filename:
                compliant_df.to_csv(filename, index=False)
                messagebox.showinfo("Success", f"Data exported to {filename}")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export data: {e}")
    
    def export_selected_data(self):
        """Export selected fits data"""
        try:
            selected_fits = self.get_selected_fit_ids()
            if not selected_fits:
                messagebox.showwarning("Warning", "No fits selected")
                return
            
            filename = filedialog.asksaveasfilename(
                title="Export Fit Summary",
                defaultextension=".json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
                initialname=f"fit_summary_{len(selected_fits)}_fits.json"
            )
            
            if filename:
                export_data = []
                for fit_id in selected_fits:
                    record = self.manager.get_fit_record(fit_id)
                    if record:
                        export_data.append({
                            'fit_id': record.fit_id,
                            'timestamp': record.timestamp,
                            'target_data_file': record.target_data_file,
                            'optimization_success': record.optimization_success,
                            'best_fit_params': record.best_fit_params,
                            'best_fit_residual': record.best_fit_residual,
                            'parameter_uncertainties': record.parameter_uncertainties,
                            'description': record.description
                        })
                
                with open(filename, 'w') as f:
                    json.dump(export_data, f, indent=2, default=str)
                
                messagebox.showinfo("Success", f"Data exported to {filename}")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export data: {e}")
    
    def delete_selected(self):
        """Delete selected fit records"""
        try:
            selected_fits = self.get_selected_fit_ids()
            if not selected_fits:
                messagebox.showwarning("Warning", "No fits selected")
                return
            
            # Confirm deletion
            result = messagebox.askyesno(
                "Confirm Deletion",
                f"Are you sure you want to delete {len(selected_fits)} fit record(s)?\n\n"
                "This action cannot be undone."
            )
            
            if result:
                deleted_count = 0
                for fit_id in selected_fits:
                    if self.manager.delete_fit_record(fit_id):
                        deleted_count += 1
                
                messagebox.showinfo("Success", f"Deleted {deleted_count} fit record(s)")
                self.load_historical_data()  # Refresh the display
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to delete records: {e}")
    
    def update_plot(self, fig):
        """Update the plot display"""
        if self.plot_canvas:
            self.plot_canvas.destroy()
        
        self.plot_canvas = PlotCanvas(self.plot_frame, fig)
        self.plot_canvas.pack(fill="both", expand=True)