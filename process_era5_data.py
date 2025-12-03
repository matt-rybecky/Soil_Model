#!/usr/bin/env python3
"""
Process ERA5 lab conditions data:
1. Average to 1-hour intervals
2. Smooth extrapolation for humidity regions below 15%
3. Split into three time periods (0-20, 20-60, 60-100 days)
"""

import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d
import matplotlib.pyplot as plt
from pathlib import Path

def load_and_clean_data(file_path):
    """Load the CSV data and handle missing values."""
    print("Loading ERA5 data...")
    df = pd.read_csv(file_path)
    
    # Convert datetime column
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.set_index('datetime')
    
    # Remove rows with all NaN values (except the last columns which might be always the same)
    df = df.dropna(subset=['temperature_2m', 'skin_temperature', 'relative_humidity'])
    
    print(f"Loaded {len(df)} valid data points")
    print(f"Data spans from {df.index[0]} to {df.index[-1]}")
    
    return df

def hourly_average_data(df):
    """Average the data to 1-hour intervals."""
    print("Averaging data to 1-hour intervals...")
    
    # Resample to hourly intervals and take mean
    df_hourly = df.resample('1H').mean()
    
    # Forward fill any missing values that might result from resampling
    df_hourly = df_hourly.fillna(method='ffill')
    
    print(f"Hourly averaged data has {len(df_hourly)} data points")
    
    return df_hourly

def identify_constant_humidity_regions(humidity, threshold=15.0, min_duration=3):
    """Identify regions where humidity is constantly at the threshold value."""
    print(f"Identifying regions of constant {threshold}% humidity...")
    
    # Find where humidity equals threshold
    is_threshold = np.abs(humidity - threshold) < 0.001
    
    # Find continuous regions
    regions = []
    start_idx = None
    
    for i, is_thresh in enumerate(is_threshold):
        if is_thresh and start_idx is None:
            start_idx = i
        elif not is_thresh and start_idx is not None:
            # End of a constant region
            if i - start_idx >= min_duration:  # Only consider regions longer than min_duration
                regions.append((start_idx, i-1))
            start_idx = None
    
    # Handle case where data ends in a constant region
    if start_idx is not None and len(humidity) - start_idx >= min_duration:
        regions.append((start_idx, len(humidity)-1))
    
    print(f"Found {len(regions)} regions of constant {threshold}% humidity")
    for i, (start, end) in enumerate(regions):
        duration = end - start + 1
        print(f"  Region {i+1}: indices {start}-{end} (duration: {duration} hours)")
    
    return regions

def smooth_humidity_extrapolation(humidity, regions, min_humidity=8.0, threshold=15.0):
    """Apply smooth extrapolation to constant humidity regions."""
    print("Applying smooth extrapolation to humidity regions...")
    
    humidity_modified = humidity.copy()
    
    for region_idx, (start, end) in enumerate(regions):
        region_length = end - start + 1
        print(f"Processing region {region_idx + 1}: {region_length} hours")
        
        if region_length < 6:  # For very short regions, just use a simple dip
            mid_point = start + region_length // 2
            humidity_modified[mid_point] = min_humidity
            # Linear interpolation for the region
            x_vals = np.array([start, mid_point, end])
            y_vals = np.array([threshold, min_humidity, threshold])
            interp_func = interp1d(x_vals, y_vals, kind='linear')
            region_indices = np.arange(start, end + 1)
            humidity_modified[start:end+1] = interp_func(region_indices)
        else:
            # For longer regions, create a smooth curve that dips to min_humidity
            # Use a parabolic or sinusoidal shape
            region_indices = np.arange(region_length)
            
            # Create a smooth curve that starts and ends at threshold, dips to min_humidity
            # Use a cosine function for smoothness
            curve = min_humidity + (threshold - min_humidity) * (1 + np.cos(2 * np.pi * region_indices / (region_length - 1))) / 2
            
            # Ensure the curve starts and ends at exactly the threshold
            curve[0] = threshold
            curve[-1] = threshold
            
            humidity_modified[start:end+1] = curve
    
    return humidity_modified

def plot_humidity_comparison(original, modified, regions, output_path):
    """Create a comparison plot of original vs modified humidity."""
    print("Creating comparison plot...")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Plot original humidity
    ax1.plot(original.index, original.values, 'b-', alpha=0.7, label='Original')
    ax1.axhline(y=15, color='r', linestyle='--', alpha=0.5, label='15% threshold')
    ax1.set_ylabel('Relative Humidity (%)')
    ax1.set_title('Original Humidity Data')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot modified humidity
    ax2.plot(modified.index, modified.values, 'g-', alpha=0.7, label='Modified')
    ax2.axhline(y=15, color='r', linestyle='--', alpha=0.5, label='15% threshold')
    ax2.axhline(y=8, color='orange', linestyle='--', alpha=0.5, label='8% minimum')
    ax2.set_ylabel('Relative Humidity (%)')
    ax2.set_xlabel('Time')
    ax2.set_title('Modified Humidity Data (Smooth Extrapolation)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Highlight the modified regions
    for start_idx, end_idx in regions:
        start_time = modified.index[start_idx]
        end_time = modified.index[end_idx]
        ax1.axvspan(start_time, end_time, alpha=0.2, color='red')
        ax2.axvspan(start_time, end_time, alpha=0.2, color='green')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Comparison plot saved to {output_path}")

def split_data_by_periods(df, output_dir):
    """Split the data into three time periods and save as separate files."""
    print("Splitting data into time periods...")
    
    start_time = df.index[0]
    
    # Define the three periods
    periods = {
        'day_0_20': (0, 20),
        'day_20_60': (20, 60), 
        'day_60_100': (60, 100)
    }
    
    output_files = []
    
    for period_name, (start_day, end_day) in periods.items():
        period_start = start_time + pd.Timedelta(days=start_day)
        period_end = start_time + pd.Timedelta(days=end_day)
        
        # Extract data for this period
        period_data = df[(df.index >= period_start) & (df.index < period_end)]
        
        # Save to file
        output_file = output_dir / f"Lab_Conditions_{period_name}_hourly.csv"
        period_data.to_csv(output_file)
        output_files.append(output_file)
        
        print(f"Period {period_name}: {len(period_data)} hours saved to {output_file}")
        print(f"  Time range: {period_data.index[0]} to {period_data.index[-1]}")
    
    return output_files

def main():
    """Main processing function."""
    input_file = Path("/home/matthew-rybecky/Science/Models/Soil_Model/ERA5_DATA/Lab_Conditions_100_day_data.csv")
    output_dir = Path("/home/matthew-rybecky/Science/Models/Soil_Model/ERA5_DATA/processed")
    output_dir.mkdir(exist_ok=True)
    
    print("=== ERA5 Data Processing Started ===")
    
    # Step 1: Load and clean data
    df = load_and_clean_data(input_file)
    
    # Step 2: Average to hourly intervals
    df_hourly = hourly_average_data(df)
    
    # Step 3: Identify constant humidity regions
    humidity_regions = identify_constant_humidity_regions(df_hourly['relative_humidity'])
    
    # Step 4: Apply smooth extrapolation
    modified_humidity = smooth_humidity_extrapolation(
        df_hourly['relative_humidity'], 
        humidity_regions,
        min_humidity=8.0,
        threshold=15.0
    )
    
    # Replace the humidity column with modified values
    df_hourly['relative_humidity'] = modified_humidity
    
    # Step 5: Create comparison plot
    original_df = load_and_clean_data(input_file)
    original_hourly = hourly_average_data(original_df)
    
    plot_path = output_dir / "humidity_comparison.png"
    plot_humidity_comparison(
        original_hourly['relative_humidity'], 
        df_hourly['relative_humidity'], 
        humidity_regions, 
        plot_path
    )
    
    # Step 6: Save the complete processed file
    complete_output = output_dir / "Lab_Conditions_100_day_hourly_processed.csv"
    df_hourly.to_csv(complete_output)
    print(f"Complete processed data saved to {complete_output}")
    
    # Step 7: Split into time periods
    output_files = split_data_by_periods(df_hourly, output_dir)
    
    print("=== ERA5 Data Processing Complete ===")
    print(f"Generated files:")
    print(f"  - Complete processed: {complete_output}")
    for file in output_files:
        print(f"  - Time period: {file}")
    print(f"  - Comparison plot: {plot_path}")

if __name__ == "__main__":
    main()