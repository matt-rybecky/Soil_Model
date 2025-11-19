# Soil Evaporation Model with Triple Oxygen Isotope Tracking

A comprehensive numerical model for simulating water evaporation from soils with simultaneous tracking of liquid water isotopologue compositions (δ¹⁸O, δ¹⁷O, Δ'¹⁷O).

## Authors & Attribution

- **Catt Peshek** (University of New Mexico) - Experimental design and conduction, model concepts, and lead researcher
- **Dan Breecker** (University of Texas at Austin) - Original scientific model development and advisement
- **Zach Sharp** (University of New Mexico) - Isotope physics validation, model concepts, and advisement
- **Matthew Rybecky** (University of New Mexico) - Python implementation, physics validation and computational optimization


## Citation

If you use this model in research, please cite:
[Manuscript in preparation - Peshek, C., Breecker, D.L., Sharp Z., Rybecky, M.]

## Scientific Background

This model implements the Craig-Gordon equilibration theory for oxygen isotope fractionation during water, water vapor transitions. Key features include:

- **Temperature Diffusion**: Solves the heat equation with or without surface forcing and updates all temperature dependent factors of the model (toggleable)
- **Vapor Diffusion**: Molecular diffusion of water isotopologues through soil pores using Fick's second law with isotologue mass tracking
- **Equilibrium Fractionation**: Temperature-dependent liquid-vapor equilibrium based on Horita & Wesolowski (1994)
- **Kinetic Fractionation**: Mass-dependent phase change rate differences between isotopologues controlled by Craig-Gordon theory
- **Atmospheric Forcing**: ERA5 meteorological data or constant atmospheric conditions
- **Boundary Layer Physics**: Aerodynamic resistance and flux/resistance coupling at soil surface (Monun-Obethsd.... citation)

## Installation

### System Requirements

- Python 3.8 or higher
- Operating System: Windows, macOS, or Linux
- Memory: 4GB RAM minimum, 8GB recommended
- Storage: 500MB for model and sample data

### Required Dependencies

Install dependencies using pip:

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install numpy>=1.20.0
pip install scipy>=1.7.0
pip install pandas>=1.3.0
pip install matplotlib>=3.5.0
pip install plotly>=5.0.0
pip install pyyaml>=6.0
```

### GUI Dependencies

For the graphical interface, tkinter is required (usually included with Python):

**Linux users may need to install tkinter separately:**
```bash
# Ubuntu/Debian
sudo apt-get install python3-tk

# CentOS/RHEL
sudo yum install tkinter

# Fedora
sudo dnf install python3-tkinter
```

### Download and Setup

1. **Clone or download** this repository to your local machine
2. **Navigate** to the model directory:
   ```bash
   cd Soil_Full_init
   ```
3. **Generate lookup tables** (required for fast execution):
   ```bash
   python generate_lookup_tables.py
   ```
4. **Test installation** by running the GUI:
   ```bash
   python gui_main.py
   ```

## Usage Guide

### Quick Start with GUI

1. **Launch the GUI application:**
   ```bash
   python gui_main.py
   ```

2. **Configure model parameters** using the interface:
   - Soil properties (porosity, depth, temperature profile)
   - Atmospheric conditions (temperature, humidity, isotope composition)
   - Numerical settings (simulation duration, time steps)

3. **Select input data** (constant or variable):
   - Select atmospheric conditions (input fields)
   - Meteorological data (CSV format)
   

4. **Run simulation** and view results:
   - Real-time progress monitoring in the terminal
   - Comprehensive plotting tools for results visualization
   - Export options for data and figures

### Sample Data

The model comes with sample datasets for testing and learning:

#### Sample ERA5 Data
- **File**: `sample_era5_summer2023.csv`
- **Location**: Representative mid-latitude site
- **Period**: Summer 2023 (typical evaporation conditions)
- **Variables**: Temperature, humidity, pressure, skin temperature
- **Temporal Resolution**: Hourly data


## Model Configuration

### Configuration Files

The model uses JSON configuration files for parameter specification:

```yaml
# Example configuration structure
soil:
  depth: 30.0              # Soil column depth (cm)
  total_porosity: 0.4      # Total porosity (cm³/cm³)
  tortuosity: 0.66         # Tortuosity factor
  
atmospheric:
  mean_air_temperature: 25.0    # Air temperature (°C)
  relative_humidity: 50.0       # Relative humidity (%)
  d18O_vapor: -15.0            # δ¹⁸O of atmospheric vapor (‰)
  
numerical:
  run_days: 30.0           # Simulation duration (days)
  save_interval_hours: 6.0 # Output time resolution
```

### Parameter Sensitivity

Key parameters affecting model behavior:

1. **Soil Properties**:
   - Porosity: Controls vapor transport capacity
   - Tortuosity: Affects diffusion rate (typical range: 0.5-0.8)
   - Water content: Determines liquid/vapor partitioning

2. **Atmospheric Conditions**:
   - Temperature: Exponential effect on vapor pressure, mild effect on     fractionation
   - Humidity: Controls evaporation driving force
   - Wind speed: Affects boundary layer resistance

3. **Isotope Composition**:
   - Initial δ¹⁸O: Starting isotope parameter
   - Δ'¹⁷O: Triple oxygen isotope parameter

## Data Formats

### ERA5 Input Data

Required CSV format for meteorological forcing:

```csv
datetime,temperature_2m,skin_temperature,relative_humidity,surface_pressure, wind_speed
2023-06-01 00:00:00,22.5,24.1,65.2,101325,2
2023-06-01 01:00:00,21.8,23.4,68.1,101320,3
...
```

**Column Descriptions:**
- `datetime`: ISO format timestamp
- `temperature_2m`: Air temperature at 2m height (°C)
- `skin_temperature`: Soil surface temperature (°C)
- `relative_humidity`: Relative humidity (%)
- `surface_pressure`: Atmospheric pressure (Pa)
- `wind_speed`: Wind Speed (m/s)

### Output Data

FILL IN HERE
## Interpretation of Results

### Key Output Variables

1. **Evaporation Rate (mm/day)**:
   - Instantaneous evaporation flux
   - Typically decreases exponentially with time
   - Sensitive to atmospheric conditions

2. **δ¹⁸O Evolution (‰)**:
   - Increasing values indicate evaporative enrichment
   - Surface > subsurface gradients develop
   - Asymptotic approach to atmospheric values

3. **Δ'¹⁷O Signatures (per meg)**:
   - Diagnostic of kinetic vs. equilibrium fractionation
   - Modified values indicate kinetic effects
   - Useful for process identification

## Model Validation

The model has been validated against:

1. **Laboratory Experiments**:
   - Controlled evaporation studies for soil with known properties
   - Known temperature and humidity conditions
   - Known initial isotope values
   - Measured isotope evolution

2. **Field Observations**:
   - Natural soil profiles
   - Meteorological reanalysis data
   - Long-term monitoring sites with soil pits

## License

This software is distributed under the MIT License. See `LICENSE` file for full terms.

## Support and Contributing

### Reporting Issues

Please report bugs, feature requests, or questions to Matt Rybecky:

**Email Contact**: mrybecky@unm.edu


### Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request with clear description

## Acknowledgments

- **Funding**: [Funding source information]
- **Collaborators**: Research group members and advisors
- **Software**: Built with Python scientific computing ecosystem
- **Data**: ERA5 reanalysis data from Copernicus Climate Change Service

## References

1. Horita, J., & Wesolowski, D. J. (1994). Liquid-vapor fractionation of oxygen and hydrogen isotopes of water from the freezing to the critical temperature. *Geochimica et Cosmochimica Acta*, 58(16), 3425-3437.

2. Craig, H., & Gordon, L. I. (1965). Deuterium and oxygen 18 variations in the ocean and the marine atmosphere. In *Stable Isotopes in Oceanographic Studies and Paleotemperatures* (pp. 9-130).

3. Luz, B., & Barkan, E. (2010). Variations of 17O/16O and 18O/16O in meteoric waters. *Geochimica et Cosmochimica Acta*, 74(22), 6276-6286.

---

**Version**: 2.0  
**Last Updated**: November 2024  
**Documentation**: Comprehensive  
**Status**: Production Ready
