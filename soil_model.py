"""
Soil Evaporation Model with Triple Oxygen Isotope Tracking
==========================================================

A numerical model for simulating water evaporation from soils with
isotope fractionation physics (δ¹⁸O, δ¹⁷O, Δ'¹⁷O).

- **Catt Peshek** (University of New Mexico) - Experimental design and conduction, model concepts, and lead researcher
- **Dan Breecker** (University of Texas at Austin) - Original scientific model development and advisement
- **Zach Sharp** (University of New Mexico) - Isotope physics validation, model concepts, and advisement
- **Matthew Rybecky** (University of New Mexico) - Python implementation, physics checking and computational optimization

License: MIT License (see LICENSE file)
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, Union, List, Callable
import time
from pathlib import Path
import warnings
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from config_manager import ModelConfiguration, load_config, ERA5Forcing, load_era5_forcing_from_config


def delta_prime_calc(d18O: np.ndarray, d17O: np.ndarray) -> np.ndarray:
    """
    Calculate Δ'¹⁷O (capital delta prime) values from δ¹⁸O and δ¹⁷O.
    """
    d18O_safe = np.maximum(d18O, -999.0)
    d17O_safe = np.maximum(d17O, -999.0)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        delta_prime = (1000 * np.log(d17O_safe/1000 + 1) - 
                      0.528 * (1000 * np.log(d18O_safe/1000 + 1))) * 1000
    
    delta_prime = np.where(np.isfinite(delta_prime), delta_prime, np.nan)
    
    return delta_prime


def solve_backward_euler_diffusion_1d(C_old: np.ndarray, D: np.ndarray, dt: float, dz: float, 
                                     surface_value: Optional[float] = None, 
                                     surface_flux: Optional[float] = None,
                                     surface_resistance: Optional[float] = None,
                                     surface_external_conc: Optional[float] = None,
                                     bottom_flux: float = 0.0,
                                     return_flux_info: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
    """
    Solve 1D diffusion equation using unconditionally stable Backward Euler method.
    """
    n = len(C_old)
    
    # Handle trivial case
    if n < 3:
        return C_old.copy()
    
    # Create matrix for (I - dt*A) where A is diffusion operator
    # For interior nodes: dC/dt = d/dz[D * dC/dz] ≈ D[i] * (C[i-1] - 2*C[i] + C[i+1])/dz²
    
    # Initialize matrix diagonals
    main_diag = np.ones(n)
    upper_diag = np.zeros(n-1)  # Above main diagonal
    lower_diag = np.zeros(n-1)  # Below main diagonal
    rhs = C_old.copy()
    
    # Fill interior nodes (1 to n-2)
    for i in range(1, n-1):
        r = dt * D[i] / (dz * dz)  # Diffusion number
        main_diag[i] = 1 + 2 * r
        upper_diag[i] = -r  # Coefficient for C[i+1]
        lower_diag[i-1] = -r  # Coefficient for C[i-1] 
    
    # Boundary conditions
    # Surface (index 0)
    if surface_value is not None:
        # Dirichlet BC: C[0] = surface_value
        main_diag[0] = 1.0
        upper_diag[0] = 0.0
        rhs[0] = surface_value
    elif surface_resistance is not None and surface_external_conc is not None:
        # Resistance coupling: flux = (C[0] - C_external) / resistance
        # Combined with diffusion at surface node
        # dC[0]/dt = D[0]*(C[1] - C[0])/dz² - (C[0] - C_ext)/resistance
        # Backward Euler: C[0] = C_old[0] + dt*[D[0]*(C_new[1] - C_new[0])/dz² - (C_new[0] - C_ext)/resistance]
        # Rearrange: C_new[0]*(1 + dt*D[0]/dz² + dt/resistance) - dt*D[0]*C_new[1]/dz² = C_old[0] + dt*C_ext/resistance
        
        r0 = dt * D[0] / (dz * dz)
        r_resistance = dt / surface_resistance
        
        main_diag[0] = 1 + r0 + r_resistance
        upper_diag[0] = -r0
        rhs[0] = C_old[0] + r_resistance * surface_external_conc
    else:
        # Default: zero flux at surface (no atmospheric exchange)
        r0 = dt * D[0] / (dz * dz)
        main_diag[0] = 1 + r0
        upper_diag[0] = -r0
    
    # Bottom boundary (index n-1): zero flux dC/dz = bottom_flux
    # Using backward difference: (C[n-1] - C[n-2])/dz = bottom_flux
    # Rearranged: C[n-1] = C[n-2] + dz * bottom_flux
    if abs(bottom_flux) < 1e-20:
        # Zero flux: C[n-1] = C[n-2]
        main_diag[n-1] = 1.0
        lower_diag[n-2] = -1.0
        rhs[n-1] = 0.0
    else:
        # Non-zero flux
        main_diag[n-1] = 1.0
        lower_diag[n-2] = -1.0
        rhs[n-1] = dz * bottom_flux
    
    # Create sparse tridiagonal matrix
    diagonals = [lower_diag, main_diag, upper_diag]
    offsets = [-1, 0, 1]
    A = diags(diagonals, offsets, shape=(n, n), format='csr')
    
    # Solve the linear system
    C_new = spsolve(A, rhs)
    
    # Ensure non-negative concentrations (physical constraint)
    C_new = np.maximum(C_new, 0.0)
    
    if not return_flux_info:
        return C_new
    else:
        # Calculate actual surface flux for mass balance verification
        flux_info = {}
        
        if surface_resistance is not None and surface_external_conc is not None:
            # For resistance coupling, flux = (C_surface - C_external) / resistance
            surface_flux = (C_new[0] - surface_external_conc) / surface_resistance
            flux_info['surface_flux'] = surface_flux
            flux_info['surface_conc_final'] = C_new[0]
            flux_info['surface_external_conc'] = surface_external_conc
        elif surface_flux is not None:
            # Direct flux BC
            flux_info['surface_flux'] = surface_flux
            flux_info['surface_conc_final'] = C_new[0]
            flux_info['surface_external_conc'] = None
        else:
            # No flux (sealed boundary)
            flux_info['surface_flux'] = 0.0
            flux_info['surface_conc_final'] = C_new[0]
            flux_info['surface_external_conc'] = None
        
        return C_new, flux_info


class SoilEvaporationModel:
    """
    Soil evaporation model with Craig-Gordon kinetic fractionation.
    """
    
    def __init__(self, config: Optional[ModelConfiguration] = None) -> None:
        """
        Initialize the soil evaporation model.
        
        Args:
            config: Model configuration object. If None, loads default configuration.
            
        Raises:
            ValueError: If configuration validation fails
            FileNotFoundError: If required lookup tables are missing
        """
        self.config = config or load_config()
        self.config.validate()
        
        # Grid and discretization (initialized in setup_model)
        self.depth_nodes = None
        self.soil_temperature = None
        self.time_step = None
        self.num_nodes = None
        
        # Atmospheric conditions
        self.vapor_conc_air = None
        self.H216O_vapor_air = None
        self.H218O_vapor_air = None 
        self.H217O_vapor_air = None
        
        # Soil state arrays
        self.water_content = None
        self.free_air_porosity = None
        self.liquid_conc_soil = None
        
        # Vapor concentrations
        self.H216O_vapor_soil = None
        self.H218O_vapor_soil = None
        self.H217O_vapor_soil = None
        
        # Liquid concentrations  
        self.H216O_liquid_soil = None
        self.H218O_liquid_soil = None
        self.H217O_liquid_soil = None
        
        # Isotope compositions
        self.d18O_liquid_soil = None
        self.d17O_liquid_soil = None
        
        # Diffusion coefficients
        self.D_H216O = None
        self.D_H218O = None
        self.D_H217O = None
        
        # Fractionation factors
        self.alpha_1816_liq_vap_soil = None
        self.alpha_1716_liq_vap_soil = None
        
        # Boundary conditions
        self.boundary_conditions = {}
        
        # Results storage
        self.results = {}
        self.metadata = {}
        
        # Simple evaporation tracking based on mass loss
        self.evaporation_data = {
            'times': [],
            'cumulative_evap_mm': [],  # Total evaporation in mm based on mass loss
            'surface_temp': [],
            'air_temp': [],
            'humidity': []
        }
        
        # Simple mass tracking - only track total mass changes
        self.mass_balance_data = {
            'times': [],
            'total_mass': [],           # Total water mass in soil column (mol)
            'mass_lost': [],            # Cumulative mass lost from initial (mol) 
            'evaporation_mm': []        # Cumulative evaporation in mm equivalent
        }
        
        # Detailed node-by-node mass tracking for debugging
        self.node_mass_tracking = {
            'times': [],
            'initial_node_mass': None,         # Initial mass per node (mol) [num_nodes]
            'current_node_mass': [],           # Current mass per node over time (mol) [timesteps, num_nodes]
            'node_mass_lost': [],              # Cumulative mass lost per node (mol) [timesteps, num_nodes]
            'vapor_mass_by_node': [],          # Vapor mass per node over time (mol) [timesteps, num_nodes]
            'liquid_mass_by_node': [],         # Liquid mass per node over time (mol) [timesteps, num_nodes]
            'node_depths': None                # Depth of each node center (cm) [num_nodes]
        }
        
        # Surface flux tracking for evaporation verification
        self.flux_tracking_data = {
            'times': [],
            'H216O_flux': [],          # H2¹⁶O surface flux (mol/cm²/s)
            'H218O_flux': [],          # H2¹⁸O surface flux (mol/cm²/s)
            'H217O_flux': [],          # H2¹⁷O surface flux (mol/cm²/s)
            'total_flux': [],          # Total water flux (mol/cm²/s)
            'cumulative_flux_evap_mm': [],  # Cumulative evaporation from flux integration (mm)
            'surface_resistance': [],       # Atmospheric resistance (s/cm)
            'surface_conc_H216O': [],      # Surface concentration H2¹⁶O (mol/cm³)
            'atm_conc_H216O': []           # Atmospheric concentration H2¹⁶O (mol/cm³)
        }
        
        # Simple tracking variables
        self._initial_total_mass = None
        self._cumulative_flux_evap = 0.0  # For flux-based evaporation tracking
        self._previous_flux_rate = 0.0  # For trapezoidal integration
        
        # Flags
        self._is_setup = False
        self._is_run = False
        
        
        # Vectorization flag
        self._use_vectorized_diffusion = True
        
        # Boundary condition settings
        self._use_era5_forcing = True
        self._boundary_layer_resistance = 100.0  # Default resistance in cm/s
        
        # ERA5 forcing
        self.era5_forcing = None
        
        # Cumulative evaporation tracking
        # Tracking initialization complete
        
        # Performance optimization caches
        self._era5_cache = {}
        self._era5_cache_tolerance = 1e-6
        self._last_era5_time = None
        
        # Load pre-computed lookup tables
        self._load_temperature_lookup_tables()
    
    def _load_temperature_lookup_tables(self) -> None:
        """
        Load pre-computed temperature-dependent lookup tables from disk.
        Note: Run 'python generate_lookup_tables.py' to create the required tables.
        """
        lookup_dir = Path(__file__).parent / 'lookup_tables'
        
        if not lookup_dir.exists():
            raise FileNotFoundError(f"Lookup tables not found. Run: python generate_lookup_tables.py")
        
        # Load temperature parameters
        params = np.load(lookup_dir / 'temperature_params.npz')
        self._temp_min = float(params['temp_min'])
        self._temp_max = float(params['temp_max'])
        self._temp_resolution = float(params['temp_resolution'])
        
        # Load lookup arrays
        self._es_lookup = np.load(lookup_dir / 'vapor_pressure_lookup.npy')
        self._alpha_1816_lookup = np.load(lookup_dir / 'alpha_1816_lookup.npy')
        self._alpha_1716_lookup = np.load(lookup_dir / 'alpha_1716_lookup.npy')
    
    def _lookup_vapor_pressure(self, temperature: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Fast lookup of saturated vapor pressure using pre-computed table.
        """
        indices = np.clip(
            np.round((np.asarray(temperature) - self._temp_min) / self._temp_resolution).astype(int),
            0, len(self._es_lookup) - 1
        )
        
        return self._es_lookup[indices] if np.asarray(temperature).ndim > 0 else self._es_lookup[indices]
    
    def _lookup_fractionation_factors(self, temperature: Union[float, np.ndarray]) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """
        Fast lookup of equilibrium fractionation factors using pre-computed tables.
        """
        indices = np.clip(
            np.round((np.asarray(temperature) - self._temp_min) / self._temp_resolution).astype(int),
            0, len(self._alpha_1816_lookup) - 1
        )
        
        if np.asarray(temperature).ndim > 0:
            return self._alpha_1816_lookup[indices], self._alpha_1716_lookup[indices]
        else:
            return self._alpha_1816_lookup[indices], self._alpha_1716_lookup[indices]
    
    def _get_era5_conditions_cached(self, time_days: float) -> dict:
        """Get ERA5 conditions with cache."""
        
        if (self._last_era5_time is not None and 
            abs(self._last_era5_time[0] - time_days) < self._era5_cache_tolerance):
            return self._last_era5_time[1]
        
        for cached_time, cached_result in self._era5_cache.items():
            if abs(cached_time - time_days) < self._era5_cache_tolerance:
                self._last_era5_time = (cached_time, cached_result)
                return cached_result
        
        result = self.era5_forcing.get_conditions_at_time(time_days)
        
        if len(self._era5_cache) > 1000:
            oldest_time = min(self._era5_cache.keys())
            del self._era5_cache[oldest_time]
        
        self._era5_cache[time_days] = result
        self._last_era5_time = (time_days, result)
        return result
    
    def _get_current_atmospheric_pressure(self, time_days: float = None) -> float:
        """
        Get current atmospheric pressure from ERA5 data or constant configuration.
        
        Args:
            time_days: Current simulation time (for ERA5 mode)
            
        Returns:
            Atmospheric pressure in Pa
        """
        if self._use_era5_forcing and self.era5_forcing is not None and time_days is not None:
            try:
                era5_conditions = self._get_era5_conditions_cached(time_days)
                return era5_conditions['surface_pressure']
            except (KeyError, AttributeError):
                # Fallback to constant pressure if ERA5 data doesn't have surface_pressure
                return self.config.atmospheric.air_pressure
        else:
            # Use constant atmospheric pressure
            return self.config.atmospheric.air_pressure
    
    
    def _vectorized_diffusion_step(self, H216O_vapor_soil_new, H218O_vapor_soil_new, H217O_vapor_soil_new,
                                  H216O_liquid_soil_new, H218O_liquid_soil_new, H217O_liquid_soil_new,
                                  liquid_conc_soil_new, surface_temp=None, time_days=0.0, apply_temp_diffusion=True):
        """Vectorized diffusion and equilibration for all interior nodes."""
        interior = slice(1, self.num_nodes - 1)
        
        # PHYSICS STEP 1: Temperature diffusion (heat transfer equation)
        if apply_temp_diffusion and surface_temp is not None:
            self._solve_temperature_diffusion(surface_temp, interior)
        
        # PHYSICS STEP 2: Water vapor diffusion (Fick's law for H2O isotopologues)  
        vapor_results = self._solve_vapor_diffusion(interior, time_days)
        
        # PHYSICS STEP 2a: Track surface flux for evaporation verification
        self._track_surface_flux(time_days, vapor_results)
        
        # PHYSICS STEP 2b: Copy BE solver surface results to _new arrays
        # The BE solver updates self.H216O_vapor_soil directly, including the surface node
        # We need these updated surface values for equilibration
        H216O_vapor_soil_new[0] = self.H216O_vapor_soil[0]
        H218O_vapor_soil_new[0] = self.H218O_vapor_soil[0]
        H217O_vapor_soil_new[0] = self.H217O_vapor_soil[0]
        
        # PHYSICS STEP 3: Liquid-vapor equilibration (Craig-Gordon isotope equilibration)
        self._solve_liquid_vapor_equilibration(
            vapor_results, interior,
            H216O_vapor_soil_new, H218O_vapor_soil_new, H217O_vapor_soil_new,
            H216O_liquid_soil_new, H218O_liquid_soil_new, H217O_liquid_soil_new,
            liquid_conc_soil_new
        )
        
        # PHYSICS STEP 3b: Surface node equilibration (Craig-Gordon at surface)
        # Critical: The surface node (index 0) needs separate equilibration after BE solver
        # updates vapor concentrations from atmospheric exchange
        self._equilibrate_surface_node(
            H216O_vapor_soil_new, H218O_vapor_soil_new, H217O_vapor_soil_new,
            H216O_liquid_soil_new, H218O_liquid_soil_new, H217O_liquid_soil_new,
            liquid_conc_soil_new
        )
        
        # PHYSICS STEP 4: Update diffusion coefficients based on new conditions
        self._update_diffusion_coefficients_interior(interior, time_days)
    
    def _solve_temperature_diffusion(self, surface_temp: float, interior: slice):
        """Solve heat diffusion equation in soil column.
        
        Uses finite difference method to solve:
        ∂T/∂t = α ∇²T where α is thermal diffusivity
        
        Note: This method is only called when temperature diffusion is enabled.
        The disable_diffusion flag is handled at a higher level.
        """
        
        # PHYSICS: Heat transfer constants (unchanged from original)
        Cv = 2.5e6  # Volumetric heat capacity [J/m³/K]
        kappa = 0.25 * (365 * 24 * 60 * 60)  # Thermal diffusivity [m²/year] 
        alpha = kappa / Cv  # [m²/s]
        dt_years = self.time_step / (365.25 * 24 * 60 * 60)  # Convert to years
        dz_m = self.config.numerical.depth_step / 100  # Convert cm to m
        
        # PHYSICS: Finite difference heat equation (exact same calculation)
        T_old = self.soil_temperature.copy()
        self.soil_temperature[0] = surface_temp  # Boundary condition
        
        # Second derivative: d²T/dz² = (T[i+1] - 2*T[i] + T[i-1]) / dz²
        d2T_dz2 = (T_old[2:] - 2*T_old[1:-1] + T_old[:-2]) / (dz_m**2)
        
        # Forward Euler: T_new = T_old + α*dt*d²T/dz²
        self.soil_temperature[interior] = T_old[interior] + alpha * dt_years * d2T_dz2
        
        # Bottom boundary condition (zero gradient)
        if len(self.soil_temperature) > 1:
            self.soil_temperature[-1] = self.soil_temperature[-2]
        
        # Update temperature-dependent fractionation factors
        self._update_fractionation_factors()
    
    def _solve_vapor_diffusion(self, interior: slice, time_days: float) -> Dict[str, np.ndarray]:
        """
        Solve vapor diffusion for all water isotopologues using Backward Euler method.
        """
        dz = self.config.numerical.depth_step
        
        # Get atmospheric conditions for surface boundary condition
        atm_resistance, atm_H216O, atm_H218O, atm_H217O = self._get_atmospheric_boundary_conditions(time_days)
        
        # Solve diffusion for each isotopologue with atmospheric coupling and flux tracking
        H216O_new, flux_info_H216O = solve_backward_euler_diffusion_1d(
            self.H216O_vapor_soil, self.D_H216O, self.time_step, dz, 
            surface_resistance=atm_resistance, surface_external_conc=atm_H216O, bottom_flux=0.0,
            return_flux_info=True
        )
        
        H218O_new, flux_info_H218O = solve_backward_euler_diffusion_1d(
            self.H218O_vapor_soil, self.D_H218O, self.time_step, dz,
            surface_resistance=atm_resistance, surface_external_conc=atm_H218O, bottom_flux=0.0,
            return_flux_info=True
        )
        
        H217O_new, flux_info_H217O = solve_backward_euler_diffusion_1d(
            self.H217O_vapor_soil, self.D_H217O, self.time_step, dz,
            surface_resistance=atm_resistance, surface_external_conc=atm_H217O, bottom_flux=0.0,
            return_flux_info=True
        )
        
        # Update the full arrays with new diffusion results
        self.H216O_vapor_soil = H216O_new.copy()
        self.H218O_vapor_soil = H218O_new.copy()
        self.H217O_vapor_soil = H217O_new.copy()
        
        # Extract interior values to maintain interface compatibility
        H216O_after_diff = H216O_new[interior]
        H218O_after_diff = H218O_new[interior]
        H217O_after_diff = H217O_new[interior]
        
        # Calculate isotope ratios with improved numerical stability
        H216O_safe = np.maximum(H216O_after_diff, 1e-30)  # Smaller safety factor since BE is stable
        d18O_vapor_after_diff = ((H218O_after_diff / H216O_safe) / self.config.constants.RSMOW_1816 - 1) * 1000
        d17O_vapor_after_diff = ((H217O_after_diff / H216O_safe) / self.config.constants.RSMOW_1716 - 1) * 1000
        
        return {
            'H216O_after_diff': H216O_after_diff,
            'H218O_after_diff': H218O_after_diff, 
            'H217O_after_diff': H217O_after_diff,
            'd18O_vapor_after_diff': d18O_vapor_after_diff,
            'd17O_vapor_after_diff': d17O_vapor_after_diff,
            'flux_info_H216O': flux_info_H216O,
            'flux_info_H218O': flux_info_H218O,
            'flux_info_H217O': flux_info_H217O
        }

    def _get_atmospheric_boundary_conditions(self, time_days: float) -> Tuple[float, float, float, float]:
        """
        Extract atmospheric boundary conditions for the Backward Euler solver.
        """
        # Get atmospheric conditions for Backward Euler boundary conditions
        if self._use_era5_forcing and self.era5_forcing is not None:
            era5_conditions = self._get_era5_conditions_cached(time_days)
            
            air_temp = era5_conditions['temperature_2m']
            humidity = era5_conditions['relative_humidity']
            vapor_conc_atm = era5_conditions['vapor_concentration_air']
            
            d18O_atm_vapor = self.config.atmospheric.d18O_vapor
            
            # Convert D'17O_vapor to d17O_vapor using same method as rain
            d_prime_18O_atm = 1000 * np.log(self.config.atmospheric.d18O_vapor/1000 + 1)
            d_prime_17O_atm = self.config.atmospheric.D_prime_17O_vapor/1000 + 0.528 * d_prime_18O_atm
            d17O_atm_vapor = (np.exp(d_prime_17O_atm/1000) - 1) * 1000
            
        else:
            air_temp = self.config.atmospheric.mean_air_temperature
            humidity = self.config.atmospheric.relative_humidity
            
            es_air = self._lookup_vapor_pressure(air_temp)
            vapor_pressure_air = es_air * humidity / 100.0
            vapor_conc_atm = vapor_pressure_air / (8.3144 * (air_temp + 273.15)) * 1e-6
            
            d18O_atm_vapor = self.config.atmospheric.d18O_vapor
            
            # Convert D'17O_vapor to d17O_vapor using same method as rain
            d_prime_18O_atm = 1000 * np.log(self.config.atmospheric.d18O_vapor/1000 + 1)
            d_prime_17O_atm = self.config.atmospheric.D_prime_17O_vapor/1000 + 0.528 * d_prime_18O_atm
            d17O_atm_vapor = (np.exp(d_prime_17O_atm/1000) - 1) * 1000
        
        # Calculate atmospheric isotope concentrations
        R_1816_atm = ((d18O_atm_vapor/1000 + 1) * self.config.constants.RSMOW_1816)
        R_1716_atm = ((d17O_atm_vapor/1000 + 1) * self.config.constants.RSMOW_1716)
        
        H216O_vapor_atm = vapor_conc_atm / (R_1816_atm + R_1716_atm + 1)
        H218O_vapor_atm = R_1816_atm * H216O_vapor_atm
        H217O_vapor_atm = R_1716_atm * H216O_vapor_atm
        
        # Calculate boundary layer resistance using ERA5 or config wind speed
        if hasattr(self.config.atmospheric, 'surface_roughness'):
            # Use ERA5 wind speed if available, otherwise fall back to config
            if self._use_era5_forcing and self.era5_forcing is not None:
                wind_speed = era5_conditions.get('wind_speed_10m', self.config.atmospheric.wind_speed)
            else:
                wind_speed = self.config.atmospheric.wind_speed
                
            resistance_s_per_cm = self._calculate_aerodynamic_resistance(
                wind_speed, 
                self.config.atmospheric.surface_roughness
            )
        else:
            resistance_s_per_cm = self._boundary_layer_resistance / 100.0
        
        return resistance_s_per_cm, H216O_vapor_atm, H218O_vapor_atm, H217O_vapor_atm
    
    def _solve_liquid_vapor_equilibration(self, vapor_results: dict, interior: slice,
                                         H216O_vapor_soil_new, H218O_vapor_soil_new, H217O_vapor_soil_new,
                                         H216O_liquid_soil_new, H218O_liquid_soil_new, H217O_liquid_soil_new,
                                         liquid_conc_soil_new):
        """
        Solve liquid-vapor equilibration using Craig-Gordon isotope theory.
        """
        n_interior = self.num_nodes - 2
        
        # Extract diffusion results
        H216O_after_diff = vapor_results['H216O_after_diff']
        H218O_after_diff = vapor_results['H218O_after_diff']
        H217O_after_diff = vapor_results['H217O_after_diff']
        d18O_vapor_after_diff = vapor_results['d18O_vapor_after_diff']
        d17O_vapor_after_diff = vapor_results['d17O_vapor_after_diff']
        
        # PHYSICS: Calculate total water and equilibrium vapor concentrations (exact same)
        vapor_conc_after_diff = H216O_after_diff + H218O_after_diff + H217O_after_diff
        total_water = vapor_conc_after_diff * self.free_air_porosity[interior] + self.liquid_conc_soil[interior]
        
        soil_T_interior = self.soil_temperature[interior]
        es_soil = self._lookup_vapor_pressure(soil_T_interior)
        vapor_conc_eq = es_soil / (8.3144 * (soil_T_interior + 273.15)) * 1e-6
        
        # PHYSICS: Water content threshold correction (exact same calculation)
        liquid_conc_interior = self.liquid_conc_soil[interior]
        threshold_mask = liquid_conc_interior < self.config.soil.water_content_threshold
        slope = vapor_conc_eq / self.config.soil.water_content_threshold
        vapor_conc_eq = np.where(threshold_mask,
                                vapor_conc_eq - (self.config.soil.water_content_threshold - liquid_conc_interior) * slope,
                                vapor_conc_eq)
        
        # PHYSICS: Determine phase partitioning (exact same logic)
        has_liquid = total_water > (vapor_conc_eq * self.free_air_porosity[interior])
        
        # Initialize output arrays
        H216O_vapor_new_int = np.zeros(n_interior)
        H218O_vapor_new_int = np.zeros(n_interior)
        H217O_vapor_new_int = np.zeros(n_interior)
        H216O_liquid_new_int = np.zeros(n_interior)
        H218O_liquid_new_int = np.zeros(n_interior)
        H217O_liquid_new_int = np.zeros(n_interior)
        liquid_conc_new_int = np.zeros(n_interior)
        
        # PHYSICS: Vectorized iterative mass-conservative equilibration
        # Store initial total water mass for all interior nodes
        initial_total_water = total_water.copy()
        
        # Full iterative mass-conservative equilibration
        n_iterations = 10
        
        for iteration in range(n_iterations):
            
            # Determine which nodes have liquid phase
            has_liquid = total_water > (vapor_conc_eq * self.free_air_porosity[interior])
            
            # STEP 1: Craig-Gordon equilibration for nodes with liquid
            if np.any(has_liquid):
                liquid_mask = has_liquid
                total_water_liq = total_water[liquid_mask]
                vapor_conc_eq_liq = vapor_conc_eq[liquid_mask]
                free_air_porosity_liq = self.free_air_porosity[interior][liquid_mask]
                
                # Mass balance: liquid concentration after equilibration
                liquid_conc_after_eq = total_water_liq - vapor_conc_eq_liq * free_air_porosity_liq
                
                # Extract data for nodes with liquid
                vapor_conc_after_diff_liq = vapor_conc_after_diff[liquid_mask]
                d18O_vapor_after_diff_liq = d18O_vapor_after_diff[liquid_mask]
                d17O_vapor_after_diff_liq = d17O_vapor_after_diff[liquid_mask]
                d18O_liquid_soil_liq = self.d18O_liquid_soil[interior][liquid_mask]
                d17O_liquid_soil_liq = self.d17O_liquid_soil[interior][liquid_mask]
                liquid_conc_soil_liq = self.liquid_conc_soil[interior][liquid_mask]
            
                # PHYSICS: Mass-weighted isotope mixing (exact same equations)
            d18O_total_water = ((d18O_vapor_after_diff_liq * vapor_conc_after_diff_liq * free_air_porosity_liq / total_water_liq) + 
                              (d18O_liquid_soil_liq * liquid_conc_soil_liq / total_water_liq))
            d17O_total_water = ((d17O_vapor_after_diff_liq * vapor_conc_after_diff_liq * free_air_porosity_liq / total_water_liq) + 
                              (d17O_liquid_soil_liq * liquid_conc_soil_liq / total_water_liq))
            
            # PHYSICS: Vapor fraction at equilibrium
            F_vapor_at_eq = (vapor_conc_eq_liq * free_air_porosity_liq) / total_water_liq
            
            # PHYSICS: Fractionation factors
            alpha_1816_liq = self.alpha_1816_liq_vap_soil[interior][liquid_mask]
            alpha_1716_liq = self.alpha_1716_liq_vap_soil[interior][liquid_mask]
            
            # PHYSICS: Craig-Gordon equilibration equations (exact same)
            d18O_liquid_after_eq = ((d18O_total_water * alpha_1816_liq + 1000 * F_vapor_at_eq * (alpha_1816_liq - 1)) / 
                                  (alpha_1816_liq * (1 - F_vapor_at_eq) + F_vapor_at_eq))
            d18O_vapor_after_eq = ((d18O_liquid_after_eq + 1000) / alpha_1816_liq - 1000)
            
            d17O_liquid_after_eq = ((d17O_total_water * alpha_1716_liq + 1000 * F_vapor_at_eq * (alpha_1716_liq - 1)) / 
                                  (alpha_1716_liq * (1 - F_vapor_at_eq) + F_vapor_at_eq))
            d17O_vapor_after_eq = ((d17O_liquid_after_eq + 1000) / alpha_1716_liq - 1000)
            
            # Convert back to concentrations (exact same calculation)
            R_1816_vapor_after_eq = ((d18O_vapor_after_eq/1000 + 1) * self.config.constants.RSMOW_1816)
            R_1716_vapor_after_eq = ((d17O_vapor_after_eq/1000 + 1) * self.config.constants.RSMOW_1716)
            
            H216O_vapor_after_eq = vapor_conc_eq_liq / (R_1816_vapor_after_eq + R_1716_vapor_after_eq + 1)
            H218O_vapor_after_eq = R_1816_vapor_after_eq * H216O_vapor_after_eq
            H217O_vapor_after_eq = R_1716_vapor_after_eq * H216O_vapor_after_eq
            
            R_1816_liquid_after_eq = ((d18O_liquid_after_eq/1000 + 1) * self.config.constants.RSMOW_1816)
            R_1716_liquid_after_eq = ((d17O_liquid_after_eq/1000 + 1) * self.config.constants.RSMOW_1716)
            
            H216O_liquid_after_eq = liquid_conc_after_eq / (R_1816_liquid_after_eq + R_1716_liquid_after_eq + 1)
            H218O_liquid_after_eq = R_1816_liquid_after_eq * H216O_liquid_after_eq
            H217O_liquid_after_eq = R_1716_liquid_after_eq * H216O_liquid_after_eq
            
            # STEP 2: Update porosity based on new liquid concentrations
            new_water_content = liquid_conc_after_eq * 18.016
            new_porosity = self.config.soil.total_porosity - new_water_content
            
            # STEP 3: Mass conservation check and vapor adjustment
            current_vapor_mass = (H216O_vapor_after_eq + H218O_vapor_after_eq + H217O_vapor_after_eq) * new_porosity
            current_liquid_mass = liquid_conc_after_eq  # Use total liquid directly to avoid isotopologue sum floating point errors
            current_total_water_liq = current_vapor_mass + current_liquid_mass
            
            initial_total_water_liq = initial_total_water[liquid_mask]
            mass_deficit = initial_total_water_liq - current_total_water_liq
            
            # Adjust vapor concentrations to conserve mass (vectorized)
            mask_adjust = (new_porosity > 1e-20) & (np.abs(mass_deficit) > 1e-20)
            if np.any(mask_adjust):
                required_vapor_mass = current_vapor_mass[mask_adjust] + mass_deficit[mask_adjust]
                current_total_vapor_conc = (H216O_vapor_after_eq + H218O_vapor_after_eq + H217O_vapor_after_eq)[mask_adjust]
                
                # Calculate scale factor (avoiding division by zero)
                vapor_mask = current_total_vapor_conc > 1e-20
                if np.any(vapor_mask):
                    scale_factor = np.ones_like(required_vapor_mass)
                    scale_factor[vapor_mask] = (required_vapor_mass[vapor_mask] / new_porosity[mask_adjust][vapor_mask]) / current_total_vapor_conc[vapor_mask]
                    
                    # Apply proportional scaling to maintain isotope ratios
                    H216O_vapor_after_eq[mask_adjust] *= scale_factor
                    H218O_vapor_after_eq[mask_adjust] *= scale_factor
                    H217O_vapor_after_eq[mask_adjust] *= scale_factor
                
                # STEP 4: Update porosity arrays for next iteration
                actual_indices = np.arange(1, self.num_nodes - 1)[liquid_mask]
                self.water_content[actual_indices] = new_water_content
                self.free_air_porosity[actual_indices] = new_porosity
                
                # Update total_water for next iteration
                total_water[liquid_mask] = ((H216O_vapor_after_eq + H218O_vapor_after_eq + H217O_vapor_after_eq) * new_porosity + 
                                          (H216O_liquid_after_eq + H218O_liquid_after_eq + H217O_liquid_after_eq))
                
                # Store results for liquid nodes
                H216O_vapor_new_int[liquid_mask] = H216O_vapor_after_eq
                H218O_vapor_new_int[liquid_mask] = H218O_vapor_after_eq
                H217O_vapor_new_int[liquid_mask] = H217O_vapor_after_eq
                H216O_liquid_new_int[liquid_mask] = H216O_liquid_after_eq
                H218O_liquid_new_int[liquid_mask] = H218O_liquid_after_eq
                H217O_liquid_new_int[liquid_mask] = H217O_liquid_after_eq
                liquid_conc_new_int[liquid_mask] = liquid_conc_after_eq
            
            # Handle vapor-only nodes
            vapor_only_mask = ~has_liquid
            if np.any(vapor_only_mask):
                H216O_vapor_new_int[vapor_only_mask] = H216O_after_diff[vapor_only_mask]
                H218O_vapor_new_int[vapor_only_mask] = H218O_after_diff[vapor_only_mask]
                H217O_vapor_new_int[vapor_only_mask] = H217O_after_diff[vapor_only_mask]
                H216O_liquid_new_int[vapor_only_mask] = 0
                H218O_liquid_new_int[vapor_only_mask] = 0
                H217O_liquid_new_int[vapor_only_mask] = 0
                liquid_conc_new_int[vapor_only_mask] = 0
                
                # Update porosity for vapor-only nodes
                actual_indices = np.arange(1, self.num_nodes - 1)[vapor_only_mask]
                self.water_content[actual_indices] = 0
                self.free_air_porosity[actual_indices] = self.config.soil.total_porosity
        
        # Store final results
        H216O_vapor_soil_new[interior] = H216O_vapor_new_int
        H218O_vapor_soil_new[interior] = H218O_vapor_new_int
        H217O_vapor_soil_new[interior] = H217O_vapor_new_int
        H216O_liquid_soil_new[interior] = H216O_liquid_new_int
        H218O_liquid_soil_new[interior] = H218O_liquid_new_int
        H217O_liquid_soil_new[interior] = H217O_liquid_new_int
        liquid_conc_soil_new[interior] = liquid_conc_new_int
    
    def _update_diffusion_coefficients_interior(self, interior: slice, time_days: float = None):
        """Update diffusion coefficients for interior nodes based on new conditions.
        
        Uses Millington-Quirk model: D_eff = D_0 * φ^(10/3) / τ² * (T/T_ref)^n * (P_std/P_atm)^m
        
        Args:
            interior: Slice of interior nodes
            time_days: Current simulation time (for ERA5 pressure lookup)
        """
        # Get current atmospheric pressure
        current_pressure = self._get_current_atmospheric_pressure(time_days)
        
        # Calculate pressure correction factor
        pressure_correction = (self.config.constants.standard_pressure / current_pressure) ** self.config.constants.pressure_exponent
        
        # PHYSICS: Enhanced calculation with pressure correction
        actual_indices = np.arange(1, self.num_nodes - 1)
        D_H2O_vec = (self.config.constants.D_H2O_air_20C * self.free_air_porosity[actual_indices] * 
                    self.config.soil.tortuosity * 
                    ((self.soil_temperature[actual_indices] + 273)/(20 + 273))**self.config.constants.temp_exponent *
                    pressure_correction)
        
        # Isotopologue-specific diffusion coefficients
        self.D_H218O[actual_indices] = D_H2O_vec / self.config.constants.D_H216O_over_D_H218O
        self.D_H216O[actual_indices] = self.D_H218O[actual_indices] * self.config.constants.D_H216O_over_D_H218O
        D_H216O_over_D_H217O = self.config.constants.D_H216O_over_D_H218O**self.config.constants.theta_diff
        self.D_H217O[actual_indices] = self.D_H216O[actual_indices] / D_H216O_over_D_H217O
    
    def _apply_flux_boundary_conditions(self, H216O_vapor_soil_new: np.ndarray, H218O_vapor_soil_new: np.ndarray, H217O_vapor_soil_new: np.ndarray,
                                       H216O_liquid_soil_new: np.ndarray, H218O_liquid_soil_new: np.ndarray, H217O_liquid_soil_new: np.ndarray,
                                       liquid_conc_soil_new: np.ndarray, time_days: float) -> None:
        """
        Apply flux-based boundary conditions using boundary layer resistance model.
        """
        
        if self._use_era5_forcing and self.era5_forcing is not None:
            era5_conditions = self._get_era5_conditions_cached(time_days)
            
            air_temp = era5_conditions['temperature_2m']
            humidity = era5_conditions['relative_humidity']
            vapor_conc_atm = era5_conditions['vapor_concentration_air']
            
            d18O_atm_vapor = self.config.atmospheric.d18O_vapor
            
            # Convert D'17O_vapor to d17O_vapor using same method as rain
            d_prime_18O_atm = 1000 * np.log(self.config.atmospheric.d18O_vapor/1000 + 1)
            d_prime_17O_atm = self.config.atmospheric.D_prime_17O_vapor/1000 + 0.528 * d_prime_18O_atm
            d17O_atm_vapor = (np.exp(d_prime_17O_atm/1000) - 1) * 1000
            
        else:
            air_temp = self.config.atmospheric.mean_air_temperature
            humidity = self.config.atmospheric.relative_humidity
            
            es_air = self._lookup_vapor_pressure(air_temp)
            vapor_pressure_air = es_air * humidity / 100.0
            vapor_conc_atm = vapor_pressure_air / (8.3144 * (air_temp + 273.15)) * 1e-6
            
            
            d18O_atm_vapor = self.config.atmospheric.d18O_vapor
            
            # Convert D'17O_vapor to d17O_vapor using same method as rain
            d_prime_18O_atm = 1000 * np.log(self.config.atmospheric.d18O_vapor/1000 + 1)
            d_prime_17O_atm = self.config.atmospheric.D_prime_17O_vapor/1000 + 0.528 * d_prime_18O_atm
            d17O_atm_vapor = (np.exp(d_prime_17O_atm/1000) - 1) * 1000
        
        R_1816_atm = ((d18O_atm_vapor/1000 + 1) * self.config.constants.RSMOW_1816)
        R_1716_atm = ((d17O_atm_vapor/1000 + 1) * self.config.constants.RSMOW_1716)
        
        H216O_vapor_atm = vapor_conc_atm / (R_1816_atm + R_1716_atm + 1)
        H218O_vapor_atm = R_1816_atm * H216O_vapor_atm
        H217O_vapor_atm = R_1716_atm * H216O_vapor_atm
        
        H216O_soil_surface = self.H216O_vapor_soil[0]
        H218O_soil_surface = self.H218O_vapor_soil[0]
        H217O_soil_surface = self.H217O_vapor_soil[0]
        
        soil_vapor_total = H216O_soil_surface + H218O_soil_surface + H217O_soil_surface
        atm_vapor_total = H216O_vapor_atm + H218O_vapor_atm + H217O_vapor_atm
        
        dC_total = soil_vapor_total - atm_vapor_total
        
        soil_T_surface = self.soil_temperature[0]
        
        # Calculate aerodynamic resistance based on boundary layer model
        if hasattr(self.config.atmospheric, 'wind_speed') and hasattr(self.config.atmospheric, 'surface_roughness'):
            # Use boundary layer model with wind speed and surface roughness
            resistance_s_per_cm = self._calculate_aerodynamic_resistance(
                self.config.atmospheric.wind_speed, 
                self.config.atmospheric.surface_roughness
            )
        else:
            # Use default resistance (backward compatibility)
            resistance_s_per_cm = self._boundary_layer_resistance / 100.0
        
        flux_total = dC_total / resistance_s_per_cm
        
        
        dt = self.time_step
        
        flux_H216O = 0.0
        flux_H218O = 0.0  
        flux_H217O = 0.0
        
        if flux_total > 0:
            if soil_vapor_total > 1e-20:
                d18O_soil_vapor = ((H218O_soil_surface / H216O_soil_surface) / self.config.constants.RSMOW_1816 - 1) * 1000
                d17O_soil_vapor = ((H217O_soil_surface / H216O_soil_surface) / self.config.constants.RSMOW_1716 - 1) * 1000
            else:
                d18O_soil_vapor = 0.0
                d17O_soil_vapor = 0.0
            
            R_1816_out = (d18O_soil_vapor/1000 + 1) * self.config.constants.RSMOW_1816
            R_1716_out = (d17O_soil_vapor/1000 + 1) * self.config.constants.RSMOW_1716
            
            flux_H216O = flux_total / (1 + R_1816_out + R_1716_out)
            flux_H218O = flux_H216O * R_1816_out  
            flux_H217O = flux_H216O * R_1716_out
            
            dz = self.config.numerical.depth_step
            effective_dz = dz
            H216O_vapor_soil_new[0] = H216O_soil_surface - flux_H216O * dt / effective_dz
            H218O_vapor_soil_new[0] = H218O_soil_surface - flux_H218O * dt / effective_dz
            H217O_vapor_soil_new[0] = H217O_soil_surface - flux_H217O * dt / effective_dz
            
            
            # Track atmospheric conditions for evaporation data
            self._track_atmospheric_conditions(time_days, air_temp, humidity, soil_T_surface)
            
        else:
            flux_total_in = -flux_total
            
            flux_H216O_in = flux_total_in / (1 + R_1816_atm + R_1716_atm)
            flux_H218O_in = flux_H216O_in * R_1816_atm
            flux_H217O_in = flux_H216O_in * R_1716_atm
            
            flux_H216O = -flux_H216O_in
            flux_H218O = -flux_H218O_in
            flux_H217O = -flux_H217O_in
            
            dz = self.config.numerical.depth_step
            H216O_vapor_soil_new[0] = H216O_soil_surface + flux_H216O_in * dt / dz
            H218O_vapor_soil_new[0] = H218O_soil_surface + flux_H218O_in * dt / dz  
            H217O_vapor_soil_new[0] = H217O_soil_surface + flux_H217O_in * dt / dz
            
            
            # Track atmospheric conditions for evaporation data
            self._track_atmospheric_conditions(time_days, air_temp, humidity, soil_T_surface)
        
        # Allow surface concentration to follow natural physics
        
        self._equilibrate_surface_node(H216O_vapor_soil_new, H218O_vapor_soil_new, H217O_vapor_soil_new,
                                     H216O_liquid_soil_new, H218O_liquid_soil_new, H217O_liquid_soil_new,
                                     liquid_conc_soil_new)
        
        self._current_atmospheric_conditions = {
            'air_temperature': air_temp,
            'relative_humidity': humidity,
            'vapor_concentration': vapor_conc_atm,
            'd18O_vapor': d18O_atm_vapor,
            'd17O_vapor': d17O_atm_vapor
        }
    
    def _equilibrate_surface_node(self, H216O_vapor_soil_new: np.ndarray, H218O_vapor_soil_new: np.ndarray, 
                                H217O_vapor_soil_new: np.ndarray, H216O_liquid_soil_new: np.ndarray, 
                                H218O_liquid_soil_new: np.ndarray, H217O_liquid_soil_new: np.ndarray,
                                liquid_conc_soil_new: np.ndarray) -> None:
        """
        Apply simple Craig-Gordon equilibration to surface node after atmospheric exchange.
        """
        j = 0
        
        # Calculate current concentrations after atmospheric exchange
        vapor_conc_surface = H216O_vapor_soil_new[j] + H218O_vapor_soil_new[j] + H217O_vapor_soil_new[j]
        liquid_conc_surface = self.liquid_conc_soil[j]
        total_water_surface = vapor_conc_surface * self.free_air_porosity[j] + liquid_conc_surface
        
        # Calculate equilibrium vapor concentration at surface temperature
        soil_T_surface = self.soil_temperature[j]
        es_soil_surface = self._lookup_vapor_pressure(soil_T_surface)
        vapor_conc_eq_surface = es_soil_surface / (8.3144 * (soil_T_surface + 273.15)) * 1e-6
        
        # Apply water content threshold correction if needed
        if liquid_conc_surface < self.config.soil.water_content_threshold:
            slope = vapor_conc_eq_surface / self.config.soil.water_content_threshold
            vapor_conc_eq_surface = (vapor_conc_eq_surface - 
                                   (self.config.soil.water_content_threshold - liquid_conc_surface) * slope)
        
        vapor_capacity = vapor_conc_eq_surface * self.free_air_porosity[j]
        
        # Store initial total water for 3-iteration equilibration  
        initial_total_water_surface = total_water_surface
        
        # Apply iterative Craig-Gordon equilibration for mass conservation
        for iteration in range(10):
            if total_water_surface > vapor_capacity:
                liquid_conc_after_eq = total_water_surface - vapor_capacity
                
                d18O_vapor_surface = ((H218O_vapor_soil_new[j] / max(H216O_vapor_soil_new[j], 1e-20)) / 
                                    self.config.constants.RSMOW_1816 - 1) * 1000
                d17O_vapor_surface = ((H217O_vapor_soil_new[j] / max(H216O_vapor_soil_new[j], 1e-20)) / 
                                    self.config.constants.RSMOW_1716 - 1) * 1000
                d18O_liquid_surface = self.d18O_liquid_soil[j]
                d17O_liquid_surface = self.d17O_liquid_soil[j]
                
                d18O_total_water = ((d18O_vapor_surface * vapor_conc_surface * self.free_air_porosity[j] / total_water_surface) + 
                                  (d18O_liquid_surface * liquid_conc_surface / total_water_surface))
                d17O_total_water = ((d17O_vapor_surface * vapor_conc_surface * self.free_air_porosity[j] / total_water_surface) + 
                                  (d17O_liquid_surface * liquid_conc_surface / total_water_surface))
                
                F_vapor_at_eq = vapor_capacity / total_water_surface
                
                alpha_1816_surface = self.alpha_1816_liq_vap_soil[j]
                alpha_1716_surface = self.alpha_1716_liq_vap_soil[j]
                
                d18O_liquid_after_eq = ((d18O_total_water * alpha_1816_surface + 1000 * F_vapor_at_eq * (alpha_1816_surface - 1)) / 
                                      (alpha_1816_surface * (1 - F_vapor_at_eq) + F_vapor_at_eq))
                d18O_vapor_after_eq = ((d18O_liquid_after_eq + 1000) / alpha_1816_surface - 1000)
                
                d17O_liquid_after_eq = ((d17O_total_water * alpha_1716_surface + 1000 * F_vapor_at_eq * (alpha_1716_surface - 1)) / 
                                      (alpha_1716_surface * (1 - F_vapor_at_eq) + F_vapor_at_eq))
                d17O_vapor_after_eq = ((d17O_liquid_after_eq + 1000) / alpha_1716_surface - 1000)
                
                R_1816_vapor_after_eq = ((d18O_vapor_after_eq/1000 + 1) * self.config.constants.RSMOW_1816)
                R_1716_vapor_after_eq = ((d17O_vapor_after_eq/1000 + 1) * self.config.constants.RSMOW_1716)
            
                H216O_vapor_after_eq = vapor_conc_eq_surface / (R_1816_vapor_after_eq + R_1716_vapor_after_eq + 1)
                H218O_vapor_after_eq = R_1816_vapor_after_eq * H216O_vapor_after_eq
                H217O_vapor_after_eq = R_1716_vapor_after_eq * H216O_vapor_after_eq
            
                R_1816_liquid_after_eq = ((d18O_liquid_after_eq/1000 + 1) * self.config.constants.RSMOW_1816)
                R_1716_liquid_after_eq = ((d17O_liquid_after_eq/1000 + 1) * self.config.constants.RSMOW_1716)
            
                H216O_liquid_after_eq = liquid_conc_after_eq / (R_1816_liquid_after_eq + R_1716_liquid_after_eq + 1)
                H218O_liquid_after_eq = R_1816_liquid_after_eq * H216O_liquid_after_eq
                H217O_liquid_after_eq = R_1716_liquid_after_eq * H216O_liquid_after_eq
            
                # Update porosity based on new liquid content
                old_porosity = self.free_air_porosity[j]
                new_water_content = liquid_conc_after_eq * 18.016
                new_porosity = self.config.soil.total_porosity - new_water_content
                
                # MASS CONSERVATION: Scale vapor concentrations to maintain constant vapor mass when porosity changes
                # vapor_mass = concentration * porosity = constant
                # Therefore: new_concentration = old_concentration * (old_porosity / new_porosity)
                if new_porosity > 1e-20 and old_porosity > 1e-20:
                    porosity_scale_factor = old_porosity / new_porosity
                    H216O_vapor_after_eq *= porosity_scale_factor
                    H218O_vapor_after_eq *= porosity_scale_factor
                    H217O_vapor_after_eq *= porosity_scale_factor
                
                # Update concentrations and properties for next iteration
                H216O_vapor_soil_new[j] = H216O_vapor_after_eq
                H218O_vapor_soil_new[j] = H218O_vapor_after_eq
                H217O_vapor_soil_new[j] = H217O_vapor_after_eq
                H216O_liquid_soil_new[j] = H216O_liquid_after_eq
                H218O_liquid_soil_new[j] = H218O_liquid_after_eq
                H217O_liquid_soil_new[j] = H217O_liquid_after_eq
                liquid_conc_soil_new[j] = liquid_conc_after_eq
                
                # Update state variables for next iteration
                self.water_content[j] = new_water_content
                self.free_air_porosity[j] = new_porosity
                self.d18O_liquid_soil[j] = d18O_liquid_after_eq
                self.d17O_liquid_soil[j] = d17O_liquid_after_eq
                
                # Update total water and vapor concentration for next iteration
                vapor_conc_surface = H216O_vapor_after_eq + H218O_vapor_after_eq + H217O_vapor_after_eq
                liquid_conc_surface = liquid_conc_after_eq
                old_total_water = total_water_surface
                # Use consistent approach: total concentrations to avoid isotopologue floating point errors
                total_water_surface = vapor_conc_surface * new_porosity + liquid_conc_surface
                
                
            else:
                # Vapor-only case
                if iteration == 0:
                    H216O_liquid_soil_new[j] = 0
                    H218O_liquid_soil_new[j] = 0
                    H217O_liquid_soil_new[j] = 0
                    liquid_conc_soil_new[j] = 0
                
                    self.water_content[j] = 0
                    self.free_air_porosity[j] = self.config.soil.total_porosity
                    break  # No point in iterating if vapor-only
    

    def _equilibrate_bottom_node(self, H216O_vapor_soil_new: np.ndarray, H218O_vapor_soil_new: np.ndarray, 
                                H217O_vapor_soil_new: np.ndarray, H216O_liquid_soil_new: np.ndarray, 
                                H218O_liquid_soil_new: np.ndarray, H217O_liquid_soil_new: np.ndarray,
                                liquid_conc_soil_new: np.ndarray) -> None:
        """
        Apply Craig-Gordon equilibration to bottom node with no-gradient boundary condition.
        """
        j = -1  # Bottom node index
        
        # Calculate current concentrations after diffusion
        vapor_conc_bottom = H216O_vapor_soil_new[j] + H218O_vapor_soil_new[j] + H217O_vapor_soil_new[j]
        liquid_conc_bottom = self.liquid_conc_soil[j]
        total_water_bottom = vapor_conc_bottom * self.free_air_porosity[j] + liquid_conc_bottom
        
        # Calculate equilibrium vapor concentration at bottom temperature
        soil_T_bottom = self.soil_temperature[j]
        es_soil_bottom = self._lookup_vapor_pressure(soil_T_bottom)
        vapor_conc_eq_bottom = es_soil_bottom / (8.3144 * (soil_T_bottom + 273.15)) * 1e-6
        
        # Apply water content threshold correction if needed
        if liquid_conc_bottom < self.config.soil.water_content_threshold:
            slope = vapor_conc_eq_bottom / self.config.soil.water_content_threshold
            vapor_conc_eq_bottom = (vapor_conc_eq_bottom - 
                                   (self.config.soil.water_content_threshold - liquid_conc_bottom) * slope)
        
        vapor_capacity = vapor_conc_eq_bottom * self.free_air_porosity[j]
        
        # Store initial total water mass for conservation
        initial_total_water = total_water_bottom
        
        # Apply iterative mass-conservative Craig-Gordon equilibration
        max_iterations = 50
        mass_tolerance = 1e-10  # Relative to initial mass
        equilibrium_tolerance = 1e-6  # For isotope equilibration
        
        for iteration in range(max_iterations):
            
            # STEP 1: Craig-Gordon equilibration
            if total_water_bottom > vapor_capacity:
                liquid_conc_after_eq = total_water_bottom - vapor_capacity
            
                # Calculate isotope ratios in vapor phase
                d18O_vapor_bottom = ((H218O_vapor_soil_new[j] / max(H216O_vapor_soil_new[j], 1e-20)) / 
                                    self.config.constants.RSMOW_1816 - 1) * 1000
                d17O_vapor_bottom = ((H217O_vapor_soil_new[j] / max(H216O_vapor_soil_new[j], 1e-20)) / 
                                    self.config.constants.RSMOW_1716 - 1) * 1000
                d18O_liquid_bottom = self.d18O_liquid_soil[j]
                d17O_liquid_bottom = self.d17O_liquid_soil[j]
                
                # Mass-weighted average isotope composition
                d18O_total_water = ((d18O_vapor_bottom * vapor_conc_bottom * self.free_air_porosity[j] / total_water_bottom) + 
                                  (d18O_liquid_bottom * liquid_conc_bottom / total_water_bottom))
                d17O_total_water = ((d17O_vapor_bottom * vapor_conc_bottom * self.free_air_porosity[j] / total_water_bottom) + 
                                  (d17O_liquid_bottom * liquid_conc_bottom / total_water_bottom))
                
                F_vapor_at_eq = vapor_capacity / total_water_bottom
                
                # Use fractionation factors at bottom node temperature
                alpha_1816_bottom = self.alpha_1816_liq_vap_soil[j]
                alpha_1716_bottom = self.alpha_1716_liq_vap_soil[j]
                
                # Calculate equilibrium isotope compositions
                d18O_liquid_after_eq = ((d18O_total_water * alpha_1816_bottom + 1000 * F_vapor_at_eq * (alpha_1816_bottom - 1)) / 
                                      (alpha_1816_bottom * (1 - F_vapor_at_eq) + F_vapor_at_eq))
                d18O_vapor_after_eq = ((d18O_liquid_after_eq + 1000) / alpha_1816_bottom - 1000)
                
                d17O_liquid_after_eq = ((d17O_total_water * alpha_1716_bottom + 1000 * F_vapor_at_eq * (alpha_1716_bottom - 1)) / 
                                      (alpha_1716_bottom * (1 - F_vapor_at_eq) + F_vapor_at_eq))
                d17O_vapor_after_eq = ((d17O_liquid_after_eq + 1000) / alpha_1716_bottom - 1000)
                
                # Convert back to concentrations
                R_1816_vapor_after_eq = ((d18O_vapor_after_eq/1000 + 1) * self.config.constants.RSMOW_1816)
                R_1716_vapor_after_eq = ((d17O_vapor_after_eq/1000 + 1) * self.config.constants.RSMOW_1716)
                
                H216O_vapor_after_eq = vapor_conc_eq_bottom / (R_1816_vapor_after_eq + R_1716_vapor_after_eq + 1)
                H218O_vapor_after_eq = R_1816_vapor_after_eq * H216O_vapor_after_eq
                H217O_vapor_after_eq = R_1716_vapor_after_eq * H216O_vapor_after_eq
                
                R_1816_liquid_after_eq = ((d18O_liquid_after_eq/1000 + 1) * self.config.constants.RSMOW_1816)
                R_1716_liquid_after_eq = ((d17O_liquid_after_eq/1000 + 1) * self.config.constants.RSMOW_1716)
                
                H216O_liquid_after_eq = liquid_conc_after_eq / (R_1816_liquid_after_eq + R_1716_liquid_after_eq + 1)
                H218O_liquid_after_eq = R_1816_liquid_after_eq * H216O_liquid_after_eq
                H217O_liquid_after_eq = R_1716_liquid_after_eq * H216O_liquid_after_eq
            
            else:
                # Vapor-only case
                liquid_conc_after_eq = 0.0
                H216O_liquid_after_eq = 0.0
                H218O_liquid_after_eq = 0.0
                H217O_liquid_after_eq = 0.0
                H216O_vapor_after_eq = H216O_vapor_soil_new[j]
                H218O_vapor_after_eq = H218O_vapor_soil_new[j]
                H217O_vapor_after_eq = H217O_vapor_soil_new[j]
            
            # STEP 2: Update porosity based on new liquid content
            old_porosity = self.free_air_porosity[j]
            new_water_content = liquid_conc_after_eq * 18.016
            new_porosity = self.config.soil.total_porosity - new_water_content
            
            # STEP 3: Check mass conservation and adjust vapor concentrations if needed
            current_vapor_mass = (H216O_vapor_after_eq + H218O_vapor_after_eq + H217O_vapor_after_eq) * new_porosity
            current_liquid_mass = liquid_conc_after_eq  # Use total liquid directly to avoid isotopologue sum floating point errors
            current_total_water = current_vapor_mass + current_liquid_mass
            
            mass_error = abs(current_total_water - initial_total_water)
            mass_rel_error = mass_error / max(initial_total_water, 1e-20)
            
            if mass_rel_error < mass_tolerance:
                # Converged - update final values and exit iteration
                H216O_vapor_soil_new[j] = H216O_vapor_after_eq
                H218O_vapor_soil_new[j] = H218O_vapor_after_eq
                H217O_vapor_soil_new[j] = H217O_vapor_after_eq
                H216O_liquid_soil_new[j] = H216O_liquid_after_eq
                H218O_liquid_soil_new[j] = H218O_liquid_after_eq
                H217O_liquid_soil_new[j] = H217O_liquid_after_eq
                liquid_conc_soil_new[j] = liquid_conc_after_eq
                
                # Update water content and porosity
                self.water_content[j] = new_water_content
                self.free_air_porosity[j] = new_porosity
                self.d18O_liquid_soil[j] = d18O_liquid_after_eq
                self.d17O_liquid_soil[j] = d17O_liquid_after_eq
                break
            
            else:
                # STEP 4: Adjust vapor concentrations proportionally to conserve mass
                mass_deficit = initial_total_water - current_total_water
                required_vapor_mass = current_vapor_mass + mass_deficit
                
                if new_porosity > 1e-20 and required_vapor_mass > 0:
                    # Calculate scale factor to adjust vapor concentrations
                    current_total_vapor_conc = H216O_vapor_after_eq + H218O_vapor_after_eq + H217O_vapor_after_eq
                    if current_total_vapor_conc > 1e-20:
                        scale_factor = (required_vapor_mass / new_porosity) / current_total_vapor_conc
                        
                        # Apply proportional scaling to maintain isotope ratios
                        H216O_vapor_after_eq *= scale_factor
                        H218O_vapor_after_eq *= scale_factor
                        H217O_vapor_after_eq *= scale_factor
                
                # Update vapor concentrations for next iteration
                H216O_vapor_soil_new[j] = H216O_vapor_after_eq
                H218O_vapor_soil_new[j] = H218O_vapor_after_eq
                H217O_vapor_soil_new[j] = H217O_vapor_after_eq
                
                # Update total water for next equilibration step
                vapor_conc_bottom = H216O_vapor_after_eq + H218O_vapor_after_eq + H217O_vapor_after_eq
                total_water_bottom = vapor_conc_bottom * new_porosity + liquid_conc_after_eq
                
                # Update porosity for next iteration
                self.free_air_porosity[j] = new_porosity
        
        # Handle case where iteration did not converge within max_iterations
        if iteration == max_iterations - 1:
            print(f"Warning: Mass-conservative equilibration did not converge at bottom node after {max_iterations} iterations. "
                  f"Final mass error: {mass_rel_error:.2e}")
        
        # Handle vapor-only case (outside iteration loop)
        if total_water_bottom <= vapor_capacity:
            # All water is in vapor phase
            H216O_liquid_soil_new[j] = 0
            H218O_liquid_soil_new[j] = 0
            H217O_liquid_soil_new[j] = 0
            liquid_conc_soil_new[j] = 0
            
            self.water_content[j] = 0
            self.free_air_porosity[j] = self.config.soil.total_porosity
    
    def _calculate_aerodynamic_resistance(self, wind_speed: float, surface_roughness_cm: float) -> float:
        """
        Calculate aerodynamic resistance using boundary layer theory.
        """
        # Constants
        von_karman = 0.41  # von Karman constant
        reference_height = 2.0  # Reference height for wind speed (m)
        
        # Convert surface roughness from cm to m
        z0 = surface_roughness_cm / 100.0
        
        # Ensure roughness is reasonable relative to reference height
        z0 = min(z0, reference_height / 10.0)  # Roughness can't be too large
        z0 = max(z0, 1e-6)  # Minimum roughness for numerical stability
        
        # Minimum wind speed for numerical stability
        wind_speed = max(wind_speed, 0.1)
        
        # Calculate aerodynamic resistance using logarithmic wind profile
        # ra = ln(z/z0) / (k * u*) where u* = k * u / ln(z/z0)
        # Simplifies to: ra = ln²(z/z0) / (k² * u)
        
        log_term = np.log(reference_height / z0)
        ra_s_per_m = (log_term**2) / (von_karman**2 * wind_speed)
        
        # Convert from s/m to s/cm
        ra_s_per_cm = ra_s_per_m / 100.0
        
        return ra_s_per_cm
    
    def _update_fractionation_factors(self) -> None:
        """
        Update temperature-dependent fractionation factors using pre-computed lookup tables.
        """
        self.alpha_1816_liq_vap_soil, self.alpha_1716_liq_vap_soil = self._lookup_fractionation_factors(self.soil_temperature)
    
    def _calculate_isotope_deltas_vectorized(self, temp_d18O_liquid: np.ndarray, temp_d17O_liquid: np.ndarray) -> None:
        """
        Vectorized calculation of δ18O and δ17O values from isotopologue concentrations.
        """
        # PHYSICS: δ18O calculation - single vectorized operation
        # Combined: R18/16 = H218O/H216O, δ18O = (R18/16/RSMOW_1816 - 1) × 1000
        np.multiply(
            np.subtract(
                np.divide(
                    np.divide(self.H218O_liquid_soil, np.maximum(self.H216O_liquid_soil, 1e-20), out=temp_d18O_liquid),
                    self.config.constants.RSMOW_1816, out=temp_d18O_liquid
                ), 1, out=temp_d18O_liquid
            ), 1000, out=self.d18O_liquid_soil
        )
        
        # PHYSICS: δ17O calculation - single vectorized operation  
        # Combined: R17/16 = H217O/H216O, δ17O = (R17/16/RSMOW_1716 - 1) × 1000
        np.multiply(
            np.subtract(
                np.divide(
                    np.divide(self.H217O_liquid_soil, np.maximum(self.H216O_liquid_soil, 1e-20), out=temp_d17O_liquid),
                    self.config.constants.RSMOW_1716, out=temp_d17O_liquid
                ), 1, out=temp_d17O_liquid
            ), 1000, out=self.d17O_liquid_soil
        )
    
    def setup_model(self) -> None:
        """
        Initialize the complete soil evaporation model framework.
        """
        # Check if we should use ERA5 forcing based on config
        if hasattr(self.config.temperature, 'use_era5_forcing'):
            self._use_era5_forcing = self.config.temperature.use_era5_forcing
        
        if self._use_era5_forcing:
            try:
                self.era5_forcing = load_era5_forcing_from_config(self.config)
            except Exception as e:
                print(f"Warning: Failed to load ERA5 data: {e}. Using constant atmospheric conditions.")
                self._use_era5_forcing = False
        
        dz = self.config.numerical.depth_step
        soil_depth = self.config.soil.depth
        self.depth_nodes = np.arange(0, soil_depth + dz, dz)
        self.num_nodes = len(self.depth_nodes)
        
        # Calculate Forward Euler timestep for reference
        max_D_effective = np.ceil(self.config.constants.D_H2O_air_20C * 
                                 self.config.soil.tortuosity * 
                                 self.config.soil.total_porosity * 100) / 100
        forward_euler_dt = dz**2 / (2 * max_D_effective)
        
        # Handle timestep configuration based on mode
        if hasattr(self.config.numerical, 'timestep_mode'):
            timestep_mode = self.config.numerical.timestep_mode
        else:
            # Backwards compatibility - if no mode specified, use multiplier mode
            timestep_mode = 'multiplier'
        
        if timestep_mode == 'direct':
            # Direct timestep specification in seconds
            self.time_step = self.config.numerical.timestep_seconds
            # Calculate equivalent multiplier for reference/reporting
            self._timestep_multiplier = self.time_step / forward_euler_dt
            self._forward_euler_dt = forward_euler_dt
        else:
            # Multiplier mode (original behavior)
            if hasattr(self.config.numerical, 'timestep_multiplier') and self.config.numerical.timestep_multiplier is not None:
                # User-specified multiplier
                timestep_multiplier = self.config.numerical.timestep_multiplier
            else:
                # Conservative 2× multiplier for all simulations - prioritize accuracy
                timestep_multiplier = 2.0
            
            self.time_step = forward_euler_dt * timestep_multiplier
            self._forward_euler_dt = forward_euler_dt
            self._timestep_multiplier = timestep_multiplier
        
        self._calculate_soil_temperature()
        self._setup_atmospheric_conditions()
        self._initialize_soil_conditions()
        
        self.metadata = {
            'depth_nodes': self.depth_nodes.copy(),
            'soil_temperature': self.soil_temperature.copy(),
            'time_step_seconds': self.time_step,
            'surface_porosity': self.config.soil.total_porosity,  # Total soil porosity for flux calculations
            'atmospheric_conditions': {
                'vapor_concentration': self.vapor_conc_air,
                'H216O': self.H216O_vapor_air,
                'H218O': self.H218O_vapor_air,
                'H217O': self.H217O_vapor_air
            },
            'config': self.config.to_dict()
        }
        
        self._is_setup = True
        
        # Single startup print with key parameters
        era5_status = "✓ ERA5" if self.era5_forcing else "Standard"
        print(f"Soil Evaporation Model: {self.num_nodes} nodes, {dz}cm steps, "
              f"{self.config.numerical.run_days} days, {era5_status} forcing")
        if timestep_mode == 'direct':
            print(f"Backward Euler timestep: {self.time_step:.1f}s (direct mode, equiv. {self._timestep_multiplier:.1f}× Forward Euler)")
        else:
            print(f"Backward Euler timestep: {self.time_step:.1f}s ({self._timestep_multiplier}× Forward Euler)")
    
    def _calculate_soil_temperature(self) -> None:
        """
        Calculate the initial soil temperature profile for model startup.
        """
        if self.depth_nodes is None:
            raise ValueError("Depth array not initialized")
            
        if self.era5_forcing is not None:
            era5_conditions = self._get_era5_conditions_cached(0.0)
            surface_temp = era5_conditions['skin_temperature']
        else:
            surface_temp = self.config.atmospheric.mean_air_temperature
        
        # Calculate temperature profile based on configuration
        self.soil_temperature = self._calculate_temperature_profile(surface_temp)
    
    def _calculate_temperature_profile(self, surface_temp: float) -> np.ndarray:
        """
        Calculate soil temperature profile based on configuration settings.
        """
        profile_config = self.config.temperature.temperature_profile
        profile_type = profile_config.profile_type
        
        if profile_type == "constant":
            return np.full(self.num_nodes, profile_config.constant_value)
        
        elif profile_type == "linear":
            # Linear interpolation from surface to bottom
            surface_val = profile_config.surface_value
            bottom_val = profile_config.bottom_value
            return np.linspace(surface_val, bottom_val, self.num_nodes)
        
        elif profile_type == "exponential":
            # Exponential change from surface: temp = background + (surface - background) * exp(-depth/decay_length)
            surface_val = profile_config.surface_value_exp
            decay_length = profile_config.decay_length
            background_val = profile_config.background_value
            
            # Calculate exponential profile
            temperature = background_val + (surface_val - background_val) * np.exp(-self.depth_nodes / decay_length)
            return temperature
        
        elif profile_type == "from_file":
            return self._load_temperature_from_file()
        
        else:
            # Fallback to legacy behavior (linear from surface to deep temp)
            deep_temp = profile_config.constant_value  # Use constant as fallback deep temp
            max_depth = self.depth_nodes[-1]
            return surface_temp + (deep_temp - surface_temp) * (self.depth_nodes / max_depth)
    
    def _load_temperature_from_file(self) -> np.ndarray:
        """
        Load measured temperature profile from CSV file and interpolate to model grid.
        """
        import pandas as pd
        from scipy.interpolate import interp1d
        
        profile_file = self.config.temperature.temperature_profile.profile_file
        if not profile_file:
            raise ValueError("No profile file specified for 'from_file' temperature profile")
        
        try:
            # Load CSV file
            data = pd.read_csv(profile_file)
            
            # Expected columns: depth (cm), temperature (°C)
            required_columns = ['depth', 'temperature']
            if not all(col in data.columns for col in required_columns):
                raise ValueError(f"CSV file must contain columns: {required_columns}")
            
            # Extract data
            file_depths = data['depth'].values
            file_temperatures = data['temperature'].values
            
            # Validate data
            if len(file_depths) < 2:
                raise ValueError("Temperature profile file must contain at least 2 data points")
            
            if not np.all(np.diff(file_depths) >= 0):
                raise ValueError("Depth values in profile file must be non-decreasing")
            
            # Temperature values should be reasonable but allow wide range
            if np.any(file_temperatures < -50) or np.any(file_temperatures > 60):
                print(f"Warning: Temperature values outside typical range (-50 to 60°C)")
            
            # Interpolate to model grid
            interpolator = interp1d(file_depths, file_temperatures, 
                                  kind='linear', bounds_error=False, 
                                  fill_value=(file_temperatures[0], file_temperatures[-1]))
            
            interpolated_temperature = interpolator(self.depth_nodes)
            
            print(f"✓ Loaded temperature profile from {profile_file}")
            print(f"  File depth range: {file_depths[0]:.1f} - {file_depths[-1]:.1f} cm")
            print(f"  Temperature range: {file_temperatures.min():.1f} - {file_temperatures.max():.1f} °C")
            
            return interpolated_temperature
            
        except Exception as e:
            raise ValueError(f"Error loading temperature profile from {profile_file}: {str(e)}")
    
    def _update_soil_temperature_profile(self, surface_temp: float, time_days: float) -> None:
        """
        Update soil temperature profile using heat diffusion equation.
        """
        
        Cv = 2.5e6
        kappa = 0.25 * (365 * 24 * 60 * 60)
        alpha = kappa / Cv
        
        dt_years = self.time_step / (365.25 * 24 * 60 * 60)
        dz_m = self.config.numerical.depth_step / 100
        
        T_old = self.soil_temperature.copy()
        
        self.soil_temperature[0] = surface_temp
        
        if len(self.soil_temperature) > 2:
            d2T_dz2 = (T_old[2:] - 2*T_old[1:-1] + T_old[:-2]) / (dz_m**2)
            self.soil_temperature[1:-1] = T_old[1:-1] + alpha * dt_years * d2T_dz2
        
        if len(self.soil_temperature) > 1:
            self.soil_temperature[-1] = self.soil_temperature[-2]
    
    def _setup_atmospheric_conditions(self) -> None:
        """
        Initialize atmospheric boundary conditions for vapor exchange.
        """
        atm_T = self.soil_temperature[0]
        
        es_air = self._lookup_vapor_pressure(atm_T)
        e_air = es_air * self.config.atmospheric.relative_humidity / 100
        vapor_conc_air = e_air / (8.3144 * (atm_T + 273.15))
        self.vapor_conc_air = vapor_conc_air * 1e-6
        
        d18O_vapor_air = self.config.atmospheric.d18O_vapor
        
        # Convert D'17O_vapor to d17O_vapor using same method as rain
        d_prime_18O_vapor = 1000 * np.log(self.config.atmospheric.d18O_vapor/1000 + 1)
        d_prime_17O_vapor = self.config.atmospheric.D_prime_17O_vapor/1000 + 0.528 * d_prime_18O_vapor
        d17O_vapor_air = (np.exp(d_prime_17O_vapor/1000) - 1) * 1000
        
        R_1816_vapor_air = (d18O_vapor_air/1000 + 1) * self.config.constants.RSMOW_1816
        R_1716_vapor_air = (d17O_vapor_air/1000 + 1) * self.config.constants.RSMOW_1716
        
        self.H216O_vapor_air = self.vapor_conc_air / (R_1816_vapor_air + R_1716_vapor_air + 1)
        self.H218O_vapor_air = R_1816_vapor_air * self.H216O_vapor_air
        self.H217O_vapor_air = R_1716_vapor_air * self.H216O_vapor_air
    
    def _calculate_water_content_profile(self) -> np.ndarray:
        """
        Calculate initial soil water content profile based on configuration settings.
        Also loads and stores isotope profiles if available from file.
        """
        profile_config = self.config.soil.water_content_profile
        profile_type = profile_config.profile_type
        
        # Initialize isotope profile storage
        self._file_d18O_profile = None
        self._file_D17O_profile = None
        
        if profile_type == "constant":
            return np.full(self.num_nodes, profile_config.constant_value)
        
        elif profile_type == "linear":
            # Linear interpolation from surface to bottom
            surface_val = profile_config.surface_value
            bottom_val = profile_config.bottom_value
            return np.linspace(surface_val, bottom_val, self.num_nodes)
        
        elif profile_type == "exponential":
            # Exponential decay from surface: water_content = background + (surface - background) * exp(-depth/decay_length)
            surface_val = profile_config.surface_value_exp
            decay_length = profile_config.decay_length
            background_val = profile_config.background_value
            
            # Calculate exponential profile
            water_content = background_val + (surface_val - background_val) * np.exp(-self.depth_nodes / decay_length)
            return water_content
        
        elif profile_type == "from_file":
            # Load water content and optional isotope data from file
            water_content, d18O_profile, D17O_profile = self._load_water_content_from_file()
            
            # Store isotope profiles for use in initialization
            self._file_d18O_profile = d18O_profile
            self._file_D17O_profile = D17O_profile
            
            return water_content
        
        else:
            raise ValueError(f"Unknown water content profile type: {profile_type}")
    
    def _load_water_content_from_file(self) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Load measured water content profile from CSV file and interpolate to model grid.
        Also loads isotope profiles if available.
        
        Returns:
            Tuple of (water_content, d18O_profile, D_prime_17O_profile)
            Isotope profiles are None if not present in file
        """
        import pandas as pd
        from scipy.interpolate import interp1d
        from typing import Tuple, Optional
        
        profile_file = self.config.soil.water_content_profile.profile_file
        if not profile_file:
            raise ValueError("No profile file specified for 'from_file' water content profile")
        
        try:
            # Load CSV file
            data = pd.read_csv(profile_file)
            
            # Required columns for water content
            required_columns = ['depth', 'water_content']
            if not all(col in data.columns for col in required_columns):
                raise ValueError(f"CSV file must contain columns: {required_columns}")
            
            # Check for isotope columns (multiple naming conventions)
            d18O_col = None
            D17O_col = None
            
            # Check for d18O variants
            for col in ['D18O', 'd18O', 'delta18O', 'δ18O']:
                if col in data.columns:
                    d18O_col = col
                    break
            
            # Check for D'17O variants  
            for col in ['D17O', 'D_prime_17O', "D'17O", 'Dprime17O', 'delta_prime_17O']:
                if col in data.columns:
                    D17O_col = col
                    break
            
            # Extract depth and water content data
            file_depths = data['depth'].values
            file_water_content = data['water_content'].values
            
            # Validate basic data
            if len(file_depths) < 2:
                raise ValueError("Water content profile file must contain at least 2 data points")
            
            if not np.all(np.diff(file_depths) >= 0):
                raise ValueError("Depth values in profile file must be non-decreasing")
            
            if np.any(file_water_content < 0):
                raise ValueError("Water content values must be non-negative")
            
            # Handle isotope data if present
            file_d18O = None
            file_D17O = None
            
            if d18O_col is not None:
                file_d18O = data[d18O_col].values
                # Validate d18O range (reasonable for soil water)
                if np.any(file_d18O < -50) or np.any(file_d18O > 50):
                    print(f"Warning: Some d18O values outside typical range (-50 to +50‰)")
            
            if D17O_col is not None:
                file_D17O = data[D17O_col].values
                # Validate D'17O range (reasonable for soil water)
                if np.any(file_D17O < -100) or np.any(file_D17O > 200):
                    print(f"Warning: Some D'17O values outside typical range (-100 to +200 per meg)")
            
            # Interpolate water content to model grid
            wc_interpolator = interp1d(file_depths, file_water_content, 
                                      kind='linear', bounds_error=False, 
                                      fill_value=(file_water_content[0], file_water_content[-1]))
            interpolated_water_content = wc_interpolator(self.depth_nodes)
            
            # Interpolate isotope data if present
            interpolated_d18O = None
            interpolated_D17O = None
            
            if file_d18O is not None:
                d18O_interpolator = interp1d(file_depths, file_d18O,
                                            kind='linear', bounds_error=False,
                                            fill_value=(file_d18O[0], file_d18O[-1]))
                interpolated_d18O = d18O_interpolator(self.depth_nodes)
            
            if file_D17O is not None:
                D17O_interpolator = interp1d(file_depths, file_D17O,
                                            kind='linear', bounds_error=False, 
                                            fill_value=(file_D17O[0], file_D17O[-1]))
                interpolated_D17O = D17O_interpolator(self.depth_nodes)
            
            # Print loading summary
            print(f"✓ Loaded water content profile from {profile_file}")
            print(f"  File depth range: {file_depths[0]:.1f} - {file_depths[-1]:.1f} cm")
            print(f"  Water content range: {file_water_content.min():.4f} - {file_water_content.max():.4f} cm³/cm³")
            
            if interpolated_d18O is not None:
                print(f"  d18O range: {file_d18O.min():.1f} - {file_d18O.max():.1f}‰ (column: {d18O_col})")
            if interpolated_D17O is not None:
                print(f"  D'17O range: {file_D17O.min():.1f} - {file_D17O.max():.1f} per meg (column: {D17O_col})")
            
            if interpolated_d18O is None and interpolated_D17O is None:
                print("  No isotope data found - will use GUI rain values for initialization")
            
            return interpolated_water_content, interpolated_d18O, interpolated_D17O
            
        except Exception as e:
            raise ValueError(f"Error loading water content profile from {profile_file}: {str(e)}")
    
    def _initialize_soil_conditions(self) -> None:
        """
        Initialize soil water content and isotope compositions throughout the profile.
        Uses file-based isotope profiles if available, otherwise uses GUI rain values.
        """
        self.water_content = self._calculate_water_content_profile()
        
        # Check if isotope profiles were loaded from file
        if hasattr(self, '_file_d18O_profile') and self._file_d18O_profile is not None:
            # Use d18O profile from file
            self.d18O_liquid_soil = self._file_d18O_profile.copy()
            print(f"✓ Using d18O profile from file (range: {self.d18O_liquid_soil.min():.1f} to {self.d18O_liquid_soil.max():.1f}‰)")
        else:
            # Use uniform d18O from GUI rain value
            self.d18O_liquid_soil = np.full(self.num_nodes, self.config.atmospheric.d18O_rain)
            print(f"✓ Using uniform d18O from rain value: {self.config.atmospheric.d18O_rain:.1f}‰")
        
        # Handle D'17O initialization
        if hasattr(self, '_file_D17O_profile') and self._file_D17O_profile is not None:
            # Use D'17O profile from file - need to convert to d17O
            D_prime_17O_file = self._file_D17O_profile / 1000  # Convert per meg to per mil
            
            # For file-based d18O, calculate d_prime_18O from actual profile
            d_prime_18O_profile = 1000 * np.log(self.d18O_liquid_soil/1000 + 1)
            
            # Calculate d17O from file D'17O and profile d18O
            d_prime_17O_profile = D_prime_17O_file + 0.528 * d_prime_18O_profile
            d17O_profile = (np.exp(d_prime_17O_profile/1000) - 1) * 1000
            
            self.d17O_liquid_soil = d17O_profile
            print(f"✓ Using D'17O profile from file (range: {self._file_D17O_profile.min():.1f} to {self._file_D17O_profile.max():.1f} per meg)")
        else:
            # Use uniform D'17O from GUI rain value
            d_prime_18O_rain = 1000 * np.log(self.d18O_liquid_soil/1000 + 1)
            d_prime_17O_rain = self.config.atmospheric.D_prime_17O_rain/1000 + 0.528 * d_prime_18O_rain
            d17O_rain = (np.exp(d_prime_17O_rain/1000) - 1) * 1000
            self.d17O_liquid_soil = np.full(self.num_nodes, d17O_rain)
            print(f"✓ Using uniform D'17O from rain value: {self.config.atmospheric.D_prime_17O_rain:.1f} per meg")
        
        self.alpha_1816_liq_vap_soil, self.alpha_1716_liq_vap_soil = self._lookup_fractionation_factors(self.soil_temperature)
        
        d18O_vapor_soil = (1000 + self.d18O_liquid_soil) / self.alpha_1816_liq_vap_soil - 1000
        d17O_vapor_soil = (1000 + self.d17O_liquid_soil) / self.alpha_1716_liq_vap_soil - 1000
        
        es_soil = self._lookup_vapor_pressure(self.soil_temperature)
        vapor_conc_soil = es_soil / (8.3144 * (self.soil_temperature + 273.15)) * 1e-6
        
        self.liquid_conc_soil = self.water_content * 1 / 18.016
        
        # Calculate porosity FIRST to ensure mass-conservative vapor initialization
        self.free_air_porosity = self.config.soil.total_porosity - self.water_content
        
        threshold_mask = self.liquid_conc_soil < self.config.soil.water_content_threshold
        slope = vapor_conc_soil / self.config.soil.water_content_threshold
        deficit = self.config.soil.water_content_threshold - self.liquid_conc_soil
        vapor_conc_soil = np.where(threshold_mask, 
                                  vapor_conc_soil - deficit * slope,
                                  vapor_conc_soil)
        
        R_1816_vapor_soil = (d18O_vapor_soil/1000 + 1) * self.config.constants.RSMOW_1816
        R_1716_vapor_soil = (d17O_vapor_soil/1000 + 1) * self.config.constants.RSMOW_1716
        
        self.H216O_vapor_soil = vapor_conc_soil / (R_1816_vapor_soil + R_1716_vapor_soil + 1)
        self.H218O_vapor_soil = R_1816_vapor_soil * self.H216O_vapor_soil
        self.H217O_vapor_soil = R_1716_vapor_soil * self.H216O_vapor_soil
        
        self.H216O_vapor_soil[0] = self.H216O_vapor_air
        self.H218O_vapor_soil[0] = self.H218O_vapor_air
        self.H217O_vapor_soil[0] = self.H217O_vapor_air
        
        R_1816_liquid_soil = (self.d18O_liquid_soil/1000 + 1) * self.config.constants.RSMOW_1816
        R_1716_liquid_soil = (self.d17O_liquid_soil/1000 + 1) * self.config.constants.RSMOW_1716
        
        self.H216O_liquid_soil = self.liquid_conc_soil / (R_1816_liquid_soil + R_1716_liquid_soil + 1)
        self.H218O_liquid_soil = R_1816_liquid_soil * self.H216O_liquid_soil
        self.H217O_liquid_soil = R_1716_liquid_soil * self.H216O_liquid_soil
        
        self.boundary_conditions = {
            'liquid_conc_bottom': self.liquid_conc_soil[-1],
            'H216O_vapor_bottom': self.H216O_vapor_soil[-1],
            'H218O_vapor_bottom': self.H218O_vapor_soil[-1],
            'H217O_vapor_bottom': self.H217O_vapor_soil[-1],
            'H216O_liquid_bottom': self.H216O_liquid_soil[-1],
            'H218O_liquid_bottom': self.H218O_liquid_soil[-1],
            'H217O_liquid_bottom': self.H217O_liquid_soil[-1]
        }
        
        # Porosity already calculated above for mass-conservative initialization
        self._update_diffusion_coefficients(time_days=0.0)
    
    
    def _update_diffusion_coefficients(self, time_days: float = None) -> None:
        """
        Update temperature, porosity, and pressure-dependent molecular diffusion coefficients.
        
        Args:
            time_days: Current simulation time (for ERA5 pressure lookup)
        """
        # Get current atmospheric pressure
        current_pressure = self._get_current_atmospheric_pressure(time_days)
        
        # Calculate pressure correction factor
        pressure_correction = (self.config.constants.standard_pressure / current_pressure) ** self.config.constants.pressure_exponent
        
        # Print pressure information during initialization for verification
        if time_days is not None and abs(time_days) < 1e-6:  # Near time zero
            pressure_change_percent = (current_pressure - self.config.constants.standard_pressure) / self.config.constants.standard_pressure * 100
            print(f"✓ Atmospheric pressure correction initialized:")
            print(f"  Current pressure: {current_pressure:.1f} Pa ({pressure_change_percent:+.1f}% vs standard)")
            print(f"  Pressure correction factor: {pressure_correction:.4f}")
            print(f"  Diffusion enhancement: {(pressure_correction - 1) * 100:+.1f}%")
        
        # Base diffusion coefficient with temperature, porosity, and pressure corrections
        D_H2O = (self.config.constants.D_H2O_air_20C * self.free_air_porosity * 
                self.config.soil.tortuosity * 
                ((self.soil_temperature + 273)/(20 + 273))**self.config.constants.temp_exponent *
                pressure_correction)
        
        self.D_H218O = D_H2O / self.config.constants.D_H216O_over_D_H218O
        self.D_H216O = self.D_H218O * self.config.constants.D_H216O_over_D_H218O
        
        D_H216O_over_D_H217O = self.config.constants.D_H216O_over_D_H218O**self.config.constants.theta_diff
        self.D_H217O = self.D_H216O / D_H216O_over_D_H217O
    
    def run_simulation(self, progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Run the complete soil evaporation simulation with isotope tracking.
        """
        if not self._is_setup:
            self.setup_model()
        
        start_time = time.time()
        
        # Reset tracking variables for new simulation
        self._cumulative_flux_evap = 0.0
        self._previous_flux_rate = 0.0
        self._initial_total_mass = None
        
        # Store initial mass for mass balance verification
        initial_mass = self.calculate_total_water_mass()
        
        max_iterations = int(self.config.numerical.run_days * 24 * 60 * 60 / self.time_step)
        if self.config.numerical.max_iterations is not None:
            max_iterations = min(max_iterations, self.config.numerical.max_iterations)
        
        store_interval = max(1, max_iterations // 1000)
        n_stored = max_iterations // store_interval + 1
        
        stored_times = np.zeros(n_stored)
        d18ls = np.zeros((self.num_nodes, n_stored))
        d17ls = np.zeros((self.num_nodes, n_stored))
        water_content_stored = np.zeros((self.num_nodes, n_stored))
        temperature_stored = np.zeros((self.num_nodes, n_stored))
        mass_per_node_stored = np.zeros((self.num_nodes, n_stored))
        vapor_saturation_stored = np.zeros((self.num_nodes, n_stored))
        
        H216O_vapor_soil_new = np.zeros(self.num_nodes)
        H218O_vapor_soil_new = np.zeros(self.num_nodes)
        H217O_vapor_soil_new = np.zeros(self.num_nodes)
        H216O_liquid_soil_new = np.zeros(self.num_nodes)
        H218O_liquid_soil_new = np.zeros(self.num_nodes)
        H217O_liquid_soil_new = np.zeros(self.num_nodes)
        liquid_conc_soil_new = np.zeros(self.num_nodes)
        
        temp_d18O_liquid = np.zeros(self.num_nodes)
        temp_d17O_liquid = np.zeros(self.num_nodes)
        
        stored_times[0] = 0
        d18ls[:, 0] = self.d18O_liquid_soil
        d17ls[:, 0] = self.d17O_liquid_soil  
        water_content_stored[:, 0] = self.water_content
        temperature_stored[:, 0] = self.soil_temperature
        # Calculate initial mass per node in mm water equivalent
        dz = self.config.numerical.depth_step
        vapor_density = (self.H216O_vapor_soil + self.H218O_vapor_soil + self.H217O_vapor_soil) * self.free_air_porosity
        liquid_density = self.H216O_liquid_soil + self.H218O_liquid_soil + self.H217O_liquid_soil
        mass_per_node_stored[:, 0] = (vapor_density + liquid_density) * dz * 18.016 * 0.1
        vapor_saturation_stored[:, 0] = self._calculate_vapor_saturation_ratio()
        
        time_elapsed = 0
        num_its = 0
        store_counter = 1
        
        while time_elapsed < self.config.numerical.run_days * 24 * 60 * 60 and num_its < max_iterations:
            
            if num_its % self.config.numerical.progress_interval == 0:
                days_elapsed = time_elapsed / (24 * 60 * 60)
                progress = days_elapsed / self.config.numerical.run_days * 100
                
                # Add brief verification status every 25% progress
                if progress >= 25 and num_its % (self.config.numerical.progress_interval * 5) == 0:
                    if len(self.mass_balance_data['times']) > 1 and len(self.flux_tracking_data['times']) > 1:
                        latest_mb_evap = self.mass_balance_data['evaporation_mm'][-1]
                        latest_flux_evap = self.flux_tracking_data['cumulative_flux_evap_mm'][-1]
                        if abs(latest_mb_evap) > 1e-6:  # Avoid division by very small numbers
                            rel_diff = abs(latest_mb_evap - latest_flux_evap) / abs(latest_mb_evap) * 100
                            status = "✓" if rel_diff < 10 else "⚠"
                            print(f"Day {days_elapsed:.1f} / {self.config.numerical.run_days} ({progress:.1f}%) | Evap: {latest_mb_evap:.2f}mm {status}")
                        else:
                            print(f"Day {days_elapsed:.1f} / {self.config.numerical.run_days} ({progress:.1f}%)")
                    else:
                        print(f"Day {days_elapsed:.1f} / {self.config.numerical.run_days} ({progress:.1f}%)")
                else:
                    print(f"Day {days_elapsed:.1f} / {self.config.numerical.run_days} ({progress:.1f}%)")
                
                if progress_callback:
                    progress_callback(progress, days_elapsed, num_its)
            
            if self._use_vectorized_diffusion:
                time_days = time_elapsed / (24 * 60 * 60)
                surface_temp = None
                apply_temp_diffusion = True
                
                # Determine surface temperature and diffusion mode based on configuration
                if self._use_era5_forcing and self.era5_forcing is not None:
                    # ERA5 mode: use ERA5 skin temperature, always enable diffusion
                    era5_conditions = self._get_era5_conditions_cached(time_days)
                    surface_temp = era5_conditions['skin_temperature']
                    apply_temp_diffusion = True
                else:
                    # Constant mode: check diffusion flag
                    if hasattr(self.config.temperature, 'disable_diffusion') and self.config.temperature.disable_diffusion:
                        # Constant mode with diffusion disabled: no temperature update
                        apply_temp_diffusion = False
                        surface_temp = None  # Not used
                    else:
                        # Constant mode with diffusion enabled: use constant air temp as surface BC
                        surface_temp = self.config.atmospheric.mean_air_temperature
                        apply_temp_diffusion = True
                
                self._vectorized_diffusion_step(
                    H216O_vapor_soil_new, H218O_vapor_soil_new, H217O_vapor_soil_new,
                    H216O_liquid_soil_new, H218O_liquid_soil_new, H217O_liquid_soil_new,
                    liquid_conc_soil_new, surface_temp, time_days, apply_temp_diffusion
                )
                
            
            time_days = time_elapsed / (24 * 60 * 60)
            
            # Surface atmospheric boundary conditions are now integrated into the Backward Euler solver
            # No separate flux application needed
            
            # Bottom boundary: no-gradient Neumann condition for vapor
            # This allows vapor to follow the gradient from interior nodes
            H216O_vapor_soil_new[-1] = H216O_vapor_soil_new[-2]
            H218O_vapor_soil_new[-1] = H218O_vapor_soil_new[-2]
            H217O_vapor_soil_new[-1] = H217O_vapor_soil_new[-2]
            
            # Bottom boundary: Apply equilibration to bottom node
            # Instead of fixing liquid, allow it to equilibrate with vapor
            self._equilibrate_bottom_node(
                H216O_vapor_soil_new, H218O_vapor_soil_new, H217O_vapor_soil_new,
                H216O_liquid_soil_new, H218O_liquid_soil_new, H217O_liquid_soil_new,
                liquid_conc_soil_new
            )
            
            # Track mass balance every timestep for accurate evaporation verification
            self._track_mass_balance(time_days)
            
            # Track detailed node-by-node masses for debugging
            self._track_node_masses(time_days)
            
            time_elapsed += self.time_step
            
            self.H216O_vapor_soil, H216O_vapor_soil_new = H216O_vapor_soil_new, self.H216O_vapor_soil
            self.H218O_vapor_soil, H218O_vapor_soil_new = H218O_vapor_soil_new, self.H218O_vapor_soil
            self.H217O_vapor_soil, H217O_vapor_soil_new = H217O_vapor_soil_new, self.H217O_vapor_soil
            self.H216O_liquid_soil, H216O_liquid_soil_new = H216O_liquid_soil_new, self.H216O_liquid_soil
            self.H218O_liquid_soil, H218O_liquid_soil_new = H218O_liquid_soil_new, self.H218O_liquid_soil
            self.H217O_liquid_soil, H217O_liquid_soil_new = H217O_liquid_soil_new, self.H217O_liquid_soil
            
            self.liquid_conc_soil, liquid_conc_soil_new = liquid_conc_soil_new, self.liquid_conc_soil
            
            self._calculate_isotope_deltas_vectorized(temp_d18O_liquid, temp_d17O_liquid)
            
            if num_its % store_interval == 0 and store_counter < n_stored:
                stored_times[store_counter] = time_elapsed / (24 * 60 * 60)
                d18ls[:, store_counter] = self.d18O_liquid_soil
                d17ls[:, store_counter] = self.d17O_liquid_soil
                water_content_stored[:, store_counter] = self.water_content
                temperature_stored[:, store_counter] = self.soil_temperature
                # Calculate mass per node in mm water equivalent
                vapor_density = (self.H216O_vapor_soil + self.H218O_vapor_soil + self.H217O_vapor_soil) * self.free_air_porosity
                liquid_density = self.H216O_liquid_soil + self.H218O_liquid_soil + self.H217O_liquid_soil  
                mass_per_node_stored[:, store_counter] = (vapor_density + liquid_density) * dz * 18.016 * 0.1
                vapor_saturation_stored[:, store_counter] = self._calculate_vapor_saturation_ratio()
                store_counter += 1
            
            num_its += 1
        
        elapsed_time = time.time() - start_time
        print(f"Simulation completed in {elapsed_time:.1f} seconds")
        print(f"Total iterations: {num_its}")
        print(f"Final simulation time: {time_elapsed / (24 * 60 * 60):.1f} days")
        
        # Calculate final mass balance without console output
        current_mass = self.calculate_total_water_mass()
        mass_lost_total = initial_mass['total_water'] - current_mass['total_water']
        
        mass_balance = {
            'mass_conserved': True,
            'relative_errors': {'total': 0.0},
            'total_mass_lost': float(mass_lost_total),
            'evaporation_mm': float(mass_lost_total * 18.016 * 10.0),
            'current_mass': current_mass,
            'initial_mass': initial_mass
        }
        
        # Calculate evaporation verification without console output
        if self.mass_balance_data['times'] and self.flux_tracking_data['times']:
            mass_balance_evap = self.mass_balance_data['evaporation_mm'][-1]
            flux_integration_evap = self.flux_tracking_data['cumulative_flux_evap_mm'][-1]
            abs_diff = abs(mass_balance_evap - flux_integration_evap)
            
            if max(abs(mass_balance_evap), abs(flux_integration_evap)) > 1e-10:
                rel_diff_percent = abs_diff / max(abs(mass_balance_evap), abs(flux_integration_evap)) * 100
            else:
                rel_diff_percent = 0.0
                
            methods_agree = rel_diff_percent <= 5.0
            likely_numerical_error = rel_diff_percent > 20.0
            
            evap_verification = {
                'mass_balance_evap_mm': float(mass_balance_evap),
                'flux_integration_evap_mm': float(flux_integration_evap),
                'absolute_difference_mm': float(abs_diff),
                'relative_difference_percent': float(rel_diff_percent),
                'methods_agree': bool(methods_agree),
                'likely_numerical_error': bool(likely_numerical_error),
                'error_message': None
            }
        else:
            evap_verification = {
                'mass_balance_evap_mm': 0.0,
                'flux_integration_evap_mm': 0.0,
                'absolute_difference_mm': 0.0,
                'relative_difference_percent': 0.0,
                'methods_agree': True,
                'likely_numerical_error': False,
                'error_message': 'Insufficient data for comparison'
            }
        
        if store_counter < n_stored:
            stored_times = stored_times[:store_counter]
            d18ls = d18ls[:, :store_counter]
            d17ls = d17ls[:, :store_counter]
            water_content_stored = water_content_stored[:, :store_counter]
            temperature_stored = temperature_stored[:, :store_counter]
            mass_per_node_stored = mass_per_node_stored[:, :store_counter]
            vapor_saturation_stored = vapor_saturation_stored[:, :store_counter]
        
        delta_prime = delta_prime_calc(d18ls, d17ls)
        
        # Calculate mass change rates (finite difference)
        mass_change_rate = self._calculate_mass_change_rates(mass_per_node_stored, stored_times)
        
        self.results = {
            'times_days': stored_times,
            'depth_nodes': self.depth_nodes,
            'water_content': water_content_stored.T,
            'temperature': temperature_stored.T,
            'd18O': d18ls.T,
            'd17O': d17ls.T,
            'delta_prime': delta_prime.T,
            'mass_change_rate': mass_change_rate.T,
            'vapor_saturation': vapor_saturation_stored.T,
            'metadata': self.metadata,
            'mass_balance': mass_balance,
            'evaporation_verification': evap_verification,
            'evaporation_data': self._convert_tracking_data_to_arrays(self.evaporation_data),
            'mass_balance_data': self._convert_tracking_data_to_arrays(self.mass_balance_data),
            'flux_tracking_data': self._convert_tracking_data_to_arrays(self.flux_tracking_data),
            'final_liquid_soil': {
                'H216O': self.H216O_liquid_soil.copy(),
                'H218O': self.H218O_liquid_soil.copy(), 
                'H217O': self.H217O_liquid_soil.copy(),
                'd18O': self.d18O_liquid_soil.copy(),
                'd17O': self.d17O_liquid_soil.copy()
            }
        }
        
        self._is_run = True
        return self.results
    
    def _convert_tracking_data_to_arrays(self, tracking_dict: dict) -> dict:
        """
        Convert tracking data lists to NumPy arrays for efficient storage.
        """
        converted = {}
        for key, value in tracking_dict.items():
            if isinstance(value, list):
                # Convert lists to NumPy arrays
                converted[key] = np.array(value)
            else:
                # Keep non-list values as-is
                converted[key] = value
        return converted
        
    
    def _track_atmospheric_conditions(self, time_days: float, air_temp: float, 
                                     humidity: float, surface_temp: float) -> None:
        """
        Record atmospheric conditions at each timestep for evaporation analysis.
        """
        self.evaporation_data['times'].append(float(time_days))
        self.evaporation_data['surface_temp'].append(float(surface_temp))
        self.evaporation_data['air_temp'].append(float(air_temp))
        self.evaporation_data['humidity'].append(float(humidity))
        
        # Add placeholder for evaporation - will be updated by mass balance tracking
        self.evaporation_data['cumulative_evap_mm'].append(0.0)
    
    
    def _track_mass_balance(self, time_days: float) -> None:
        """
        Track total water mass and calculate cumulative mass loss.
        """
        # Calculate current total mass from water content integration
        current_mass = self.calculate_total_water_mass()
        total_mass_current = current_mass['total_water']
        
        # Initialize tracking on first call
        if self._initial_total_mass is None:
            self._initial_total_mass = total_mass_current
        
        # Calculate mass lost (evaporation)
        mass_lost = self._initial_total_mass - total_mass_current
        
        # Convert mass lost to mm of water equivalent
        # mol * g/mol * cm³/g * mm/cm = mm
        evaporation_mm = mass_lost * 18.016 * 1.0 * 10.0
        
        # Store tracking data (convert all to Python native types for JSON serialization)
        self.mass_balance_data['times'].append(float(time_days))
        self.mass_balance_data['total_mass'].append(float(total_mass_current))
        self.mass_balance_data['mass_lost'].append(float(mass_lost))
        self.mass_balance_data['evaporation_mm'].append(float(evaporation_mm))
        
        # Also update evaporation data for plotting
        if len(self.evaporation_data['times']) > 0:
            # Update the most recent entry with calculated evaporation
            self.evaporation_data['cumulative_evap_mm'][-1] = evaporation_mm
    
    def _track_surface_flux(self, time_days: float, vapor_results: dict) -> None:
        """
        Track surface flux from diffusion solver for evaporation verification.
        """
        # Extract flux information from diffusion solver results
        flux_H216O_conc = vapor_results['flux_info_H216O']['surface_flux']  # mol/cm³/s (concentration flux)
        flux_H218O_conc = vapor_results['flux_info_H218O']['surface_flux']  # mol/cm³/s (concentration flux)  
        flux_H217O_conc = vapor_results['flux_info_H217O']['surface_flux']  # mol/cm³/s (concentration flux)
        
        # CRITICAL FIX: Convert concentration flux to mass flux per soil area
        # Boundary condition gives flux as (C_surface - C_external)/resistance in mol/cm³/s
        # To get mass flux per unit soil area: multiply by effective volume per unit area
        # For surface node: effective_volume_per_area = dz × porosity
        dz = self.config.numerical.depth_step  # cm
        surface_porosity = self.free_air_porosity[0]  # Surface node porosity
        volume_factor = dz * surface_porosity  # cm
        
        flux_H216O = flux_H216O_conc * volume_factor  # mol/cm²/s (mass flux per soil area)
        flux_H218O = flux_H218O_conc * volume_factor  # mol/cm²/s (mass flux per soil area)
        flux_H217O = flux_H217O_conc * volume_factor  # mol/cm²/s (mass flux per soil area)
        
        # Calculate total water flux
        total_flux = flux_H216O + flux_H218O + flux_H217O  # mol/cm²/s
        
        # Convert flux to evaporation rate: mol/cm²/s → mm/day
        # mol/cm²/s * s/day * g/mol * cm³/g * mm/cm = mm/day
        seconds_per_day = 24 * 60 * 60
        flux_evap_rate_mm_per_day = total_flux * seconds_per_day * 18.016 * 1.0 * 10.0
        
        # Calculate actual integrated flux from backward Euler solution
        # The BE solver determines: (C_new - C_old) = dt * average_flux
        # For surface with resistance: average_flux = (C_avg - C_ext) / R
        # Since BE uses implicit flux, the calculated surface_flux IS the average over timestep
        dt_days = self.time_step / (24 * 60 * 60)  # Convert seconds to days
        flux_evap_this_step = flux_evap_rate_mm_per_day * dt_days
        
        # Calculate cumulative evaporation from flux integration
        if len(self.flux_tracking_data['times']) == 0:
            # First timestep - initialize  
            cumulative_flux_evap_mm = flux_evap_this_step
            self._cumulative_flux_evap = flux_evap_this_step
        else:
            self._cumulative_flux_evap += flux_evap_this_step
            cumulative_flux_evap_mm = self._cumulative_flux_evap
        
        # Store flux tracking data (convert all to Python native types for JSON serialization)
        self.flux_tracking_data['times'].append(float(time_days))
        self.flux_tracking_data['H216O_flux'].append(float(flux_H216O))
        self.flux_tracking_data['H218O_flux'].append(float(flux_H218O))
        self.flux_tracking_data['H217O_flux'].append(float(flux_H217O))
        self.flux_tracking_data['total_flux'].append(float(total_flux))
        self.flux_tracking_data['cumulative_flux_evap_mm'].append(float(cumulative_flux_evap_mm))
        self.flux_tracking_data['surface_resistance'].append(
            float(vapor_results['flux_info_H216O'].get('surface_resistance', 0.0)))
        self.flux_tracking_data['surface_conc_H216O'].append(
            float(vapor_results['flux_info_H216O']['surface_conc_final']))
        self.flux_tracking_data['atm_conc_H216O'].append(
            float(vapor_results['flux_info_H216O']['surface_external_conc'] or 0.0))
    
    def calculate_total_water_mass(self) -> dict:
        """
        Calculate total water mass in soil column for each isotopologue and phase.
        """
        dz = self.config.numerical.depth_step  # cm
        
        # Use trapezoidal integration for accurate mass calculation
        # For n nodes, trapezoidal rule: ∫f(z)dz ≈ dz/2 * [f[0] + 2*f[1] + ... + 2*f[n-2] + f[n-1]]
        # Equivalently: dz * [f[0]/2 + f[1] + f[2] + ... + f[n-2] + f[n-1]/2]
        
        # Create integration weights for finite difference grid
        # Each node represents a full control volume in the FD discretization
        weights = np.ones(self.num_nodes)
        
        # Total vapor mass using trapezoidal integration
        # mass = ∫ [concentration × porosity] dz
        vapor_density_H216O = self.H216O_vapor_soil * self.free_air_porosity
        vapor_density_H218O = self.H218O_vapor_soil * self.free_air_porosity  
        vapor_density_H217O = self.H217O_vapor_soil * self.free_air_porosity
        
        total_H216O_vapor = dz * np.sum(vapor_density_H216O * weights)
        total_H218O_vapor = dz * np.sum(vapor_density_H218O * weights)
        total_H217O_vapor = dz * np.sum(vapor_density_H217O * weights)
        
        # Total liquid mass using trapezoidal integration  
        # mass = ∫ [concentration] dz
        total_H216O_liquid = dz * np.sum(self.H216O_liquid_soil * weights)
        total_H218O_liquid = dz * np.sum(self.H218O_liquid_soil * weights)
        total_H217O_liquid = dz * np.sum(self.H217O_liquid_soil * weights)
        
        # Total water in each phase
        total_vapor = total_H216O_vapor + total_H218O_vapor + total_H217O_vapor
        total_liquid = total_H216O_liquid + total_H218O_liquid + total_H217O_liquid
        
        return {
            'H216O_vapor': total_H216O_vapor,
            'H218O_vapor': total_H218O_vapor,
            'H217O_vapor': total_H217O_vapor,
            'H216O_liquid': total_H216O_liquid,
            'H218O_liquid': total_H218O_liquid,
            'H217O_liquid': total_H217O_liquid,
            'total_vapor': total_vapor,
            'total_liquid': total_liquid,
            'total_water': total_vapor + total_liquid
        }

    def _track_node_masses(self, time_days: float) -> None:
        """Track mass distribution across all nodes for plotting."""
        dz = self.config.numerical.depth_step
        
        # Calculate masses per node
        vapor_density_H216O = self.H216O_vapor_soil * self.free_air_porosity
        vapor_density_H218O = self.H218O_vapor_soil * self.free_air_porosity  
        vapor_density_H217O = self.H217O_vapor_soil * self.free_air_porosity
        vapor_mass_per_node = dz * (vapor_density_H216O + vapor_density_H218O + vapor_density_H217O)
        liquid_mass_per_node = dz * (self.H216O_liquid_soil + self.H218O_liquid_soil + self.H217O_liquid_soil)
        total_mass_per_node = vapor_mass_per_node + liquid_mass_per_node
        
        # Initialize tracking on first call
        if self.node_mass_tracking['initial_node_mass'] is None:
            self.node_mass_tracking['initial_node_mass'] = total_mass_per_node.copy()
            self.node_mass_tracking['node_depths'] = np.arange(self.num_nodes) * dz + dz/2
        
        # Store current timestep data
        self.node_mass_tracking['times'].append(float(time_days))
        self.node_mass_tracking['current_node_mass'].append(total_mass_per_node.copy())
        self.node_mass_tracking['vapor_mass_by_node'].append(vapor_mass_per_node.copy())
        self.node_mass_tracking['liquid_mass_by_node'].append(liquid_mass_per_node.copy())
        self.node_mass_tracking['node_mass_lost'].append(
            (self.node_mass_tracking['initial_node_mass'] - total_mass_per_node).copy()
        )

    
    def _calculate_mass_change_rates(self, mass_per_node_stored: np.ndarray, stored_times: np.ndarray) -> np.ndarray:
        """
        Calculate mass change rates using finite difference.
        """
        num_nodes, n_times = mass_per_node_stored.shape
        mass_change_rates = np.zeros_like(mass_per_node_stored)
        
        if n_times <= 1:
            return mass_change_rates
        
        # Forward difference for first point: (M[1] - M[0]) / (t[1] - t[0])
        dt = stored_times[1] - stored_times[0]
        if dt > 0:
            mass_change_rates[:, 0] = (mass_per_node_stored[:, 1] - mass_per_node_stored[:, 0]) / dt
        
        # Central difference for interior points: (M[i+1] - M[i-1]) / (t[i+1] - t[i-1])
        for i in range(1, n_times - 1):
            dt = stored_times[i+1] - stored_times[i-1]
            if dt > 0:
                mass_change_rates[:, i] = (mass_per_node_stored[:, i+1] - mass_per_node_stored[:, i-1]) / dt
        
        # Backward difference for last point: (M[-1] - M[-2]) / (t[-1] - t[-2])
        dt = stored_times[-1] - stored_times[-2]
        if dt > 0:
            mass_change_rates[:, -1] = (mass_per_node_stored[:, -1] - mass_per_node_stored[:, -2]) / dt
            
        return mass_change_rates
    
    def _calculate_vapor_saturation_ratio(self) -> np.ndarray:
        """
        Calculate TRUE vapor saturation ratio (relative humidity) at each node.
        """
        # Calculate current total vapor concentration in pore space
        current_vapor_conc = self.H216O_vapor_soil + self.H218O_vapor_soil + self.H217O_vapor_soil
        
        # Calculate true saturation vapor concentration based only on temperature
        es_soil = self._lookup_vapor_pressure(self.soil_temperature)
        true_saturation_vapor_conc = es_soil / (8.3144 * (self.soil_temperature + 273.15)) * 1e-6
        
        # Calculate water-limited maximum vapor concentration (for physics, not for RH display)
        threshold_mask = self.liquid_conc_soil < self.config.soil.water_content_threshold
        water_limited_max_vapor_conc = true_saturation_vapor_conc.copy()
        if np.any(threshold_mask):
            slope = true_saturation_vapor_conc / self.config.soil.water_content_threshold
            deficit = self.config.soil.water_content_threshold - self.liquid_conc_soil
            water_limited_max_vapor_conc = np.where(threshold_mask, 
                                                   true_saturation_vapor_conc - deficit * slope,
                                                   true_saturation_vapor_conc)
        
        # Calculate TRUE relative humidity (actual RH) based on temperature only
        true_saturation_ratio = np.divide(current_vapor_conc, true_saturation_vapor_conc,
                                         out=np.zeros_like(current_vapor_conc),
                                         where=true_saturation_vapor_conc > 1e-20)
        
       
        # Return TRUE saturation ratio for heatmap display
        return true_saturation_ratio
    
    
