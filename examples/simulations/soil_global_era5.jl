using Terrarium

using CUDA
using Rasters, NCDatasets
using Rasters: Ti
using Statistics

using CairoMakie, GeoMakie

import RingGrids
import SpeedyWeather

# run on GPU if available
arch = CUDA.functional() ? GPU() : CPU()
NF = Float32

# Load land-sea mask at native ~0.1° resolution and interpolate it to ~1° (72 Gaussian rings)
ring_grid = on_architecture(arch, RingGrids.FullGaussianGrid(72))
land_sea_frac_native = RingGrids.Field(arch, ERA5LandInvariants(), "lsm"; NF)
land_sea_frac_N72 = RingGrids.interpolate(ring_grid, land_sea_frac_native)
heatmap(land_sea_frac_N72)

# Set up grids
land_mask = land_sea_frac_N72 .> 0.5 # select only grid points with > 50% land
Nz = 30 # number of soil layers
grid = ColumnRingGrid(arch, NF, ExponentialSpacing(N = Nz), land_mask)

# Load ERA-5 2 meter air temperature at ~1° resolution (K -> °C). The asset holds a full year of
# hourly data and is loaded lazily, so we read only the first 11 days needed for the simulation below.
constants = ThermodynamicConstants(NF)
t2m = read(Terrarium.load_asset(ERA5LandForcings(), "t2m"; NF)[Ti(1:(11 * 24))])
Tair = Terrarium.kelvin_to_celsius.(constants, t2m)

# Construct input sources: the time-varying air temperature for the upper boundary condition and its
# mean over the loaded period as the surface temperature of the initial (quasi-steady-state) temperature profile
reftime = first(dims(Tair, Ti))
Tair_forcing = InputSource(grid, Tair; name = :Tair, units = u"°C", reftime)
Tair_mean = RingGrids.Field(Array(reshape(mean(Tair; dims = Ti), :)), Terrarium.native_grid(ERA5LandForcings()))
Tair_mean_on_grid = RingGrids.interpolate(on_architecture(CPU(), grid.rings), Tair_mean)
T₀_source = InputSource(grid, Tair_mean_on_grid; name = :initial_surface_temperature, domain = Terrarium.Ground(), units = u"°C")
inputs = InputSources(T₀_source, Tair_forcing)

energy_initializer = QuasiThermalSteadyState(NF; Qgeo = NF(0.05))
initializer = SoilInitializer(NF; energy = energy_initializer, hydrology = DefaultInitializer(NF))
soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, NoFlow()))
model = SoilModel(grid; soil, initializer, timestepper = ForwardEuler(NF))
boundary_conditions = PrescribedSurfaceTemperature(:Tair)
integrator = initialize(model; inputs, boundary_conditions)
@time timestep!(integrator)
@time run!(integrator, period = Day(10), Δt = 120.0)

# plot heatmap of soil temperature at the surface
heatmap(RingGrids.Field(integrator.state.temperature, grid)[:, end])
