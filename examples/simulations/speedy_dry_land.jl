using Terrarium

using ArgParse
using CUDA
using Dates
using Rasters, NCDatasets
using Statistics

using CairoMakie, GeoMakie

import RingGrids
import SpeedyWeather as Speedy

include(joinpath(@__DIR__, "speedy_land_animation.jl"))

# Command-line options, only parsed when the script is run directly (e.g. `--days 10`);
# otherwise (e.g. when it is `include`d) the defaults are used.
settings = ArgParseSettings()
@add_arg_table! settings begin
    "--days"
    help = "length of the simulation in days"
    arg_type = Int
    default = 30
    "--snapshot-interval"
    help = "simulated time between animation frames in minutes; must divide one day"
    arg_type = Int
    default = 60
    "--spinup-days"
    help = "number of days at the start of the simulation left out of the animation"
    arg_type = Int
    default = 1
    "--framerate"
    help = "frames per second of the animation"
    arg_type = Int
    default = 24
end
run_as_script = abspath(PROGRAM_FILE) == @__FILE__
cli_args = run_as_script ? ARGS : String[]
options = parse_args(cli_args, settings)
snapshot_interval = Minute(options["snapshot-interval"])
@assert Day(1) % snapshot_interval == Minute(0) "The snapshot interval must divide one day"

# Choose architecture based on available hardware
arch = CUDA.functional() ? GPU() : CPU()

# Build the SpeedyWeather ring + spectral grid
ring_grid = RingGrids.FullGaussianGrid(24)
spectral_grid = Speedy.SpectralGrid(ring_grid)

# Build the Terrarium soil model on the matching ring grid
Nz = 30
Δz_min = 0.05  # large surface layer keeps the coupling stable
grid = ColumnRingGrid(Terrarium.CPU(), Float32, ExponentialSpacing(; N = Nz, Δz_min), ring_grid)
soil_initializer = SoilInitializer(eltype(grid))

# Soil model with a prescribed surface-temperature boundary condition driven
# by SpeedyWeather's near-surface air temperature. The `air_temperature` input
# declared here is overwritten by the coupling at every time step.
soil = SoilEnergyWaterCarbon(eltype(grid); hydrology = SoilHydrology(eltype(grid), NoFlow()))
soil_model = SoilModel(grid; soil, initializer = soil_initializer, timestepper = ForwardEuler(eltype(grid)))
air_temperature_field = Field(grid, Terrarium.Surface(XY()))
Tair_input = InputSource(grid, air_temperature_field; name = :air_temperature)
bcs = PrescribedSurfaceTemperature(:air_temperature)

# Wrap the Terrarium model as a SpeedyWeather land component
land = Speedy.LandModel(
    spectral_grid, soil_model;
    inputs = InputSources(Tair_input),
    boundary_conditions = bcs,
    Δt = 300.0,
)

# Build the coupled PrimitiveDryModel
land_sea_mask = Speedy.RockyPlanetMask(land.spectral_grid)
output = Speedy.NetCDFOutput(land.spectral_grid, Speedy.PrimitiveDryModel; nlayers_soil = land.geometry.nlayers, path = "outputs/")
time_stepping = Speedy.Leapfrog(land.spectral_grid, Δt_at_T32 = Minute(15))
primitive_dry_coupled = Speedy.PrimitiveDryModel(
    land.spectral_grid;
    land,
    land_sea_mask,
    time_stepping,
    output,
)
Speedy.add!(primitive_dry_coupled, Speedy.OutputVariables.SoilTemperature())

# Record the surface air temperature and the top-layer soil temperature for the animation
sample_temperatures(vars, model) = (;
    air_temperature = Array(vars.parameterizations.surface_air_temperature.data),
    soil_temperature = Array(interior(vars.prognostic.land.terrarium.state.temperature)[:, 1, end]),
)
recorder = SnapshotRecorder(sample_temperatures; interval = snapshot_interval)
Speedy.add!(primitive_dry_coupled, :snapshots => recorder)

# Run the coupled simulation
sim_coupled = Speedy.initialize!(primitive_dry_coupled)
period = Day(options["days"])
@info "Running simulation for $period"
@time Speedy.run!(sim_coupled, period = period, output = true)

# The Terrarium state lives inside SpeedyWeather's Variables tree
land_state = sim_coupled.variables.prognostic.land.terrarium.state

# Land variables
# Soil temperature in the 5th layer from top (~0.54 m)
Tsoil_fig = heatmap(
    RingGrids.Field(interior(land_state.temperature)[:, 1, end - 4], grid),
    title = "", size = (800, 400),
)

# Atmosphere variables (grid temperature and pressure carry a trailing leapfrog time dimension)
Tair_fig = heatmap(
    sim_coupled.variables.grid.temperature[:, 8, 1] .- 273.15,
    title = "Air temperature", size = (800, 400),
)
pres_fig = heatmap(
    exp.(sim_coupled.variables.grid.pressure[:, 1]),
    title = "Surface pressure", size = (800, 400),
)
srad_fig = heatmap(
    sim_coupled.variables.parameterizations.surface_shortwave_down,
    title = "Surface shortwave down", size = (800, 400),
)

# Soil temperature and liquid fraction profiles at one mid-latitude point
T = interior(land_state.temperature)[2000, 1, :]
f = interior(land_state.liquid_water_fraction)[2000, 1, :]
zs = znodes(land_state.temperature)
Makie.scatterlines(T[(end - 15):end], zs[(end - 15):end])
Makie.scatterlines(f, zs)

# Animate the deviation of the surface air and top-layer soil temperatures from their centered daily
# means. This is a dry rocky planet (land everywhere); the coastlines are only for orientation.
snapshots_per_day = Day(1) ÷ snapshot_interval
air_anomaly, valid = centered_daily_anomaly(snapshot_matrix(recorder, :air_temperature), snapshots_per_day)
soil_anomaly, _ = centered_daily_anomaly(snapshot_matrix(recorder, :soil_temperature), snapshots_per_day)
times = recorder.times[valid]
frames = findall(>=(first(recorder.times) + Day(options["spinup-days"])), times)
lon, lat, air_values = to_lonlat(air_anomaly[:, frames], ring_grid)
_, _, soil_values = land_to_lonlat(soil_anomaly[:, frames], grid)
anomaly = "deviation from daily mean"
panels = reshape(
    [
        (title = "Surface air temperature, $anomaly (K)", values = air_values, colormap = Reverse(:RdBu), label = "K"),
        (title = "Soil temperature, top layer, $anomaly (K)", values = soil_values, colormap = Reverse(:RdBu), label = "K"),
    ], 2, 1
)
plots_dir = mkpath("plots")
animate_panels(joinpath(plots_dir, "speedy_dry_land_temperature.mp4"), lon, lat, times[frames], panels; framerate = options["framerate"])
