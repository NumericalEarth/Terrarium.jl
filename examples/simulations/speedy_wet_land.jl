using Terrarium

using ArgParse
using CUDA
using Dates
using NumericalEarth
using NumericalEarth.DataWrangling
using NumericalEarth.DataWrangling.SoilGrids
using Oceananigans.Units: day
using Oceananigans.OutputReaders: Cyclical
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
    "--start-date"
    help = "start date of the simulation (yyyy-mm-dd)"
    default = "2024-05-01"
    "--arch"
    help = "architecture to run on: cpu or gpu (default: gpu if CUDA is functional, otherwise cpu)"
    range_tester = in(("cpu", "gpu"))
    "--truncation"
    help = "spectral truncation of the atmosphere (default: 128 on the GPU, 32 on the CPU)"
    arg_type = Int
    "--days"
    help = "length of the simulation in days"
    arg_type = Int
    default = 60
    "--snapshot-interval"
    help = "simulated time between animation frames in minutes; must divide one day"
    arg_type = Int
    default = 60
    "--spinup-days"
    help = "number of days at the start of the simulation left out of the animation as spin-up"
    arg_type = Int
    default = 30
    "--framerate"
    help = "frames per second of the animation"
    arg_type = Int
    default = 18
end
run_as_script = abspath(PROGRAM_FILE) == @__FILE__
cli_args = run_as_script ? ARGS : String[]
options = parse_args(cli_args, settings)
initial_date = DateTime(options["start-date"])
snapshot_interval = Minute(options["snapshot-interval"])
@assert Day(1) % snapshot_interval == Minute(0) "The snapshot interval must divide one day"

# Choose the architecture from the command line, or based on available hardware, and the spectral
# truncation of the atmosphere from the command line, or based on the architecture
arch_name = something(options["arch"], CUDA.functional() ? "gpu" : "cpu")
arch_name == "gpu" && !CUDA.functional() && error("--arch gpu was requested, but CUDA is not functional")
arch = arch_name == "gpu" ? GPU() : CPU()
truncation = something(options["truncation"], arch isa GPU ? 128 : 32)
@info "Running on $arch at T$truncation"

# Build the SpeedyWeather ring + spectral grid
speedy_arch = RingGrids.Architectures.architecture(arch)
spectral_grid = Speedy.SpectralGrid(; truncation, architecture = speedy_arch)
ring_grid = spectral_grid.grid

# Here we declare some plotting helpers that ensure all Fields/arrays are transferred to CPU before attempting to plot:
plot_land_field(field, z_idx = 1; kwargs...) = heatmap(RingGrids.Field(CPU(), interior(field)[:, 1, z_idx], land_grid); kwargs...)
plot_speedy_field(field; kwargs...) = heatmap(on_architecture(CPU(), field); kwargs...)

lai_asset = ERA5LandDailyLeafAreaIndex(Terrarium.N72)
lai_highveg = Terrarium.load_asset(lai_asset, "lai_hv"; NF = Float32, fill_value = 0.0f0)
# all days of the year as layers, (grid point, day of year), interpolated onto the ring grid in a single batched call
lai_highveg_data = Float32.(Array(lai_highveg)) # convert explicitly: materializing a lazily loaded raster can give an `Array{Any}`
lai_highveg_data = reshape(lai_highveg_data, size(lai_highveg_data, 1) * size(lai_highveg_data, 2), :)
lai_highveg_native = RingGrids.Field(lai_highveg_data, Terrarium.native_grid(lai_asset))
lai_highveg_daily = RingGrids.interpolate(ring_grid, on_architecture(arch, lai_highveg_native))

# Build the Terrarium land model on the matching ring grid with appropriate land-sea mask
Nz = 30
land_sea_mask = Speedy.EarthLandSeaMask(spectral_grid)
Speedy.load_mask!(land_sea_mask)
Makie.heatmap(on_architecture(CPU(), land_sea_mask.land_fraction))
land_grid = ColumnRingGrid(arch, Float32, ExponentialSpacing(; N = Nz), land_sea_mask.land_fraction .> 0)
porosity = SoilPorositySURFEX(eltype(land_grid))
strat = SoilGridsStratigraphy(eltype(land_grid); porosity)
# Brooks–Corey retention curve with λ = 0.2 and an air-entry suction of 1 cm: with the sandy loam default
# (air-entry suction 21.8 cm), the very dry cells of the soil moisture climatology used for the initial
# conditions below reach matric potentials that make the first implicit steps of the Richards equation diverge
hydraulic_properties = SoilHydraulicsSURFEX(eltype(land_grid); swrc = BrooksCorey(λ = 0.2, ψₛ = 0.01u"m"))
hydrology = SoilHydrology(eltype(land_grid), RichardsEq(); hydraulic_properties)
soil = SoilEnergyWaterCarbon(eltype(land_grid); strat, hydrology)
vegetation = PrescribedVegetation(eltype(land_grid))
surface_energy_balance = SurfaceEnergyBalance(eltype(land_grid); albedo = DiagnosticAlbedo(eltype(land_grid)))

# The initial soil temperature profiles are linear in depth via [`QuasiThermalSteadyState`](@ref), with the
# surface temperature taken from SpeedyWeather's monthly land surface temperature climatology. We load it
# directly from the SpeedyWeather assets, regrid it onto our ring grid, and average over the twelve months
# to obtain the mean annual surface temperature in °C.
lst_climatology = RingGrids.get_asset(
    "data/boundary_conditions/land_surface_temperature.nc";
    from_assets = true,
    name = "lst",
    ArrayType = RingGrids.FullGaussianField,
    FileFormat = NCDataset,
    output_grid = on_architecture(CPU(), ring_grid),
)
mean_lst = RingGrids.Field(on_architecture(CPU(), ring_grid))
mean_lst.data .= vec(mean(lst_climatology.data, dims = 2)) .- 273.15f0 # K to °C

# The climatology is undefined over the ocean, so some coastal land columns of our grid may not have a value
# after regridding. For these, we fall back to a simple latitude-dependent climatology given by
# [`LatitudinalClimatology`](@ref).
_, ring_lat = RingGrids.get_lonlats(on_architecture(CPU(), ring_grid)) # in radians
fallback = LatitudinalClimatology(Float32)
missing_lst = .!isfinite.(mean_lst.data)
mean_lst.data[missing_lst] .= fallback.(rad2deg.(ring_lat[missing_lst]))
plot_speedy_field(mean_lst)

# The initializer declares its surface temperature as the input variable `initial_surface_temperature`,
# so we supply the regridded climatology as an [`InputSource`](@ref) with that name below. This keeps the
# data with the inputs rather than in the (grid-agnostic) model.
T₀_source = InputSource(land_grid, mean_lst; name = :initial_surface_temperature, domain = Terrarium.Ground(), units = u"°C")
energy_initializer = QuasiThermalSteadyState(Float32; Qgeo = 0.05f0)

# Initial soil moisture above the water table is given by the mean annual volumetric water content (m³/m³) of the
# root-zone layer of SpeedyWeather's monthly soil moisture climatology, which is converted to saturation using the
# porosity of each soil layer; the soil below the water table (5 m depth by default) is fully saturated.
swl_climatology = RingGrids.get_asset(
    "data/boundary_conditions/soil_moisture.nc";
    from_assets = true,
    name = "swl2",
    ArrayType = RingGrids.FullGaussianField,
    FileFormat = NCDataset,
    output_grid = on_architecture(CPU(), ring_grid),
)
mean_vwc = RingGrids.Field(on_architecture(CPU(), ring_grid))
mean_vwc.data .= vec(mean(swl_climatology.data, dims = 2))

# As for the temperature, the climatology is undefined for some coastal columns, for which we fall back to the
# global median water content.
missing_vwc = .!isfinite.(mean_vwc.data)
mean_vwc.data[missing_vwc] .= median(filter(isfinite, mean_vwc.data))
plot_speedy_field(mean_vwc)

vwc_source = InputSource(land_grid, mean_vwc; name = :vadose_zone_saturation, domain = Terrarium.Ground())
hydrology_initializer = SaturationWaterTable(Float32; vadose_zone_saturation = VolumetricWaterContent(0.25f0))
initializer = SoilInitializer(eltype(land_grid); energy = energy_initializer, hydrology = hydrology_initializer)
terrarium_model = Terrarium.LandModel(land_grid; vegetation, soil, surface_energy_balance, initializer)

# Prepare the input sources: first the SoilGrids data, then the LAI data for prescribed vegetation.
# The LAI is a day-of-year climatology, so we repeat it cyclically, with times counted from January 1st of the start year.
soilgrids_inputs = InputSources(SoilGrids2(grid_type = SoilGrids.Clenshaw10km), land_grid)
lai_highveg_fts = FieldTimeSeries(lai_highveg_daily, land_grid, 0.0:1day:365day; time_indexing = Cyclical())
lai_inputs = InputSource(lai_highveg_fts, name = :leaf_area_index, reftime = DateTime(year(initial_date)); domain = Terrarium.Canopy())
inputs = InputSources(T₀_source, vwc_source, lai_inputs, soilgrids_inputs.sources...) # combine input sources

# The ice sheets (Antarctica and Greenland) are represented as a deep, permanent snowpack. SpeedyWeather's
# snow-free surface albedo climatology assigns a constant albedo of 0.48 to land ice, well above that of any
# ice-free land (the Sahara reaches about 0.38), which gives the ice sheet mask. Everywhere else, the snow
# cover starts from zero.
albedo_climatology = RingGrids.get_asset(
    "data/boundary_conditions/albedo.nc";
    from_assets = true,
    name = "alb",
    ArrayType = RingGrids.FullGaussianField,
    FileFormat = NCDataset,
    output_grid = on_architecture(CPU(), ring_grid),
)
ice_sheet_snow_water_equivalent = 0.5f0 # (m)
initial_snow_water_equivalent = RingGrids.Field(on_architecture(CPU(), ring_grid))
is_ice_sheet = (on_architecture(CPU(), land_sea_mask.land_fraction).data .> 0.5) .& (albedo_climatology.data .>= 0.45f0)
initial_snow_water_equivalent.data .= ice_sheet_snow_water_equivalent .* is_ice_sheet
initializers = (snow_water_equivalent = Field(initial_snow_water_equivalent, land_grid),)

# Atmospheric time stepping. SpeedyWeather advances the land model over each atmospheric time step in the
# fewest equal sub-steps that are no longer than an optional land time step `Δt`. Without one, as here, the
# land takes exactly one step per atmospheric step, so both always use the same time step.
# SpeedyWeather scales `Δt_at_T32` linearly with the truncation and then adjusts it so that it divides the output
# interval, which can give time steps (and `Leapfrog` half steps at the start) of fractional seconds. These currently
# break the time lookup of Terrarium input time series (`convert_dt` from `Millisecond` to `Second`), so we choose the
# longest time step no longer than 15 min at T32, scaled to the truncation, that is an even number of seconds, divides
# the output interval, and corresponds to a whole number of seconds at T32, which SpeedyWeather then keeps exactly.
# This workaround can be dropped once `convert_dt` handles fractional seconds.
function whole_second_Δt_at_T32(truncation, output_interval; Δt_at_T32 = Minute(15))
    interval = Dates.value(Second(output_interval))
    Δt_max = Dates.value(Second(Δt_at_T32)) * 32 / truncation
    candidates = [Δt for Δt in 2:2:interval if interval % Δt == 0 && Δt <= Δt_max && Δt * truncation % 32 == 0]
    isempty(candidates) && error("No whole-second time step found for T$truncation and an output interval of $output_interval")
    return Second(maximum(candidates) * truncation ÷ 32)
end
output_interval = Hour(4)
time_stepping = Speedy.Leapfrog(spectral_grid, Δt_at_T32 = whole_second_Δt_at_T32(truncation, output_interval))

# Wrap the Terrarium model as a SpeedyWeather land component
land = Speedy.LandModel(
    spectral_grid,
    terrarium_model;
    inputs,
    initializers,
)

# Build the coupled PrimitiveWetModel
surface_heat_flux = Speedy.SurfaceHeatFlux(land.spectral_grid, land = Speedy.PrescribedLandHeatFlux())
surface_humidity_flux = Speedy.SurfaceHumidityFlux(land.spectral_grid, land = Speedy.PrescribedLandHumidityFlux())
albedo = Speedy.OceanLandAlbedo(land.spectral_grid, land = Speedy.PrescribedAlbedo(land.spectral_grid))
output = Speedy.NetCDFOutput(land.spectral_grid, Speedy.PrimitiveDryModel; interval = output_interval, nlayers_soil = land.geometry.nlayers, path = "outputs/")
# SpeedyWeather uses a matrix-based spectral transform at low resolution on GPU, whose precomputation can take
# a long time; the FFT-based `SpectralTransform` avoids it.
spectral_transform = Speedy.SpectralTransform(land.spectral_grid)
primitive_wet_coupled = Speedy.PrimitiveWetModel(
    land.spectral_grid;
    spectral_transform,
    land,
    surface_heat_flux,
    surface_humidity_flux,
    albedo,
    land_sea_mask,
    time_stepping,
    output,
)
Speedy.add!(
    primitive_wet_coupled,
    Speedy.OutputVariables.SoilTemperature(),
    Speedy.OutputVariables.SnowDepth(),
    Speedy.OutputVariables.Precipitation()...,
    Speedy.OutputVariables.SurfaceSensibleHeatFlux(),
    Speedy.OutputVariables.SurfaceHumidityFlux(),
    Speedy.OutputVariables.Albedo(),
    Speedy.OutputVariables.Terrarium(terrarium_model, :evaporation_ground),
    Speedy.OutputVariables.Terrarium(terrarium_model, :evaporation_canopy),
    Speedy.OutputVariables.Terrarium(terrarium_model, :transpiration),
    Speedy.OutputVariables.Terrarium(terrarium_model, :sublimation),
    Speedy.OutputVariables.Terrarium(terrarium_model, :gross_primary_production),
)

# Record the surface air temperature, the specific humidity in the lowest atmospheric layer, the top-layer
# soil temperature, and the latent heat flux for the animation
function sample_surface(vars, model)
    land_state = vars.prognostic.land.terrarium.state
    return (;
        air_temperature = Array(vars.parameterizations.surface_air_temperature.data),
        humidity = Array(vars.grid.humidity.data[:, end, 1]),
        soil_temperature = Array(interior(land_state.temperature)[:, 1, end]),
        latent_heat_flux = Array(interior(land_state.latent_heat_flux)[:, 1, 1]),
    )
end
recorder = SnapshotRecorder(sample_surface; interval = snapshot_interval)
Speedy.add!(primitive_wet_coupled, :snapshots => recorder)

# Initialize the coupled simulation
@info "Initializing coupled simulation"
sim_coupled = @time Speedy.initialize!(primitive_wet_coupled; time = initial_date)
@info "Atmosphere and land time step: $(primitive_wet_coupled.time_stepping.Δt_millisec)"

# The Terrarium state lives inside SpeedyWeather's Variables tree.
land_state = sim_coupled.variables.prognostic.land.terrarium.state
Terrarium.checkfinite!(land_state.prognostic)

# Let's quickly check that the soil temperature was correctly initialized.
plot_land_field(land_state.temperature, Nz - 1)

# Now the sand fraction in the topmost horizon:
plot_land_field(land_state.horizon1.sand_fraction)

# and the Leaf Area Index:
plot_land_field(land_state.leaf_area_index)

# Looks good! Let's run it!
period = Day(options["days"])
@info "Running simulation for $period"
@time Speedy.run!(sim_coupled; period, output = true);

# Land variables (use the SpeedyWeather-owned Terrarium state)
Tsoil_fig = plot_land_field(land_state.temperature, Nz - 1, title = "Soil temperature (10 cm depth)", size = (800, 400))
liq_fig = plot_land_field(land_state.liquid_water_fraction, Nz, title = "Soil surface liquid water fraction")
Tsurf_fig = plot_land_field(land_state.skin_temperature, title = "Skin temperature", size = (800, 400))
sat_fig = plot_land_field(land_state.saturation_water_ice, title = "Soil saturation water + ice", size = (800, 400))
Hs_fig = plot_land_field(land_state.sensible_heat_flux, title = "Sensible heat flux", size = (800, 400))
Hl_fig = plot_land_field(land_state.latent_heat_flux, title = "Latent heat flux", size = (800, 400))
E_fig = plot_land_field(land_state.evaporation_ground, title = "Evaporation (bare ground)", size = (800, 400))
E_sub = plot_land_field(land_state.sublimation, title = "Sublimation (bare ground)", size = (800, 400))
E_can_fig = plot_land_field(land_state.evaporation_canopy, title = "Evaporation (bare ground)", size = (800, 400))
Tr_fig = plot_land_field(land_state.transpiration, title = "Transpiration", size = (800, 400))
An_fig = plot_land_field(land_state.net_assimilation, title = "Net assimilation", size = (800, 400))
g_stm_fig = plot_land_field(land_state.canopy_water_conductance, title = "Canopy water conductance", size = (800, 400))
swe_fig = plot_land_field(land_state.snow_water_equivalent, title = "Snow water equivalent", colorrange = (0, 0.2), size = (800, 400))
scf_fig = plot_land_field(land_state.snow_cover_fraction, title = "Snow cover fraction", size = (800, 400))
snowT_fig = plot_land_field(land_state.snow_temperature, title = "Snow temperature", size = (800, 400))

# Atmosphere variables (grid humidity and pressure carry a trailing leapfrog time dimension)
Tair_fig = plot_speedy_field(sim_coupled.variables.parameterizations.surface_air_temperature .- 273.15, title = "Air temperature", size = (800, 400))
prcp_fig = plot_speedy_field(sim_coupled.variables.parameterizations.rain_rate, title = "Rainfall", size = (800, 400))
humid_fig = plot_speedy_field(sim_coupled.variables.grid.humidity[:, end, 1], title = "Surface humidity", size = (800, 400))
snow_fig = plot_speedy_field(sim_coupled.variables.parameterizations.snow_rate, title = "Snowfall", size = (800, 400))
snow_ls_fig = plot_speedy_field(sim_coupled.variables.parameterizations.snow_rate_large_scale, title = "Large-scale snowfall", size = (800, 400))
pres_fig = plot_speedy_field(exp.(sim_coupled.variables.grid.pressure[:, 1]), title = "Surface pressure", size = (800, 400))
srad_fig = plot_speedy_field(sim_coupled.variables.parameterizations.surface_shortwave_down, title = "Surface shortwave down", size = (800, 400))
albd_fig = plot_speedy_field(sim_coupled.variables.parameterizations.albedo, title = "Albedo", size = (800, 400))

# Pick a point somewhere in the mid-latitudes and plot the vertical soil layers
T = on_architecture(CPU(), interior(land_state.temperature)[2000, 1, :])
sat = on_architecture(CPU(), interior(land_state.saturation_water_ice)[2000, 1, :])
f = on_architecture(CPU(), interior(land_state.liquid_water_fraction)[2000, 1, :])
zs = on_architecture(CPU(), znodes(land_state.temperature))
Makie.scatterlines(T, zs)
Makie.scatterlines(sat, zs)
Makie.scatterlines(f, zs)

# Animate the deviation of the atmospheric (top row) and land (bottom row) surface fields from their
# centered daily means, which highlights the diurnal cycle and the land-atmosphere coupling.
snapshots_per_day = Day(1) ÷ snapshot_interval
air_anomaly, valid = centered_daily_anomaly(snapshot_matrix(recorder, :air_temperature), snapshots_per_day)
humidity_anomaly, _ = centered_daily_anomaly(snapshot_matrix(recorder, :humidity), snapshots_per_day)
soil_anomaly, _ = centered_daily_anomaly(snapshot_matrix(recorder, :soil_temperature), snapshots_per_day)
latent_anomaly, _ = centered_daily_anomaly(snapshot_matrix(recorder, :latent_heat_flux), snapshots_per_day)
times = recorder.times[valid]
frames = findall(>=(first(recorder.times) + Day(options["spinup-days"])), times)
lon, lat, air_values = to_lonlat(air_anomaly[:, frames], ring_grid)
_, _, humidity_values = to_lonlat(humidity_anomaly[:, frames], ring_grid)
_, _, soil_values = land_to_lonlat(soil_anomaly[:, frames], land_grid)
_, _, latent_values = land_to_lonlat(latent_anomaly[:, frames], land_grid)
anomaly = "deviation from daily mean"
temperature_colormap = Reverse(:RdBu)
moisture_colormap = :BrBG # brown drier, green moister
panels = [
    (title = "Surface air temperature, $anomaly (K)", values = air_values, colormap = temperature_colormap, label = "K") (title = "Specific humidity, lowest layer, $anomaly (kg kg⁻¹)", values = humidity_values, colormap = moisture_colormap, label = "kg kg⁻¹");
    (title = "Soil temperature, top layer, $anomaly (K)", values = soil_values, colormap = temperature_colormap, label = "K") (title = "Latent heat flux, $anomaly (W m⁻²)", values = latent_values, colormap = moisture_colormap, label = "W m⁻²")
]
plots_dir = mkpath("plots")
animate_panels(joinpath(plots_dir, "speedy_wet_land_atmosphere_land_T$(truncation).mp4"), lon, lat, times[frames], panels; framerate = options["framerate"])
