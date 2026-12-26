# Time step check of a LandModel with snow under ERA5-Land point forcing.
#
# Runs a `LandModel` without vegetation and with `SingleLayerSnow` at 12 point sites for the first `days` days of
# January 2024, forced by hourly ERA5-Land data, with the default `IMEX(ForwardEuler, BackwardEuler)` time stepper
# at the step `Δt`. Comparing runs at several steps against a run at 60 s (tabulate_era5_snow_timestep_check.jl)
# shows up to which step the explicitly and implicitly integrated components remain stable and accurate. This is a
# rewrite of the check used to choose the default `LandModel` step in the implicit-explicit time stepping plan
# (docs/dev/plans/archive/2026-09-20-1-implicit_explicit_timestepping.md, revisions 19–21), whose script was not
# kept, and is used again for the implicit snow heat conduction (docs/dev/plans/2026-12-24-1-implicit_snow_energy.md).
#
# Usage (from the repository root, with the instantiated experiments/diagnostics environment):
#
#     julia --project=experiments/diagnostics experiments/diagnostics/snow/run_era5_snow_timestep_check.jl <Δt> [<days>] [<output.jld2>]
#
# with the step <Δt> in seconds and <days> = 31 by default; the output defaults to
# experiments/diagnostics/snow/outputs/era5_snow_timestep_check_dt<Δt>.jld2. Steps of 1 h or less are recorded
# hourly, longer steps at every step. Each run takes well under a minute after compilation on a CPU (about 90 s at
# 60 s), dominated by reading the forcing.
#
# Setup:
#
#   forcing   `ERA5LandForcings` (hourly ERA5-Land of 2024, regridded to the N72 full Gaussian grid), read into
#             memory for the period of the run; the accumulated fluxes (radiation, precipitation, snowfall) are
#             converted to hourly rates as in examples/simulations/land_global_era5.jl
#   sites     the N72 land cells (land fraction > 0.5) nearest to the coordinates in `SITES` below; the site list of
#             the original check was not recorded, so the sites only share its named locations
#   model     `LandModel` with `SoilEnergyWaterCarbon` (Richards flow), `SingleLayerSnow`, no vegetation, and a
#             `PrescribedAtmosphere` with `WindVelocity`; 30 soil layers with exponential spacing, Δz_min = 5 cm;
#             `Float32` on the CPU
#   initial   snow-free; soil temperature in quasi-steady state with the mean air temperature of the period at the
#             surface and a geothermal heat flux of 0.05 W/m²; saturation 0.6 − 0.05 z (z in m, positive up),
#             capped at 1

using Terrarium
using Rasters, NCDatasets
using Rasters: Ti
using JLD2
using Statistics
import RingGrids

const NF = Float32

Δt = parse(Float64, ARGS[1])
days = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 31
outfile = length(ARGS) >= 3 ? ARGS[3] : joinpath(@__DIR__, "outputs", "era5_snow_timestep_check_dt$(round(Int, Δt)).jld2")
mkpath(dirname(abspath(outfile)))

record_interval = max(3600.0, Δt)
record_interval % Δt == 0 || error("Δt must divide 1 h or be a multiple of it, got $Δt s")
nrecords = round(Int, days * 86400 / record_interval)
steps_per_record = round(Int, record_interval / Δt)

# Sites as (name, longitude in °E, latitude in °N): cold continental, maritime, and mountain snowpacks, and three
# snow-free sites (desert, savanna, and rainforest) for the bare-ground surface energy balance.
const SITES = [
    ("Yakutia", 129.7, 62.0),
    ("Alaska", -147.7, 64.8),
    ("W-Siberia", 73.4, 61.2),
    ("NE-US", -72.6, 44.3),
    ("N-Canada", -94.1, 58.8),
    ("Scandinavia", 20.2, 67.9),
    ("Mongolia", 106.9, 47.9),
    ("Tibet", 90.0, 33.0),
    ("C-Europe", 11.0, 50.0),
    ("Sahara", 10.0, 25.0),
    ("Amazon", -60.0, -3.0),
    ("Congo", 22.0, 0.0),
]

# ## Grid
# A `ColumnRingGrid` on the N72 grid of the forcing, masked to the land cells nearest to the sites, so that the
# forcing needs no interpolation in space.
forcing_grid = Terrarium.native_grid(ERA5LandForcings())
land_fraction = RingGrids.interpolate(forcing_grid, RingGrids.Field(CPU(), ERA5LandInvariants(), "lsm"; NF))
lons, lats = RingGrids.get_lonlats(forcing_grid)
lons, lats = rad2deg.(lons), rad2deg.(lats)

function central_angle(lon₁, lat₁, lon₂, lat₂)
    φ₁, φ₂ = deg2rad(lat₁), deg2rad(lat₂)
    Δλ = deg2rad(lon₂ - lon₁)
    return acos(clamp(sin(φ₁) * sin(φ₂) + cos(φ₁) * cos(φ₂) * cos(Δλ), -1, 1))
end

land_points = findall(>(0.5), vec(land_fraction.data))
site_points = map(SITES) do (_, lon, lat)
    distances = [central_angle(lon, lat, lons[p], lats[p]) for p in land_points]
    return land_points[argmin(distances)]
end
allunique(site_points) || error("two sites map to the same grid cell")
mask = RingGrids.Field(fill(false, length(lons)), forcing_grid)
mask.data[site_points] .= true
grid = ColumnRingGrid(CPU(), NF, ExponentialSpacing(N = 30, Δz_min = 0.05), mask)

# The columns of the grid follow the order of the grid points, not of `SITES`.
column_order = sortperm(site_points)
site_names = [SITES[i][1] for i in column_order]
site_lonlats = [(lons[site_points[i]], lats[site_points[i]]) for i in column_order]

# ## Forcing
# The period of the run plus two records: one for the de-accumulation, which drops the first record, and one so that
# the last step of the run lies within the forcing.
nt = days * 24 + 2
load_forcing(name) = read(Terrarium.load_asset(ERA5LandForcings(), name; NF)[Ti(1:nt)])

constants = ThermodynamicConstants(NF)
t2m = load_forcing("t2m")
air_temperature = Terrarium.kelvin_to_celsius.(constants, t2m)
dewpoint = Terrarium.kelvin_to_celsius.(constants, load_forcing("d2m"))
air_pressure = load_forcing("sp")
specific_humidity = Terrarium.dewpoint_specific_humidity.(constants, dewpoint, air_pressure)
wind_u = load_forcing("u10")
wind_v = load_forcing("v10")

# ERA5-Land accumulates fluxes from 00 UTC, and the 00 UTC record holds the total of the previous day: within a day,
# the hourly rate is the difference of consecutive records, and from 00 to 01 UTC it is the 01 UTC record itself.
function deaccumulate(accumulated, window = NF(3600))
    n = size(accumulated, Ti)
    current = accumulated[Ti(2:n)]
    previous = accumulated[Ti(1:(n - 1))]
    increment = parent(current) .- parent(previous)
    rate = ifelse.(increment .>= zero(NF), increment, parent(current)) ./ window
    return rebuild(previous; data = rate)
end

shortwave_down = deaccumulate(load_forcing("ssrd"))
longwave_down = deaccumulate(load_forcing("strd"))
snowfall = deaccumulate(load_forcing("sf"))
rainfall = max.(deaccumulate(load_forcing("tp")) .- snowfall, zero(NF))

# ## Model
soil = SoilEnergyWaterCarbon(NF)
snow = SingleLayerSnow(NF)
atmosphere = PrescribedAtmosphere(NF; wind = WindVelocity())
initializer = SoilInitializer(NF; energy = QuasiThermalSteadyState(NF; Qgeo = NF(0.05)), hydrology = DefaultInitializer(NF))
timestepper = IMEX(ForwardEuler(NF; Δt), BackwardEuler(NF))
land = LandModel(grid; soil, vegetation = nothing, snow, atmosphere, initializer, timestepper)

# All sources share the time axis of the instantaneous fields, so that the de-accumulated rates (one hour later)
# stay aligned; t = 0 is 1 January 2024, 00 UTC.
reftime = first(dims(t2m, Ti))
forcing_source(data, name, units) = InputSource(grid, data; name, units, reftime, source_grid = forcing_grid)
mean_air_temperature = RingGrids.Field(Array(reshape(mean(air_temperature; dims = Ti), :)), forcing_grid)
inputs = InputSources(
    InputSource(grid, mean_air_temperature; name = :initial_surface_temperature, domain = Terrarium.Ground(), units = u"°C"),
    forcing_source(air_temperature, :air_temperature, u"°C"),
    forcing_source(air_pressure, :air_pressure, u"Pa"),
    forcing_source(wind_u, :wind_u, u"m/s"),
    forcing_source(wind_v, :wind_v, u"m/s"),
    forcing_source(specific_humidity, :specific_humidity, u"kg/kg"),
    forcing_source(rainfall, :rainfall, u"m/s"),
    forcing_source(snowfall, :snowfall, u"m/s"),
    forcing_source(shortwave_down, :surface_shortwave_down, u"W/m^2"),
    forcing_source(longwave_down, :surface_longwave_down, u"W/m^2"),
)
initializers = (saturation_water_ice = (x, z) -> min(one(NF), NF(0.6) - NF(0.05) * z),)
integrator = initialize(land; inputs, initializers)
state = integrator.state

# ## Run
# Site series of the snow, the skin, the uppermost soil cell, and the ground heat flux of the snow-free tile (positive
# upward), recorded at t = 0 and after every record interval. The skin temperature and the ground heat flux come from
# the surface energy balance, which a step solves at its beginning; the state is therefore re-evaluated (without
# tendencies) before each record, so that all variables of a record belong to its time, whatever the step.
surface_values(field) = Array(interior(field))[:, 1, 1]
top_soil_values(field) = Array(interior(field))[:, 1, end]
record() = (
    snow_temperature = surface_values(state.snow_temperature),
    snow_water_equivalent = surface_values(state.snow_water_equivalent),
    ground_heat_flux = surface_values(state.ground_heat_flux),
    skin_temperature = surface_values(state.skin_temperature),
    soil_temperature_top = top_soil_values(state.temperature),
)

@info "ERA5-Land snow time step check" Δt days outfile
records = [record()]
elapsed = @elapsed for _ in 1:nrecords
    for _ in 1:steps_per_record
        timestep!(integrator, Δt)
    end
    Terrarium.update_state!(integrator; compute_tendencies = false)
    push!(records, record())
end
@info "Finished $(nrecords * steps_per_record) steps in $(round(elapsed; digits = 1)) s"

# Each series is a (site × record) matrix.
series = Dict(String(name) => reduce(hcat, getproperty.(records, name)) for name in keys(first(records)))
jldsave(
    outfile;
    Δt, days, record_interval, site_names, site_lonlats, series, elapsed,
    times = collect(0:nrecords) .* record_interval,
)
