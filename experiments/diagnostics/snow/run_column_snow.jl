# Single-column seasonal snow cycle with a LandModel and SingleLayerSnow, driven by smooth daily-mean forcing.
#
# Usage (from the repository root, with the instantiated experiments/diagnostics environment):
#
#     julia --project=experiments/diagnostics experiments/diagnostics/snow/run_column_snow.jl <scenario> <vegetation> [<output.jld2>]
#
# with <scenario> one of `temperate` or `arctic` and <vegetation> one of `none` or `prescribed`; the output defaults to
# experiments/diagnostics/snow/outputs/column_<scenario>_<vegetation>.jld2. Terrarium is loaded from the active environment, so the
# same script can run any checkout or worktree via `--project=<worktree>/experiments/diagnostics`. Plot and compare
# runs with plot_snow_column_diagnostics.jl.
#
# Forcing (t in days since 1 October 2024, d = day of year, no diurnal cycle, i.e. daily means):
#
#   air temperature    T(d)  = T̄ − ΔT cos(2π (d − 15) / 365)            minimum on 15 January, maximum mid-July
#                      temperate: T̄ = 0 °C, ΔT = 15 K (−15 °C in January, +15 °C in July)
#                      arctic:    T̄ = −8.5 °C, ΔT = 16.5 K (−25 °C in January, +8 °C in July)
#   shortwave down     S(d)  = 140 − 110 cos(2π (d − 355) / 365) (W/m²)  30 W/m² on 21 December, 250 W/m² on 21 June
#   longwave down      L     = ε σ (T + 273.15)⁴ with ε = 0.8 and σ = 5.670374e−8 W/m²/K⁴
#   specific humidity  q     = 0.622 e / (p − 0.378 e), e = RH · eₛ(T), RH = 0.7, p = 101325 Pa,
#                      eₛ(T) = 611.2 exp(17.67 T / (T + 243.5)) Pa (Bolton 1980, over water)
#   wind speed         u     = 3 m/s
#   precipitation      P     = 2 mm/day, split into snowfall P·fₛ and rainfall P·(1 − fₛ) with the snow fraction
#                      fₛ(T) = clamp((1 − T) / 2, 0, 1) (all snow below −1 °C, all rain above +1 °C, linear between)
#   leaf area index    LAI(d) = 1 + 1.5 (1 + cos(2π (d − 196) / 365)) / 2 (only with prescribed vegetation;
#                      1 m²/m² in mid-January, 2.5 m²/m² in mid-July)

using Terrarium
using Dates
using JLD2
using Printf

const NF = Float64
const σ_SB = 5.670374e-8
const START = DateTime(2024, 10, 1)

scenario = length(ARGS) >= 1 ? ARGS[1] : "temperate"
vegetation_choice = length(ARGS) >= 2 ? ARGS[2] : "none"
outfile = length(ARGS) >= 3 ? ARGS[3] : joinpath(@__DIR__, "outputs", "column_$(scenario)_$(vegetation_choice).jld2")
mkpath(dirname(abspath(outfile)))

T̄, ΔT = scenario == "temperate" ? (0.0, 15.0) : scenario == "arctic" ? (-8.5, 16.5) : error("unknown scenario $scenario")

dayofyear_frac(t) = Dates.dayofyear(START) - 1 + t # fractional day of year (0-based) at t days since START
air_temperature(t) = T̄ - ΔT * cos(2π * (dayofyear_frac(t) - 15) / 365)
shortwave_down(t) = 140.0 - 110.0 * cos(2π * (dayofyear_frac(t) - 355) / 365)
longwave_down(T) = 0.8 * σ_SB * (T + 273.15)^4
saturation_vapor_pressure(T) = 611.2 * exp(17.67 * T / (T + 243.5))
function specific_humidity(T; RH = 0.7, p = 101325.0)
    e = RH * saturation_vapor_pressure(T)
    return 0.622 * e / (p - 0.378 * e)
end
snow_fraction(T) = clamp((1 - T) / 2, 0.0, 1.0)
const P = 2.0e-3 / 86400 # 2 mm/day in m/s
leaf_area_index(t) = 1 + 1.5 * (1 + cos(2π * (dayofyear_frac(t) - 196) / 365)) / 2

grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 30))
soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
vegetation = vegetation_choice == "prescribed" ? PrescribedVegetation(NF) : nothing
model = LandModel(grid; soil, snow = SingleLayerSnow(NF), vegetation)
initializers = (
    temperature = (x, z) -> 2.0,
    saturation_water_ice = (x, z) -> 0.5,
    snow_water_equivalent = 0.0,
    snow_temperature = 0.0,
)
integrator = initialize(model; initializers)
state = integrator.state

@info "Column run" scenario vegetation_choice outfile

g(x) = only(interior(x))

function set_forcing!(state, t)
    T = air_temperature(t)
    fₛ = snow_fraction(T)
    set!(state.air_temperature, T)
    set!(state.specific_humidity, specific_humidity(T))
    set!(state.windspeed, 3.0)
    set!(state.surface_longwave_down, longwave_down(T))
    set!(state.surface_shortwave_down, shortwave_down(t))
    set!(state.rainfall, P * (1 - fₛ))
    set!(state.snowfall, P * fₛ)
    if hasproperty(state, :leaf_area_index)
        set!(state.leaf_area_index, leaf_area_index(t))
    end
    return nothing
end

set_forcing!(state, 0.0)
Terrarium.closure!(state, model)
compute_auxiliary!(state, model)

Δt = 900.0
steps_per_day = round(Int, 86400 / Δt)
ndays = 365

# daily means of fluxes and states (states also as end-of-day snapshots for SWE)
names = [
    :air_temperature, :shortwave_down, :snowfall, :rainfall, :rain_on_snow,
    :swe, :snow_cover_fraction, :snow_temperature, :snow_liquid_fraction,
    :skin_temperature, :energy_into_pack, :basal_energy_into_pack, :snow_energy,
    :meltwater_flux, :sublimation, :surface_runoff, :infiltration,
]
daily = Dict(n => zeros(ndays) for n in names)
swe_end = zeros(ndays)
swe0 = g(state.snow_water_equivalent)

elapsed = @elapsed for day in 1:ndays
    for s in 1:steps_per_day
        t = (day - 1) + (s - 1) / steps_per_day # forcing at the start of the step
        set_forcing!(state, t)
        timestep!(integrator, Δt)
        f = g(state.snow_cover_fraction)
        acc = (
            air_temperature = g(state.air_temperature),
            shortwave_down = g(state.surface_shortwave_down),
            snowfall = g(state.snowfall),
            rainfall = g(state.rainfall),
            rain_on_snow = f * g(state.rainfall),
            swe = g(state.snow_water_equivalent),
            snow_cover_fraction = f,
            snow_temperature = g(state.snow_temperature),
            snow_liquid_fraction = g(state.snow_liquid_fraction),
            skin_temperature = g(state.skin_temperature),
            # snow_surface_heat_flux is a grid-cell mean, positive upward (snow to surface)
            energy_into_pack = -g(state.snow_surface_heat_flux),
            meltwater_flux = g(state.meltwater_flux),
            sublimation = g(state.sublimation),
            surface_runoff = g(state.surface_runoff),
            infiltration = g(state.infiltration),
            # snow_basal_heat_flux is a grid-cell mean, positive upward (soil to snow)
            basal_energy_into_pack = g(state.snow_basal_heat_flux),
            snow_energy = g(state.snow_energy),
        )
        for n in names
            daily[n][day] += getproperty(acc, n) / steps_per_day
        end
    end
    swe_end[day] = g(state.snow_water_equivalent)
    if day % 30 == 0
        @printf("day %3d  SWE %.4f m  f %.3f  Tskin %.2f  Tair %.2f\n", day, swe_end[day], daily[:snow_cover_fraction][day], daily[:skin_temperature][day], daily[:air_temperature][day])
    end
end
@info "Finished $(ndays) days in $(round(elapsed, digits = 1)) s"

dates = [Date(START) + Day(d - 1) for d in 1:ndays]
jldsave(outfile; dates, swe0, swe_end, Δt, scenario, vegetation_choice, daily = Dict(string(k) => v for (k, v) in daily))
@info "Saved $outfile"
