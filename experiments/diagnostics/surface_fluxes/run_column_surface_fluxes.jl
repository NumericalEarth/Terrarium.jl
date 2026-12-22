# Single-column comparison of the sensible and latent heat fluxes between aerodynamics configurations, driven by an
# idealized diurnal cycle of atmospheric forcing prescribed as `FieldTimeSeries` inputs.
#
# Usage (from the repository root, with the instantiated experiments/diagnostics environment):
#
#     julia --project=experiments/diagnostics experiments/diagnostics/surface_fluxes/run_column_surface_fluxes.jl [<scenario> [<vegetation> [<days> [<min_windspeed> [<Ri_c>]]]]]
#
# with <scenario> one of `summer_windy` (default), `summer_calm`, `winter_windy`, `winter_calm`, or `rough_night`, <vegetation> one of `none` (default)
# or `prescribed`, <days> the number of simulated days (default 5), and <min_windspeed> the lower bound on the wind speed
# of the PrescribedAtmosphere in m/s (default: the default of PrescribedAtmosphere), and <Ri_c> the critical Richardson
# number of the `sqrt_cutoff` configuration (default: the default of QuadraticCutoffStableFunction); given values are
# appended to the output names as `_minwind<value>` and `_ric<value>`. Terrarium is loaded from the active environment,
# so the same script can run any checkout or worktree via `--project=<worktree>/experiments/diagnostics`. The script
# writes the hourly series of all configurations to outputs/column_<scenario>_<vegetation>.jld2 and a figure and a table
# of the fluxes to plots/column_<scenario>_<vegetation>.{png,md} next to this script. The first day is treated as
# spin-up and excluded from the table. There is no snow component, so the winter scenario has a bare frozen surface.
#
# Forcing (t in hours since the start, h = t mod 24 the hour of the day, hourly values interpolated linearly by the
# FieldTimeSeries input sources), with the scenario parameters below:
#
#   air temperature    Tₐ(h) = T̄ + ΔT sin(2π (h − 9) / 24) (°C)           minimum at 03:00, maximum at 15:00
#   shortwave down     S(h)  = S_max sin(π (h − h_rise) / (24 − 2 h_rise)) (W/m²) for h_rise ≤ h ≤ 24 − h_rise, zero otherwise
#   longwave down      L     = ε σ (Tₐ + 273.15)⁴ with σ = 5.670374e−8 W/m²/K⁴
#   specific humidity  q     = 0.622 e / (p − 0.378 e), e = RH · eₛ(Tₐ), p = 101325 Pa,
#                      eₛ(T) = 611.2 exp(17.67 T / (T + 243.5)) Pa (Bolton 1980, over water)
#   wind speed         u(h)  = ū + Δu sin(2π (h − 10) / 24) (m/s)          minimum at 04:00, maximum at 16:00
#   precipitation      none
#
#   scenario       T̄ (°C)  ΔT (K)  S_max (W/m²)  h_rise  ε     RH    ū (m/s)  Δu (m/s)  initial soil T (°C)  z₀ₘ (m)
#   summer_windy    15      6       800           6       0.80  0.6   2.5      1.5       15                   0.01
#   summer_calm     15      6       800           6       0.80  0.6   1.0      0.0       15                   0.01
#   winter_windy    −8      3       250           9       0.65  0.8   2.5      1.5       −8                   0.01
#   winter_calm     −8      3       250           9       0.65  0.8   1.0      0.0       −8                   0.01
#   rough_night    −15      3       0             –       0.65  0.8   1.0      0.0       −15                  1
#
# The calm scenarios have a constant wind of 1 m/s. The winter scenarios (clear sky, short days) give strongly stable
# nights, where the stable branches of the stability functions matter; `winter_windy` differs from `winter_calm` only
# in the wind (as in `summer_windy`, between 1 and 4 m/s). `rough_night` is a cold, calm, clear (polar) night over a
# rough, forest-like surface (z₀ₘ = 1 m, an order of magnitude from memory), without shortwave radiation. The roughness
# length for heat is z₀ₕ = z₀ₘ e⁻² in all scenarios, with no displacement height.
#
# Aerodynamics configurations (`PrescribedAtmosphere` defaults otherwise, i.e. a reference height of 10 m):
#
#   constant         ConstantAerodynamics, Cₕ = 1.2e−3
#   prescribed       PrescribedAerodynamicResistance with rₐ = 1 / (Cₕₙ u), the neutral resistance of the scenario roughness;
#                    should reproduce `neutral`
#   neutral          BulkRichardsonAerodynamics without stability correction (unstable coefficient b = 0)
#   sqrt             BulkRichardsonAerodynamics with the defaults (SquareRootUnstableFunction, no stable correction)
#   linear           BulkRichardsonAerodynamics with LinearUnstableFunction, no stable correction
#   sqrt_cutoff      BulkRichardsonAerodynamics with SquareRootUnstableFunction and QuadraticCutoffStableFunction
#   sqrt_inv1        BulkRichardsonAerodynamics with SquareRootUnstableFunction and InverseLinearStableFunction, f_s = 1
#   sqrt_inv5        as sqrt_inv1 with f_s = 5
#   sqrt_inv20       as sqrt_inv1 with f_s = 20
#
# The f_s values of the inverse-linear stable function are a sweep for comparison, not calibrated values.
#
# All BulkRichardsonAerodynamics configurations use the default floor on the exchange coefficient, Cₕ ≥ 1e−5.
#
# Besides the diurnal cycles, the script plots the exchange coefficient Cₕ against the bulk Richardson number Ri
# (plots/column_<scenario>_<vegetation>_exchange.png): as curves of the configurations at the scenario roughness, and
# as the values reached in the runs over the last two days. Ri is computed as in `compute_bulk_richardson_number`, with
# the virtual temperatures of the air and of a saturated skin.

using Terrarium
using CairoMakie
using JLD2
using Printf

const NF = Float64
const σ_SB = 5.670374e-8
const κ = 0.4
const z_ref = 10.0

scenarios = Dict(
    "summer_windy" => (T̄ = 15.0, ΔT = 6.0, S_max = 800.0, h_rise = 6.0, ε = 0.8, RH = 0.6, ū = 2.5, Δu = 1.5, T_soil = 15.0, z₀ₘ = 0.01),
    "summer_calm" => (T̄ = 15.0, ΔT = 6.0, S_max = 800.0, h_rise = 6.0, ε = 0.8, RH = 0.6, ū = 1.0, Δu = 0.0, T_soil = 15.0, z₀ₘ = 0.01),
    "winter_windy" => (T̄ = -8.0, ΔT = 3.0, S_max = 250.0, h_rise = 9.0, ε = 0.65, RH = 0.8, ū = 2.5, Δu = 1.5, T_soil = -8.0, z₀ₘ = 0.01),
    "winter_calm" => (T̄ = -8.0, ΔT = 3.0, S_max = 250.0, h_rise = 9.0, ε = 0.65, RH = 0.8, ū = 1.0, Δu = 0.0, T_soil = -8.0, z₀ₘ = 0.01),
    "rough_night" => (T̄ = -15.0, ΔT = 3.0, S_max = 0.0, h_rise = 9.0, ε = 0.65, RH = 0.8, ū = 1.0, Δu = 0.0, T_soil = -15.0, z₀ₘ = 1.0),
)
scenario_choice = length(ARGS) >= 1 ? ARGS[1] : "summer_windy"
vegetation_choice = length(ARGS) >= 2 ? ARGS[2] : "none"
ndays = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 5
min_windspeed = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : PrescribedAtmosphere(NF).min_windspeed
critical_richardson_number = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : QuadraticCutoffStableFunction(NF).critical_richardson_number
haskey(scenarios, scenario_choice) || error("unknown scenario $scenario_choice; choose one of $(join(keys(scenarios), ", "))")
const scenario = scenarios[scenario_choice]
# Roughness lengths of the scenario
const z₀ₘ = scenario.z₀ₘ
const z₀ₕ = z₀ₘ * exp(-2)
const surface_roughness = Terrarium.ConstantSurfaceRoughness(NF; momentum_roughness_length = z₀ₘ, heat_roughness_length = z₀ₕ)
name = "column_$(scenario_choice)_$(vegetation_choice)" * (length(ARGS) >= 4 ? "_minwind$(ARGS[4])" : "") * (length(ARGS) >= 5 ? "_ric$(ARGS[5])" : "")
outfile = joinpath(@__DIR__, "outputs", "$name.jld2")
plotdir = joinpath(@__DIR__, "plots")
mkpath(dirname(outfile))
mkpath(plotdir)

# Forcing
hour_of_day(t) = mod(t, 24)
air_temperature(t) = scenario.T̄ + scenario.ΔT * sin(2π * (hour_of_day(t) - 9) / 24)
function shortwave_down(t)
    h = hour_of_day(t)
    daylight = scenario.h_rise <= h <= 24 - scenario.h_rise
    return daylight ? scenario.S_max * sin(π * (h - scenario.h_rise) / (24 - 2 * scenario.h_rise)) : 0.0
end
longwave_down(T) = scenario.ε * σ_SB * (T + 273.15)^4
saturation_vapor_pressure(T) = 611.2 * exp(17.67 * T / (T + 243.5))
function specific_humidity(T; RH = scenario.RH, p = 101325.0)
    e = RH * saturation_vapor_pressure(T)
    return 0.622 * e / (p - 0.378 * e)
end
wind_speed(t) = scenario.ū + scenario.Δu * sin(2π * (hour_of_day(t) - 10) / 24)

# Effective height and neutral exchange coefficient of the scenario roughness without displacement height (see
# `compute_roughness_lengths` and `compute_neutral_exchange_coefficient`)
const zₘ = max(z_ref, 10z₀ₘ)
const Cₕₙ = κ^2 / (log(zₘ / z₀ₘ) * log(max(z_ref, 10z₀ₕ) / z₀ₕ))

grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 30))

# Hourly forcing as FieldTimeSeries on the surface of the column; times in seconds since the start
times = collect(0.0:3600.0:(ndays * 86400.0))
function forcing_series(f)
    fts = FieldTimeSeries(grid, XY(), times)
    for (n, t) in enumerate(times)
        set!(fts[n], f(t / 3600))
    end
    return fts
end
# name => (series, units); the units must match those of the input variables of the PrescribedAtmosphere
forcing = (
    air_temperature = (forcing_series(air_temperature), u"°C"),
    air_pressure = (forcing_series(t -> 101325.0), u"Pa"),
    specific_humidity = (forcing_series(t -> specific_humidity(air_temperature(t))), u"kg/kg"),
    windspeed = (forcing_series(wind_speed), u"m/s"),
    surface_shortwave_down = (forcing_series(shortwave_down), u"W/m^2"),
    surface_longwave_down = (forcing_series(t -> longwave_down(air_temperature(t))), u"W/m^2"),
    rainfall = (forcing_series(t -> 0.0), u"m/s"),
    snowfall = (forcing_series(t -> 0.0), u"m/s"),
)
atmospheric_inputs = [InputSource(fts; name, units) for (name, (fts, units)) in pairs(forcing)]
resistance_input = InputSource(forcing_series(t -> 1 / (Cₕₙ * max(wind_speed(t), min_windspeed))); name = :aerodynamic_resistance, units = u"s/m")

configurations = [
    "constant" => ConstantAerodynamics(NF),
    "prescribed" => PrescribedAerodynamicResistance(NF),
    "neutral" => BulkRichardsonAerodynamics(NF; surface_roughness, stability_function = PiecewiseStabilityFunction(NF; unstable = SquareRootUnstableFunction(NF; unstable_coefficient = 0))),
    "sqrt" => BulkRichardsonAerodynamics(NF; surface_roughness),
    "linear" => BulkRichardsonAerodynamics(NF; surface_roughness, stability_function = PiecewiseStabilityFunction(NF; unstable = LinearUnstableFunction(NF))),
    "sqrt_cutoff" => BulkRichardsonAerodynamics(NF; surface_roughness, stability_function = PiecewiseStabilityFunction(NF; stable = QuadraticCutoffStableFunction(NF; critical_richardson_number))),
    "sqrt_inv1" => BulkRichardsonAerodynamics(NF; surface_roughness, stability_function = PiecewiseStabilityFunction(NF; stable = InverseLinearStableFunction(NF; stable_factor = 1))),
    "sqrt_inv5" => BulkRichardsonAerodynamics(NF; surface_roughness, stability_function = PiecewiseStabilityFunction(NF; stable = InverseLinearStableFunction(NF; stable_factor = 5))),
    "sqrt_inv20" => BulkRichardsonAerodynamics(NF; surface_roughness, stability_function = PiecewiseStabilityFunction(NF; stable = InverseLinearStableFunction(NF; stable_factor = 20))),
]

initializers = (
    temperature = (x, z) -> scenario.T_soil,
    saturation_water_ice = (x, z) -> 0.6,
)

g(x) = only(interior(x))

recorded = (:sensible_heat_flux, :latent_heat_flux, :skin_temperature, :surface_net_radiation, :ground_heat_flux, :air_temperature, :windspeed, :specific_humidity)

function run_configuration(aerodynamics)
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    vegetation = vegetation_choice == "prescribed" ? PrescribedVegetation(NF) :
        vegetation_choice == "none" ? nothing : error("unknown vegetation $vegetation_choice")
    atmosphere = PrescribedAtmosphere(NF; aerodynamics, min_windspeed)
    model = LandModel(grid; soil, snow = nothing, vegetation, atmosphere)
    inputs = aerodynamics isa PrescribedAerodynamicResistance ?
        InputSources(atmospheric_inputs..., resistance_input) : InputSources(atmospheric_inputs...)
    integrator = initialize(model; inputs, initializers)
    state = integrator.state
    Δt = 900.0
    nsteps = round(Int, ndays * 86400 / Δt)
    series = Dict(name => zeros(nsteps) for name in recorded)
    hours = zeros(nsteps)
    for n in 1:nsteps
        timestep!(integrator, Δt)
        hours[n] = n * Δt / 3600
        for name in recorded
            series[name][n] = g(getproperty(state, name))
        end
    end
    return hours, series
end

results = Dict{String, Any}()
for (label, aerodynamics) in configurations
    elapsed = @elapsed hours, series = run_configuration(aerodynamics)
    results[label] = (; hours, series)
    @printf("%-12s finished in %5.1f s  max H %8.1f W/m²  max LE %8.1f W/m²\n", label, elapsed, maximum(series[:sensible_heat_flux]), maximum(series[:latent_heat_flux]))
end

jldsave(outfile; scenario_choice, vegetation_choice, ndays, Cₕₙ, results = Dict(k => (hours = v.hours, series = Dict(string(n) => s for (n, s) in v.series)) for (k, v) in results))
@info "Saved $outfile"

# Bulk Richardson number as in `compute_bulk_richardson_number` from the recorded air and skin temperatures, specific
# humidity, and wind speed: g zₘ (θ_va − θ_vs) / (θ_va V²) with the virtual temperatures of the air and of a saturated
# skin, θ_v = T (1 + ε q), ε = R_v/R_d − 1
const thermodynamics = PhysicalConstants(NF).thermodynamics
const ε_virtual = thermodynamics.gas_constant_water_vapor / thermodynamics.gas_constant_dry_air - 1
function richardson_number(series)
    Tₐ = series[:air_temperature]
    Tₛ = series[:skin_temperature]
    qₐ = series[:specific_humidity]
    qₛ = qₐ .+ Terrarium.specific_humidity_difference.(Ref(thermodynamics), 101325.0, qₐ, Tₛ)
    θ_va = (Tₐ .+ 273.15) .* (1 .+ ε_virtual .* qₐ)
    θ_vs = (Tₛ .+ 273.15) .* (1 .+ ε_virtual .* qₛ)
    V = max.(series[:windspeed], min_windspeed)
    return 9.80665 * zₘ .* (θ_va .- θ_vs) ./ (θ_va .* V .^ 2)
end

# Exchange coefficient Cₕ of a configuration at the bulk Richardson number Ri for the scenario roughness (see
# `drag_coefficient`); the prescribed resistance 1 / (Cₕₙ u) corresponds to Cₕₙ for wind speeds above the floor
exchange_coefficient(aero::ConstantAerodynamics, Ri) = aero.Cₕ
exchange_coefficient(::PrescribedAerodynamicResistance, Ri) = Cₕₙ
function exchange_coefficient(aero::BulkRichardsonAerodynamics, Ri)
    F = Terrarium.stability_factor(aero.stability_function, Ri, Cₕₙ, zₘ, z₀ₘ, κ)
    return max(aero.minimum_exchange_coefficient, Cₕₙ * F)
end

# One color per configuration (up to 10)
palette = Makie.to_colormap(:tab10)

# Figure: diurnal cycles of H, LE, skin temperature, and Ri over the last two days
labels = first.(configurations)
fig = Figure(size = (1000, 1100))
Label(fig[0, 1], "Surface fluxes by aerodynamics configuration: $scenario_choice, vegetation = $vegetation_choice", fontsize = 18, tellwidth = false)
axes = [Axis(fig[k, 1]; ylabel) for (k, ylabel) in enumerate(("H (W/m²)", "LE (W/m²)", "Skin temperature (°C)", "Ri (–)"))]
axes[end].xlabel = "Hour since start"
window = (ndays - 2) * 24
for (k, label) in enumerate(labels)
    r = results[label]
    sel = r.hours .> window
    color = palette[k]
    lines!(axes[1], r.hours[sel], r.series[:sensible_heat_flux][sel]; color, label)
    lines!(axes[2], r.hours[sel], r.series[:latent_heat_flux][sel]; color)
    lines!(axes[3], r.hours[sel], r.series[:skin_temperature][sel]; color)
    lines!(axes[4], r.hours[sel], richardson_number(r.series)[sel]; color)
end
r₁ = results[labels[1]]
sel₁ = r₁.hours .> window
lines!(axes[3], r₁.hours[sel₁], r₁.series[:air_temperature][sel₁]; color = :gray50, linestyle = :dash, label = "air")
axislegend(axes[1]; position = :lt, nbanks = 2)
save(joinpath(plotdir, "$name.png"), fig)

# Figure: exchange coefficient against the bulk Richardson number, as curves and as the values reached in the runs
fig_exchange = Figure(size = (1100, 500))
Label(fig_exchange[0, 1:2], "Exchange coefficient Cₕ against Ri: $scenario_choice, vegetation = $vegetation_choice", fontsize = 18, tellwidth = false)
ax_curves = Axis(fig_exchange[1, 1]; xlabel = "Ri (–)", ylabel = "Cₕ (–)", yscale = log10, title = "Stability functions (z = $(z_ref) m, z₀ₘ = $(z₀ₘ) m)")
ax_runs = Axis(fig_exchange[1, 2]; xlabel = "Ri (–)", ylabel = "Cₕ (–)", yscale = log10, title = "Values in the runs (last two days)")
Ri_curve = range(-10, 20; length = 601)
for (k, (label, aerodynamics)) in enumerate(configurations)
    color = palette[k]
    lines!(ax_curves, Ri_curve, exchange_coefficient.(Ref(aerodynamics), Ri_curve); color, label)
    r = results[label]
    sel = r.hours .> window
    Ri_run = richardson_number(r.series)[sel]
    scatter!(ax_runs, Ri_run, exchange_coefficient.(Ref(aerodynamics), Ri_run); color, markersize = 5)
end
axislegend(ax_curves; position = :rt)
save(joinpath(plotdir, "$(name)_exchange.png"), fig_exchange)

# Table: means and extremes after the first day (spin-up)
open(joinpath(plotdir, "$name.md"), "w") do io
    println(io, "| Configuration | mean H | min H | max H | mean LE | min LE | max LE | min Tₛ | max Tₛ | max Ri |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|")
    for label in labels
        r = results[label]
        sel = r.hours .> 24
        H = r.series[:sensible_heat_flux][sel]
        LE = r.series[:latent_heat_flux][sel]
        Tₛ = r.series[:skin_temperature][sel]
        Ri = richardson_number(r.series)[sel]
        @printf(io, "| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.2f | %.2f | %.3g |\n", label, sum(H) / length(H), minimum(H), maximum(H), sum(LE) / length(LE), minimum(LE), maximum(LE), minimum(Tₛ), maximum(Tₛ), maximum(Ri))
    end
    println(io)
    println(io, "Fluxes in W/m² (positive upward), temperatures in °C, after the first day; neutral Cₕₙ = $(@sprintf("%.3e", Cₕₙ)).")
end
@info "Wrote $(joinpath(plotdir, "$name.png")), $(joinpath(plotdir, "$(name)_exchange.png")), and $(joinpath(plotdir, "$name.md"))"
