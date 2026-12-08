# Plot and compare single-column seasonal snow cycle runs of run_column_snow.jl.
#
# Usage (from the repository root):
#
#     julia --project=experiments/diagnostics experiments/diagnostics/snow/plot_snow_column_diagnostics.jl [--out <dir>] <run> [<run> ...]
#
# Each <run> is `label=file.jld2` or `file.jld2` (labeled by the file name); all runs should use the same scenario.
# The script writes a figure of the seasonal cycle (SWE, temperatures, energy into the pack, meltwater drainage, and snow
# cover and liquid fraction; `column_<scenario>_<vegetation>.png`) and a table of key numbers per run
# (`column_<scenario>_<vegetation>.md`) into <dir> (default: plots/column next to this script): the peak SWE, the melt
# onset and melt-out dates, the mean melt rate, and the water and energy balance residuals of the snowpack. The water
# residual is that of the year; the energy residual, the change of the snowpack energy over the melt season minus the
# heat entering through its top and base, is the heat advected by precipitation plus the sublimation correction and
# should stay small.

using CairoMakie
using Dates
using JLD2
using Printf

const mm_day = 1000 * 86400 # m/s to mm/day

args = copy(ARGS)
i_out = findfirst(==("--out"), args)
outdir = isnothing(i_out) ? joinpath(@__DIR__, "plots", "column") : args[i_out + 1]
isnothing(i_out) || deleteat!(args, i_out:(i_out + 1))
isempty(args) && error("usage: plot_snow_column_diagnostics.jl [--out <dir>] <run> [<run> ...]")
mkpath(outdir)
runs = map(args) do arg
    label, file = occursin('=', arg) ? split(arg, '=', limit = 2) : (splitext(basename(arg))[1], arg)
    (String(label), load(String(file)))
end

function key_numbers(data)
    d = data["daily"]
    dates = data["dates"]
    swe = data["swe_end"]
    n = length(swe)
    ipeak = argmax(swe)
    # melt onset: first day after which the SWE decreases on 7 consecutive days; melt-out: first day after the peak
    # with SWE below 1 mm
    ionset = findfirst(i -> i + 7 <= n && all(swe[i + k] < swe[i + k - 1] for k in 1:7), 1:n)
    rel = findfirst(<(1.0e-3), swe[ipeak:end])
    imeltout = isnothing(rel) ? nothing : ipeak + rel - 1
    i0 = something(ionset, ipeak)
    iend = something(imeltout, n)
    melt_rate = iend > i0 ? 1000 * (swe[i0] - swe[iend]) / (iend - i0) : NaN
    # water balance of the snowpack over the year (mm): (snowfall + rain on snow) − sublimation − ΔSWE − drainage
    water_residual = sum(d["snowfall"] .+ d["rain_on_snow"] .- d["sublimation"] .- d["meltwater_flux"]) * mm_day - 1000 * (swe[end] - data["swe0"])
    # energy balance of the snowpack over the melt season (MJ/m²), from the daily means of the snow energy
    i1 = max(i0, iend - 1)
    heat_in = sum(d["energy_into_pack"][i0:(i1 - 1)] .+ d["basal_energy_into_pack"][i0:(i1 - 1)]) * 86400 / 1.0e6
    energy_residual = (d["snow_energy"][i1] - d["snow_energy"][i0]) / 1.0e6 - heat_in
    return (;
        peak_swe = 1000 * swe[ipeak], peak_date = dates[ipeak],
        onset_date = isnothing(ionset) ? missing : dates[ionset],
        meltout_date = isnothing(imeltout) ? missing : dates[imeltout],
        swe_end = 1000 * swe[end], melt_rate, heat_in, energy_residual, water_residual,
    )
end

fmt(x::Date) = Dates.format(x, "yyyy-mm-dd")
fmt(::Missing) = "none"
fmt(x::Real) = isfinite(x) ? @sprintf("%.1f", x) : "n/a"

data₁ = runs[1][2]
name = "column_$(data₁["scenario"])_$(data₁["vegetation_choice"])"
dates = data₁["dates"]
t = Dates.value.(dates .- dates[1])
ticks_dates = [dates[1] + Month(m) for m in 0:2:12]
ticks = (Dates.value.(ticks_dates .- dates[1]), Dates.format.(ticks_dates, "u yyyy"))

fig = Figure(size = (1000, 1150))
Label(fig[0, 1], "Column seasonal snow cycle: $(data₁["scenario"]), vegetation = $(data₁["vegetation_choice"])", fontsize = 18, tellwidth = false)
panels = [Axis(fig[k, 1]; ylabel, xticks = ticks) for (k, ylabel) in enumerate(("SWE (mm)", "Temperature (°C)", "Heat into pack (W/m²)", "Meltwater drainage (mm/day)", "Fraction (–)"))]
lines!(panels[2], t, data₁["daily"]["air_temperature"], color = :gray50, label = "air")
hlines!(panels[2], [0.0], color = :gray80)
for (k, (label, data)) in enumerate(runs)
    d = data["daily"]
    color = Makie.wong_colors()[mod1(k, 7)]
    lines!(panels[1], t, 1000 .* data["swe_end"]; color, linewidth = 2, label)
    lines!(panels[2], t, d["skin_temperature"]; color, label = "skin, $label")
    lines!(panels[2], t, d["snow_temperature"]; color, linestyle = :dash, label = "snow, $label")
    lines!(panels[3], t, d["energy_into_pack"]; color, label = "top, $label")
    lines!(panels[3], t, d["basal_energy_into_pack"]; color, linestyle = :dot, label = "base, $label")
    lines!(panels[4], t, mm_day .* d["meltwater_flux"]; color, label)
    lines!(panels[5], t, d["snow_cover_fraction"]; color, label = "snow cover, $label")
    lines!(panels[5], t, d["snow_liquid_fraction"]; color, linestyle = :dash, label = "liquid fraction, $label")
end
for (ax, position) in zip(panels, (:lt, :lb, :lt, :lt, :rt))
    axislegend(ax; position, labelsize = 10)
end
linkxaxes!(panels...)
foreach(ax -> hidexdecorations!(ax, grid = false), panels[1:(end - 1)])
save(joinpath(outdir, "$name.png"), fig)

rows = [
    "| Run | Peak SWE (mm) | Peak date | Melt onset | Melt-out (SWE < 1 mm) | SWE at end (mm) | Mean melt rate (mm/day) | Heat into pack in melt season (MJ/m²) | Energy residual in melt season (MJ/m²) | Water balance residual (mm) |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for (label, data) in runs
    k = key_numbers(data)
    push!(rows, "| $label | $(fmt(k.peak_swe)) | $(fmt(k.peak_date)) | $(fmt(k.onset_date)) | $(fmt(k.meltout_date)) | $(fmt(k.swe_end)) | $(fmt(k.melt_rate)) | $(fmt(k.heat_in)) | $(fmt(k.energy_residual)) | $(@sprintf("%.2e", k.water_residual)) |")
end
summary = join(rows, "\n")
println(summary)
write(joinpath(outdir, "$name.md"), summary * "\n")
@info "Wrote $name.png and $name.md into $outdir"
