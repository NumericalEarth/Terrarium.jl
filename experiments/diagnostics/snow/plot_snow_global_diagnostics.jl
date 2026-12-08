# Snow buildup and melt timing of one or more coupled global runs (run_coupled_snow.jl), for the seasonal snow of land
# at 40° N and higher (the ice sheets, which start as a deep snowpack, are excluded).
#
# Usage (from the repository root):
#
#     julia --project=experiments/diagnostics experiments/diagnostics/snow/plot_snow_global_diagnostics.jl [--out <dir>] <run> [<run> ...]
#
# Each <run> is `label=dir` or `dir` (labeled by the directory name), where dir is the `--output-dir` of
# run_coupled_snow.jl (its latest `run_*` subdirectory is used). For every snow year (1 October to 30 September) fully
# covered by a run, the script reports
#
#   - buildup: the peak of the mean SWE and its date, the mean SWE on 31 August, and its change from the previous year;
#   - melt timing: the mean melt-out date (first day after a point's annual peak with SWE below 1 mm) per latitude band;
#   - snow that survives the summer: the number of points per latitude band with SWE above 10 mm on 31 August.
#
# It writes the tables (`summary.md`), maps of the melt-out date of each run and snow year (points that do not melt out
# in black), and time series of the mean SWE and the snow-covered area fraction into <dir> (default: plots/global next
# to this script).

using CairoMakie
using Dates
using NCDatasets
using Printf

const LAT_MIN = 40.0
const LAT_BANDS = ((40, 50), (50, 60), (60, 70), (70, 90))
# points with more SWE than this at the first output are ice sheets
const ICE_SHEET_SWE = 0.25
# SWE (m) above which a point has seasonal snow (annual peak) or keeps snow through the summer (31 August)
const SNOW_SWE = 1.0e-2
# SWE (m) below which a point is snow-free
const SNOW_FREE_SWE = 1.0e-3

function find_output(dir)
    isfile(joinpath(dir, "output.nc")) && return joinpath(dir, "output.nc")
    runs = sort(filter(d -> startswith(d, "run_") && isfile(joinpath(dir, d, "output.nc")), readdir(dir)))
    isempty(runs) && error("no output.nc found in $dir or its run_* subdirectories")
    return joinpath(dir, runs[end], "output.nc")
end

function load_swe(dir)
    file = find_output(dir)
    @info "Reading $file"
    return NCDataset(file) do ds
        lat = Float64.(ds["lat"][:])
        rows = findall(>=(LAT_MIN), lat)
        swe = Float32.(coalesce.(ds["snow_water_equivalent"][:, rows, :], NaN32))
        lon = Float64.(ds["lon"][:])
        w = repeat(cosd.(lat[rows])', length(lon), 1)
        seasonal = isfinite.(swe[:, :, 1]) .& .!(swe[:, :, 1] .> ICE_SHEET_SWE)
        (; lon, lat = lat[rows], time = DateTime.(ds["time"][:]), swe, w, seasonal)
    end
end

# area-weighted mean of `x` over the points of `mask`
function area_mean(x, mask, w)
    m = mask .& isfinite.(x)
    return sum(x[m] .* w[m]) / sum(w[m])
end

nearest_index(time, date) = argmin(abs.(Dates.value.(time .- DateTime(date))))

# snow years (ending in September of year y) fully covered by the output
snow_years(time) = [y for y in unique(year.(time)) if first(time) <= DateTime(y - 1, 10, 1) && DateTime(y, 9, 30) <= last(time)]

# melt-out day of year of each point in snow year `y` (NaN without seasonal snow or if the snow does not melt out)
function melt_out_day(run, y)
    period = findall(t -> DateTime(y - 1, 10, 1) <= t <= DateTime(y, 9, 30), run.time)
    doy = fill(NaN, size(run.swe, 1), size(run.swe, 2))
    for j in axes(run.swe, 2), i in axes(run.swe, 1)
        run.seasonal[i, j] || continue
        swe = view(run.swe, i, j, period)
        peak, ipeak = findmax(swe)
        peak > SNOW_SWE || continue
        k = findfirst(<(SNOW_FREE_SWE), view(swe, ipeak:length(swe)))
        isnothing(k) || (doy[i, j] = dayofyear(run.time[period[ipeak + k - 1]]))
    end
    return doy
end

in_band(run, (a, b)) = repeat(((run.lat .>= a) .& (run.lat .< b))', length(run.lon), 1)

args = copy(ARGS)
i_out = findfirst(==("--out"), args)
outdir = isnothing(i_out) ? joinpath(@__DIR__, "plots", "global") : args[i_out + 1]
isnothing(i_out) || deleteat!(args, i_out:(i_out + 1))
isempty(args) && error("usage: plot_snow_global_diagnostics.jl [--out <dir>] <run> [<run> ...]")
mkpath(outdir)
runs = map(args) do arg
    label, dir = occursin('=', arg) ? split(arg, '=', limit = 2) : (basename(rstrip(arg, '/')), arg)
    (String(label), load_swe(String(dir)))
end

band_names = ["$(a)–$(b)° N" for (a, b) in LAT_BANDS]
lines = String[]
push!(lines, "Seasonal snow of land at $(round(Int, LAT_MIN))° N and higher, without the ice sheets; snow years from 1 October to 30 September.")
push!(lines, "")
push!(lines, "| Run | Snow year | Peak mean SWE (mm) | Peak date | Mean SWE on 31 Aug (mm) | Change from previous year (mm) | Points with SWE > $(round(Int, 1000SNOW_SWE)) mm on 31 Aug | " * join(["Melt-out, " * b for b in band_names], " | ") * " | " * join(["Snow on 31 Aug, " * b for b in band_names], " | ") * " |")
push!(lines, "|---|---|---|---|---|---|---|" * repeat("---|", 2 * length(LAT_BANDS)))
melt_out = Dict{Tuple{String, Int}, Matrix{Float64}}()
for (label, run) in runs
    previous = NaN
    for y in snow_years(run.time)
        period = findall(t -> DateTime(y - 1, 10, 1) <= t <= DateTime(y, 9, 30), run.time)
        series = [area_mean(run.swe[:, :, t], run.seasonal, run.w) for t in period]
        peak, ipeak = findmax(series)
        i_aug = nearest_index(run.time, Date(y, 8, 31))
        swe_aug = run.swe[:, :, i_aug]
        mean_aug = area_mean(swe_aug, run.seasonal, run.w)
        survives = run.seasonal .& (swe_aug .> SNOW_SWE)
        doy = melt_out[(label, y)] = melt_out_day(run, y)
        melt_dates = map(LAT_BANDS) do band
            mask = in_band(run, band) .& isfinite.(doy)
            any(mask) || return "–"
            Dates.format(Date(y) + Day(round(Int, area_mean(doy, mask, run.w)) - 1), "d u")
        end
        survive_counts = [string(count(survives .& in_band(run, band)), " of ", count(run.seasonal .& in_band(run, band))) for band in LAT_BANDS]
        change = isnan(previous) ? "–" : @sprintf("%+.1f", 1000 * (mean_aug - previous))
        push!(lines, @sprintf("| %s | %d | %.1f | %s | %.1f | %s | %d | ", label, y, 1000 * peak, Date(run.time[period[ipeak]]), 1000 * mean_aug, change, count(survives)) * join(melt_dates, " | ") * " | " * join(survive_counts, " | ") * " |")
        previous = mean_aug
    end
end
summary = join(lines, "\n")
println(summary)
write(joinpath(outdir, "summary.md"), summary * "\n")

# maps of the melt-out date, one row per run and one column per snow year
years = sort(unique(y for (_, y) in keys(melt_out)))
fig = Figure(size = (650 * length(years), 300 * length(runs)))
for (row, (label, run)) in enumerate(runs), (col, y) in enumerate(years)
    haskey(melt_out, (label, y)) || continue
    doy = melt_out[(label, y)]
    ax = Axis(fig[row, col], title = "$label, snow year $y", aspect = DataAspect())
    heatmap!(ax, run.lon, run.lat, doy; colormap = :viridis, colorrange = (60, 244), nan_color = :gray90)
    survives = run.seasonal .& (run.swe[:, :, nearest_index(run.time, Date(y, 8, 31))] .> SNOW_SWE)
    heatmap!(ax, run.lon, run.lat, ifelse.(survives, 1.0, NaN); colormap = [:black], nan_color = :transparent)
end
Colorbar(fig[:, length(years) + 1], colormap = :viridis, limits = (60, 244), label = "melt-out day of year (black: snow survives the summer)")
save(joinpath(outdir, "melt_out_maps.png"), fig)

# time series of the mean SWE and the snow-covered area fraction
fig = Figure(size = (1000, 600))
ax1 = Axis(fig[1, 1], ylabel = "Mean SWE (mm)")
ax2 = Axis(fig[2, 1], ylabel = "Snow-covered area fraction (SWE > $(round(Int, 1000SNOW_FREE_SWE)) mm)")
for (label, run) in runs
    lines!(ax1, run.time, [1000 * area_mean(run.swe[:, :, t], run.seasonal, run.w) for t in eachindex(run.time)]; label)
    lines!(ax2, run.time, [area_mean(Float64.(run.swe[:, :, t] .> SNOW_FREE_SWE), run.seasonal .& isfinite.(run.swe[:, :, t]), run.w) for t in eachindex(run.time)]; label)
end
axislegend(ax1, position = :lt)
linkxaxes!(ax1, ax2)
hidexdecorations!(ax1, grid = false)
save(joinpath(outdir, "snow_timeseries.png"), fig)
@info "Wrote summary.md, melt_out_maps.png, and snow_timeseries.png into $outdir"
