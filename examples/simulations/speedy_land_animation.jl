# Shared helpers for the coupled SpeedyWeather + Terrarium examples (`speedy_dry_land.jl` and
# `speedy_wet_land.jl`) that record surface fields during the run and animate their deviation from
# the centered daily mean, i.e. the diurnal cycle. Plotting anomalies rather than absolute values
# removes the mean state, so the animation highlights the land-atmosphere coupling over the day.
#
# This file is `include`d by those scripts and expects `Terrarium`, `Dates`, `Statistics`,
# `CairoMakie`, `GeoMakie`, `RingGrids`, and `SpeedyWeather` (as `Speedy`) to be loaded.

"""
SpeedyWeather callback that copies a set of fields to host memory every `interval` of simulated time.
`sample(vars, model)` must return a `NamedTuple` of host `Vector`s, one per recorded field.
"""
mutable struct SnapshotRecorder{F} <: Speedy.AbstractCallback
    "Function `(vars, model) -> NamedTuple` of host vectors"
    sample::F
    "Simulated time between snapshots"
    interval::Millisecond
    "Simulated time of the next snapshot"
    next_time::DateTime
    "Simulated times of the recorded snapshots"
    times::Vector{DateTime}
    "Recorded snapshots"
    snapshots::Vector{Any}
end

SnapshotRecorder(sample; interval::Period = Hour(1)) =
    SnapshotRecorder(sample, Millisecond(interval), DateTime(0), DateTime[], Any[])

function Speedy.initialize!(recorder::SnapshotRecorder, vars, model)
    empty!(recorder.times)
    empty!(recorder.snapshots)
    recorder.next_time = vars.prognostic.clock.time + recorder.interval
    return nothing
end

# Called after every time step; records the first step at or after each scheduled snapshot time.
function Speedy.callback!(recorder::SnapshotRecorder, vars, model)
    time = vars.prognostic.clock.time
    if time >= recorder.next_time
        push!(recorder.times, time)
        push!(recorder.snapshots, recorder.sample(vars, model))
        recorder.next_time += recorder.interval
    end
    return nothing
end

Speedy.finalize!(::SnapshotRecorder, args...) = nothing

"""
Stacks the recorded snapshots of the field `name` into a (point, time) matrix.
"""
snapshot_matrix(recorder::SnapshotRecorder, name::Symbol) = reduce(hcat, [getproperty(snapshot, name) for snapshot in recorder.snapshots])

"""
Deviation of each column (snapshot) of `X` from its centered daily mean over `snapshots_per_day`
snapshots. For an even number of snapshots per day, the window spans one day exactly with half
weights at both ends (trapezoidal rule), so a periodic diurnal cycle averages out. Only snapshots
with a complete window are returned, together with their indices.
"""
function centered_daily_anomaly(X::AbstractMatrix{NF}, snapshots_per_day::Integer) where {NF}
    half = snapshots_per_day ÷ 2
    window_length = iseven(snapshots_per_day) ? 2half + 1 : snapshots_per_day
    weights = ones(NF, window_length)
    if iseven(snapshots_per_day)
        weights[1] = weights[end] = NF(1 // 2)
    end
    weights ./= sum(weights)
    valid = (half + 1):(size(X, 2) - window_length + half + 1)
    anomalies = similar(X, size(X, 1), length(valid))
    for (n, i) in enumerate(valid)
        window = view(X, :, (i - half):(i - half + window_length - 1))
        anomalies[:, n] .= view(X, :, i) .- window * weights
    end
    return anomalies, valid
end

"""
Interpolates the ring-ordered `data` (point, time) on `ring_grid` onto the corresponding full grid.
Returns the longitudes (shifted to -180...180°E), the latitudes (ascending), and a (lon, lat, time) array.
"""
function to_lonlat(data::AbstractMatrix, ring_grid::RingGrids.AbstractGrid)
    ring_grid = on_architecture(CPU(), ring_grid)
    field = RingGrids.Field(data, ring_grid)
    full_grid = RingGrids.full_grid_type(ring_grid)(ring_grid.nlat_half)
    full_field = RingGrids.interpolate(full_grid, field)
    lond = RingGrids.get_lond(full_field)
    latd = RingGrids.get_latd(full_field)
    values = reshape(Array(full_field.data), length(lond), length(latd), :)
    lond_shifted = mod.(lond .+ 180, 360) .- 180
    lon_order = sortperm(lond_shifted)
    lat_order = sortperm(latd)
    return lond_shifted[lon_order], latd[lat_order], values[lon_order, lat_order, :]
end

"""
Converts the land-column `data` (column, time) on `land_grid` to (lon, lat, time) via [`to_lonlat`](@ref).
Ocean points are set to zero before the interpolation, so that coastal land cells are kept, and are
masked with `NaN` afterwards wherever the interpolated land mask is below one half.
"""
function land_to_lonlat(data::AbstractMatrix, land_grid::ColumnRingGrid)
    land_grid = on_architecture(CPU(), land_grid)
    ring_data = RingGrids.Field(CPU(), data, land_grid; fill_value = 0).data
    lon, lat, values = to_lonlat(ring_data, land_grid.rings)
    mask = RingGrids.Field(CPU(), ones(eltype(data), size(data, 1), 1), land_grid; fill_value = 0).data
    _, _, mask_values = to_lonlat(mask, land_grid.rings)
    ocean = view(mask_values, :, :, 1) .< 1 // 2
    for frame in axes(values, 3)
        view(values, :, :, frame)[ocean] .= NaN
    end
    return lon, lat, values
end

"""
Symmetric color range around zero covering the given `quantile` of the absolute finite values,
so that a few extreme values do not wash out the rest of the panel.
"""
function symmetric_range(values; quantile = 0.995)
    finite_values = filter(isfinite, abs.(vec(values)))
    limit = Statistics.quantile(finite_values, quantile)
    return (-limit, limit)
end

"""
Records an animation of the `panels` matrix (rows × columns) to `path`. Each panel is a `NamedTuple`
with fields `title`, `values` (lon, lat, frame), `colormap`, and `label` (colorbar), plotted with
coastlines and cropped to `latitude_limits` (excluding Antarctica by default).
"""
function animate_panels(path, lon, lat, times, panels::AbstractMatrix; framerate = 24, latitude_limits = (-60, 90))
    nrows, ncols = size(panels)
    coastlines = GeoMakie.coastlines()
    frame = Observable(1)
    figure = Figure(size = (720 * ncols, 330 * nrows + 60), fontsize = 16)
    for row in 1:nrows, col in 1:ncols
        panel = panels[row, col]
        ax = Axis(
            figure[row, 2col - 1];
            title = panel.title,
            xticks = -180:60:180,
            yticks = -60:30:90,
            xtickformat = values -> ["$(round(Int, value))°" for value in values],
            ytickformat = values -> ["$(round(Int, value))°" for value in values],
        )
        values = @lift panel.values[:, :, $frame]
        colorrange = symmetric_range(panel.values)
        hm = heatmap!(ax, lon, lat, values; panel.colormap, colorrange, nan_color = :transparent)
        lines!(ax, coastlines; color = :black, linewidth = 0.6)
        limits!(ax, -180, 180, latitude_limits...)
        Colorbar(figure[row, 2col], hm; label = panel.label)
    end
    time_label = @lift Dates.format(times[$frame], "yyyy-mm-dd HH:MM") * " UTC"
    Label(figure[0, :], time_label; fontsize = 18)
    Makie.record(figure, path, eachindex(times); framerate) do i
        frame[] = i
    end
    @info "Wrote $path ($(length(times)) frames)"
    return path
end
