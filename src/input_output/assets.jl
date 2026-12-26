# File formats
abstract type FileFormat end
struct NetCDF <: FileFormat end

@enum AssetGrid native T32 T128 N72

"""$(TYPEDSIGNATURES)
File extension (including the leading dot) used by files of the given [`FileFormat`](@ref).
"""
file_extension(::NetCDF) = ".nc"

# Asset types

"""
    $TYPEDEF

Lightweight base type for Terrarium land data assets.
"""
abstract type AbstractLandAsset end

"""
    $TYPEDEF

Time-invariant spatial fields from ERA5-Land at the native 0.1° x 0.1° resolution. The fields have no time
dimension; the time stamp of each field in the source data is stored in its `valid_time` attribute.

| Variable | Description | Units |
|:---------|:------------|:------|
| `glm`  | Glacier mask | fraction (0–1) |
| `cl`   | Lake cover | fraction (0–1) |
| `cvh`  | High vegetation cover | fraction (0–1) |
| `cvl`  | Low vegetation cover | fraction (0–1) |
| `lshf` | Lake shape factor | dimensionless |
| `dl`   | Lake total depth | m |
| `z`    | Surface geopotential (orography × g) | m²/s² |
| `lsm`  | Land-sea mask (fraction of land) | fraction (0–1) |
| `slt`  | Soil type | categorical index |
| `tvh`  | Type of high vegetation | categorical index |
| `tvl`  | Type of low vegetation | categorical index |
"""
struct ERA5LandInvariants <: AbstractLandAsset end

artifact_name(::ERA5LandInvariants) = "era5-land-invariants"
varnames(::ERA5LandInvariants) = ["glm", "cl", "cvh", "cvl", "lshf", "dl", "z", "lsm", "slt", "tvh", "tvl"]
format(::ERA5LandInvariants) = NetCDF()
native_grid(::ERA5LandInvariants) = RingGrids.FullClenshawGrid(900)
data_indices(::ERA5LandInvariants) = (:, :)

"""
    $TYPEDEF

Leaf area index daily climatology for 1980-2010 from ERA5-Land at the native 0.1° x 0.1° resolution.

| Variable | Description | Units |
|:---------|:------------|:------|
| `lai_lv` | Leaf area index, low vegetation | m²/m² |
| `lai_hv` | Leaf area index, high vegetation | m²/m² |
"""
struct ERA5LandDailyLeafAreaIndex{grid} <: AbstractLandAsset end

ERA5LandDailyLeafAreaIndex(resolution::AssetGrid = native) = ERA5LandDailyLeafAreaIndex{resolution}()

artifact_name(::ERA5LandDailyLeafAreaIndex{native}) = "era5-land-leaf-area-index"
native_grid(::ERA5LandDailyLeafAreaIndex{native}) = RingGrids.FullClenshawGrid(900)

artifact_name(::ERA5LandDailyLeafAreaIndex{N72}) = "era5-land-leaf-area-index-N72"
native_grid(::ERA5LandDailyLeafAreaIndex{N72}) = RingGrids.FullGaussianGrid(72)

varnames(::ERA5LandDailyLeafAreaIndex) = ["lai_lv", "lai_hv"]
format(::ERA5LandDailyLeafAreaIndex) = NetCDF()
data_indices(::ERA5LandDailyLeafAreaIndex) = (:, :, :)

# Deprecated name of `ERA5LandDailyLeafAreaIndex`; the macro also exports the old name.
Base.@deprecate_binding ERA5LandLeafAreaIndex ERA5LandDailyLeafAreaIndex

"""
    $TYPEDEF

Monthly climatology for 1980-2010 of ERA5-Land monthly mean surface variables at the native 0.1° x 0.1°
resolution, with one record per calendar month (January to December).

| Variable | Description | Units |
|:---------|:------------|:------|
| `skt`    | Skin temperature | K |
| `stl1`   | Soil temperature level 1 (0–7 cm) | K |
| `src`    | Skin reservoir content | m of water equivalent |
| `swvl1`  | Volumetric soil water layer 1 (0–7 cm) | m³/m³ |
| `lai_lv` | Leaf area index, low vegetation | m²/m² |
| `lai_hv` | Leaf area index, high vegetation | m²/m² |
| `fal`    | Forecast albedo | fraction (0–1) |
"""
struct ERA5LandMonthlyClimatology{grid} <: AbstractLandAsset end

ERA5LandMonthlyClimatology(resolution::AssetGrid = native) = ERA5LandMonthlyClimatology{resolution}()

artifact_name(::ERA5LandMonthlyClimatology{native}) = "era5-land-monthly-climatology"
native_grid(::ERA5LandMonthlyClimatology{native}) = RingGrids.FullClenshawGrid(900)

varnames(::ERA5LandMonthlyClimatology) = ["skt", "stl1", "src", "swvl1", "lai_lv", "lai_hv", "fal"]
format(::ERA5LandMonthlyClimatology) = NetCDF()
data_indices(::ERA5LandMonthlyClimatology) = (:, :, :)

"""
    $TYPEDEF

One year of ERA5-Land hourly meterological variables regridded to approximately 1° x 1° resolution (72 Gaussian rings).

| Variable | Description | Units |
|:---------|:------------|:------|
| `t2m`  | 2 metre air temperature | K |
| `d2m`  | 2 metre dewpoint temperature | K |
| `tp`   | Total precipitation | m |
| `sf`   | Snowfall (water equivalent) | m |
| `sp`   | Surface pressure | Pa |
| `ssrd` | Surface solar (shortwave) radiation downwards | J/m² |
| `strd` | Surface thermal (longwave) radiation downwards | J/m² |
| `u10`  | 10 metre eastward (U) wind component | m/s |
| `v10`  | 10 metre northward (V) wind component | m/s |
"""
struct ERA5LandForcings <: AbstractLandAsset end

artifact_name(::ERA5LandForcings) = "era5-land-forcings-N72"
varnames(::ERA5LandForcings) = ["t2m", "d2m", "tp", "sf", "sp", "ssrd", "strd", "u10", "v10"]
format(::ERA5LandForcings) = NetCDF()
native_grid(::ERA5LandForcings) = RingGrids.FullGaussianGrid(72)
data_indices(::ERA5LandForcings) = (:, :, :)

"""
    $TYPEDSIGNATURES

Duration of each time record of a time-varying `asset`, used by [`TimeAverage`](@ref).
"""
record_duration(asset::AbstractLandAsset) = error("$(typeof(asset)) does not define a record duration")
record_duration(::ERA5LandDailyLeafAreaIndex) = Day(1)
record_duration(::ERA5LandMonthlyClimatology) = Month(1)
record_duration(::ERA5LandForcings) = Hour(1)

"""
    $TYPEDEF

Asset wrapper that averages the time records of a time-varying `asset` over consecutive blocks of length `period`.
For example, `TimeAverage(ERA5LandMonthlyClimatology(), Year(1))` gives the annual mean of the monthly climatology,
and `TimeAverage(ERA5LandMonthlyClimatology(), Month(3))` its four seasonal (January–March, April–June, ...) means.
When the average consists of a single block, the time dimension is dropped.

The `period` must be an exact multiple of the duration of the records of `asset` (see `record_duration`), and the
number of records must be divisible by the number of records per block. A wrapped asset can be loaded like any
other, e.g. `RingGrids.Field(CPU(), grid, TimeAverage(ERA5LandMonthlyClimatology(), Year(1)), "stl1")`.

$TYPEDFIELDS
"""
struct TimeAverage{A <: AbstractLandAsset, P <: Period} <: AbstractLandAsset
    "Wrapped time-varying asset"
    asset::A

    "Length of the averaging period"
    period::P
end

artifact_name(average::TimeAverage) = artifact_name(average.asset)
varnames(average::TimeAverage) = varnames(average.asset)
format(average::TimeAverage) = format(average.asset)
native_grid(average::TimeAverage) = native_grid(average.asset)
data_indices(average::TimeAverage) = data_indices(average.asset)

"""
    $TYPEDSIGNATURES

Number of time records of the wrapped asset in each averaging block of the [`TimeAverage`](@ref) `average`.
"""
function records_per_period(average::TimeAverage)
    record = record_duration(average.asset)
    period = try
        convert(typeof(record), average.period)
    catch
        throw(ArgumentError("averaging period $(average.period) is not an exact multiple of the record duration $record"))
    end
    nrecords = Dates.value(period) ÷ Dates.value(record)
    nrecords * record == period || throw(ArgumentError("averaging period $(average.period) is not an exact multiple of the record duration $record"))
    return nrecords
end

"""
    $TYPEDSIGNATURES

Load the variable `name` of the asset wrapped by `average` and average its time records (the third dimension) over
consecutive blocks of [`records_per_period`](@ref) records. Returns an `Array` with dimensions (x, y, block), or
(x, y) if there is only one block.
"""
function load_asset(average::TimeAverage, name::String; NF = Float32, fill_value = NF(NaN))
    # convert explicitly: materializing a lazily loaded raster can give an `Array{Any}`
    data = NF.(Array(load_asset(average.asset, name; NF, fill_value)))
    ndims(data) == 3 || throw(ArgumentError("expected data with dimensions (x, y, time), got $(ndims(data)) dimensions"))
    return block_average(data, records_per_period(average))
end

"""
    $TYPEDSIGNATURES

Average the array `data` with dimensions (x, y, time) over consecutive blocks of `blocksize` time records. Returns
an array with dimensions (x, y, block), or (x, y) if there is only one block.
"""
function block_average(data::AbstractArray{NF, 3}, blocksize::Integer) where {NF}
    nx, ny, nrecords = size(data)
    nrecords % blocksize == 0 || throw(ArgumentError("$nrecords time records cannot be divided into blocks of $blocksize records"))
    nblocks = nrecords ÷ blocksize
    blocks = reshape(data, nx, ny, blocksize, nblocks)
    averages = dropdims(sum(blocks; dims = 3); dims = 3) ./ NF(blocksize)
    return nblocks == 1 ? dropdims(averages; dims = 3) : averages
end

# get_asset

"""
    $TYPEDSIGNATURES

Download (if necessary) the given `asset` and return the path to its data file within the installed
artifact directory. The artifact is installed via [`get_artifact`](@ref) and the data file is located
by its [`file_extension`](@ref). Reading the file is left to the caller; use [`load_asset`](@ref) to
read a variable into a data `Field` wrapped on the asset's `native_grid`.
"""
function get_asset(asset::AbstractLandAsset)
    artifact_dir = get_artifact(artifact_name(asset))
    fmt = format(asset)
    path = locate_asset_file(artifact_dir, fmt)
    return path
end

"""
    $TYPEDSIGNATURES

Download (if necessary) the given `asset` via [`get_asset`](@ref) and read the variable `name`
from its data file, returning a suitable Array-type based on the asset's file format. The asset's
`indices` are applied when reading (e.g. to select a single time record), and `fill_value`
replaces missing data; it defaults to `NF(NaN)`.

The underlying read is dispatched to an I/O extension based on the asset's [`format`](@ref); load
Rasters.jl and NCDatasets.jl to enable reading NetCDF and other raster files.
"""
function load_asset(asset::AbstractLandAsset, name::String; NF = Float32, fill_value = NF(NaN))
    path = get_asset(asset)
    fmt = format(asset)
    grid = native_grid(asset)
    return load_asset(path, name, grid, fmt, NF; indices = data_indices(asset), fill_value)
end

"""
    load_asset(path, name, fmt, ::Type{NF}; indices, fill_value) where {NF}

Dispatch implemented by I/O backends which reads variable `name` from the asset file at `path`.
"""
load_asset(path, name, fmt::FileFormat, ::Type{NF}; kwargs...) where {NF} = error("no extension loaded that handles $fmt; did you call `using Rasters`?")

"""
    $TYPEDSIGNATURES

Locate the single data file of the given `format` within an installed artifact directory `dir`,
searching recursively. Errors unless exactly one matching file is found.
"""
function locate_asset_file(dir::String, format::FileFormat)
    ext = file_extension(format)
    matches = String[]
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ext) && push!(matches, joinpath(root, file))
        end
    end
    length(matches) == 1 || error("expected exactly one '$ext' file in artifact directory $dir, found $(length(matches))")
    return only(matches)
end

"""
    $TYPEDSIGNATURES

Retrieve the path to the artifact with the given `name`. Throws an `AssertionError` if no artifact with `name` exists in `Artifacts.toml`.
"""
function get_artifact(name::String)
    project_root = pkgdir(Terrarium)
    # fallback to @__DIR__ if pkgdir fails
    project_root = isnothing(project_root) ? (@__DIR__) : project_root
    artifact_toml = joinpath(project_root, "Artifacts.toml")
    # Check if the artifact already exists in the TOML
    hash = Pkg.Artifacts.artifact_hash(name, artifact_toml)
    @assert !isnothing(hash) "no artifact with name $name found"
    Pkg.Artifacts.ensure_artifact_installed(name, artifact_toml)
    return Pkg.Artifacts.artifact_path(hash)
end


# Loading assets into RingGrids fields

RingGrids.Field(asset::AbstractLandAsset, name::String; kwargs...) = RingGrids.Field(CPU(), asset, name; kwargs...)
RingGrids.Field(arch, asset::AbstractLandAsset, name::String; kwargs...) = RingGrids.Field(arch, native_grid(asset), asset, name; kwargs...)

"""
    $TYPEDSIGNATURES

Load the variable `name` of `asset` into a `RingGrids.Field` on the target ring `grid` on architecture `arch`.
The `grid` defaults to the [`native_grid`](@ref) of the asset, in which case the data is copied directly.
Otherwise the data is regridded with [`regrid_ignoring_nan`](@ref), which ignores undefined (NaN) points, e.g. over
the ocean. Points that remain undefined after regridding are set to `fill_value`, which defaults to `NF(NaN)`. Any
dimensions of the data beyond the horizontal ones (e.g. time) become additional dimensions of the field.

Regridding is performed on the CPU, and the result is then moved to `arch`.
"""
function RingGrids.Field(
        arch,
        grid::RingGrids.AbstractGrid,
        asset::AbstractLandAsset,
        name::String;
        NF = Float32,
        fill_value = NF(NaN)
    )
    # convert explicitly: materializing a lazily loaded raster can give an `Array{Any}`
    data = NF.(Array(load_asset(asset, name; NF, fill_value = NF(NaN))))
    source = RingGrids.Field(reshape(data, :, size(data)[3:end]...), native_grid(asset))
    target = regrid_ignoring_nan(on_architecture(CPU(), grid), source)
    replace!(x -> isnan(x) ? NF(fill_value) : x, target.data)
    return on_architecture(arch, target)
end

"""
    $TYPEDSIGNATURES

Regrid the `RingGrids.Field` `source` onto the ring grid `grid`, ignoring its NaN values (e.g. over the ocean); both
must be on the CPU. If the grids match, `source` is returned unchanged. If `grid` has fewer points than the grid of
`source`, it is averaged over each cell of `grid` with [`grid_cell_average_ignoring_nan`](@ref); otherwise it is
interpolated with `RingGrids.interpolate_ignoring_nan!`, which renormalizes the interpolation weights over the valid
neighbors. Points of `grid` without valid data are NaN.
"""
function regrid_ignoring_nan(grid::RingGrids.AbstractGrid, source::RingGrids.AbstractField)
    if grid == source.grid
        return source
    elseif RingGrids.get_npoints(grid) < RingGrids.get_npoints(source.grid)
        return grid_cell_average_ignoring_nan(grid, source)
    else
        target = RingGrids.Field(eltype(source), grid, size(source)[2:end]...)
        interpolator = RingGrids.interpolator(target, source)
        # interpolate_ignoring_nan! overwrites the NaNs of its input, so pass a copy
        return RingGrids.interpolate_ignoring_nan!(target, copy(source), interpolator)
    end
end

"""
    $TYPEDSIGNATURES

Average the `RingGrids.Field` `native` over each cell of the ring grid `rings`, ignoring its NaN values (e.g. over
the ocean): the values and a mask of the valid points are averaged separately with `RingGrids.grid_cell_average!`,
and the former is divided by the latter. Cells that contain no valid point of `native` are set to `fill_value`. Each
layer of `native` (its second dimension, e.g. the month) is averaged separately.

`native` must be on a full grid (e.g. `FullClenshawGrid`) that is finer than `rings`, so that every cell of `rings`
contains points of `native`; both are handled on the CPU, and the returned field lives on the CPU version of `rings`.
"""
function grid_cell_average_ignoring_nan(
        rings::RingGrids.AbstractGrid,
        native::RingGrids.AbstractField{NF};
        fill_value = NF(NaN)
    ) where {NF}
    native = on_architecture(CPU(), native)
    rings = on_architecture(CPU(), rings)
    nlayers = size(native, 2)
    output = RingGrids.Field(NF, rings, nlayers)
    for layer in 1:nlayers
        data = view(native.data, :, layer)
        valid = isfinite.(data)
        values_native = RingGrids.Field(ifelse.(valid, data, zero(NF)), native.grid)
        weights_native = RingGrids.Field(NF.(valid), native.grid)
        values = RingGrids.grid_cell_average!(RingGrids.Field(NF, rings), values_native)
        weights = RingGrids.grid_cell_average!(RingGrids.Field(NF, rings), weights_native)
        has_data = weights.data .> zero(NF)
        output.data[:, layer] .= ifelse.(has_data, values.data ./ ifelse.(has_data, weights.data, one(NF)), NF(fill_value))
    end
    # keep the trailing dimensions of the input, e.g. drop the layer dimension of a single-layer field
    return RingGrids.Field(reshape(output.data, :, size(native)[2:end]...), rings)
end

# Monthly climatology time series

"""
    $TYPEDSIGNATURES

Times (s) of the twelve monthly means of a monthly climatology, counted from January 1st: each monthly mean is
placed at the middle of its month, approximated by twelve equal months of a 365-day year, so that a cyclic series
built on these times has a period of exactly 365 days.
"""
monthly_climatology_times() = ((1:12) .- 1 // 2) .* (365days / 12)

"""
    $TYPEDSIGNATURES

Construct a cyclic, two-dimensional `FieldTimeSeries` on `grid` from the variable `name` of the ERA5-Land
monthly climatology `asset`, e.g. `FieldTimeSeries(ERA5LandMonthlyClimatology(), "lai_hv", grid)`.

The twelve monthly means are regridded onto the ring grid of `grid` while ignoring the undefined ocean points (see
the `RingGrids.Field` constructor for assets), so that coastal columns take their values from the land points
only; columns without ERA5-Land data are set to `fill_value`. The monthly means are placed at the middle of each
month (see [`monthly_climatology_times`](@ref)), interpolated linearly in time between them, and repeated every 365
days (`Cyclical()`). The times are in seconds since January 1st, so the series should be passed to an
[`InputSource`](@ref) with a `reftime` on January 1st, e.g.
`InputSource(fts; name = :leaf_area_index, reftime = DateTime(2024), domain = Terrarium.Canopy())`.

Linear interpolation between the monthly means does not preserve the mean of each month exactly, and the
mid-month times deviate from the calendar by up to about 1.5 days.
"""
function Oceananigans.FieldTimeSeries(
        asset::ERA5LandMonthlyClimatology,
        name::String,
        grid::ColumnRingGrid{NF};
        fill_value = NF(NaN),
        kwargs...
    ) where {NF}
    monthly = RingGrids.Field(CPU(), grid.rings, asset, name; NF, fill_value)
    return monthly_climatology_time_series(monthly, grid; kwargs...)
end

"""
    $TYPEDSIGNATURES

Build the cyclic `FieldTimeSeries` returned by `FieldTimeSeries(asset::ERA5LandMonthlyClimatology, name, grid)`
from the twelve monthly means in the `RingGrids.Field` `monthly` (dimensions grid point × month) on the ring grid of
`grid`. Additional keyword arguments (e.g. `domain`) are forwarded to the `FieldTimeSeries` constructor.
"""
function monthly_climatology_time_series(monthly::RingGrids.AbstractField, grid::ColumnRingGrid; kwargs...)
    @assert size(monthly, 2) == 12 "expected twelve monthly means, got $(size(monthly, 2))"
    return FieldTimeSeries(monthly, grid, monthly_climatology_times(); time_indexing = Cyclical(), kwargs...)
end
