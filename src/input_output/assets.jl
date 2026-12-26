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
"""
struct ERA5LandMonthlyClimatology{grid} <: AbstractLandAsset end

ERA5LandMonthlyClimatology(resolution::AssetGrid = native) = ERA5LandMonthlyClimatology{resolution}()

artifact_name(::ERA5LandMonthlyClimatology{native}) = "era5-land-monthly-climatology"
native_grid(::ERA5LandMonthlyClimatology{native}) = RingGrids.FullClenshawGrid(900)

varnames(::ERA5LandMonthlyClimatology) = ["skt", "stl1", "src", "swvl1", "lai_lv", "lai_hv"]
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

RingGrids.Field(asset::AbstractLandAsset, name::String; kwargs...) = RingGrids.Field(CPU(), asset, name; kwargs...)
RingGrids.Field(arch, asset::AbstractLandAsset, name::String; kwargs...) = RingGrids.Field(arch, native_grid(asset), asset, name; kwargs...)
function RingGrids.Field(arch, grid::RingGrids.AbstractGrid, asset::AbstractLandAsset, name::String; kwargs...)
    data = on_architecture(arch, Matrix(load_asset(asset, name; kwargs...)))
    field = RingGrids.Field(on_architecture(arch, grid), size(data)[3:end]...)
    field .= reshape(data, :, size(data)[3:end]...)
    return field
end
