"""
    $TYPEDEF

Properties:
$TYPEDFIELDS
"""
@kwdef struct PrescribedAlbedo{NF} <: AbstractAlbedo{NF} end

PrescribedAlbedo(::Type{NF}) where {NF} = PrescribedAlbedo{NF}()

variables(::PrescribedAlbedo) = (
    input(:albedo, Surface(XY()), bounds = UnitInterval, desc = "Surface albedo, i.e. ratio of outgoing to incoming shortwave radiation [-]"),
    input(:emissivity, Surface(XY()), bounds = UnitInterval, desc = "Surface emissivity, i.e. efficiency of longwave emission [-]"),
)

"""
    $TYPEDEF

Properties:
$TYPEDFIELDS
"""
@parameterized @kwdef struct ConstantAlbedo{NF} <: AbstractAlbedo{NF}
    "Surface albedo, i.e. ratio of outgoing to incoming shortwave radiation"
    @param albedo::NF = 0.3 (bounds = UnitInterval,)

    "Surface emissivity, i.e. fraction of thermal radiation emitted from the surface"
    @param emissivity::NF = 0.97 (bounds = UnitInterval,)
end

ConstantAlbedo(::Type{NF}; kwargs...) where {NF} = ConstantAlbedo{NF}(; kwargs...)

"""
    $TYPEDSIGNATURES

Return the surface albedo at grid point `i, j`.
"""
@inline albedo(i, j, grid, fields, albedo::ConstantAlbedo) = albedo.albedo

"""
    $TYPEDSIGNATURES

Return the surface emissivity at grid point `i, j`.
"""
@inline emissivity(i, j, grid, fields, albedo::ConstantAlbedo) = albedo.emissivity

"""
    $TYPEDEF

Diagnosed surface albedo and emissivity. The snow-free surface blends bare ground and vegetation,
`αˢᶠ = (1 − f_veg)·α_bg + f_veg·α_veg`, where `f_veg` is the vegetated area fraction of the optional
vegetation component (zero without vegetation). The snow-covered surface blends snow and vegetation,
`αˢⁿ = (1 − f_veg)·α_snow + f_veg·α_veg`, since the canopy is assumed to stay above the snow and mask it.
The emissivity is treated likewise. See the methods of [`compute_albedo`](@ref) for [`SnowFree`](@ref) and [`SnowCovered`](@ref).

The grid-cell values computed in [`compute_auxiliary!`](@ref) and stored in `albedo` and `emissivity`
are the area-weighted blend `α = (1 − f_snow)·αˢᶠ + f_snow·αˢⁿ`, where `f_snow` is the snow-covered area
fraction of the optional snow component passed to `compute_auxiliary!` (zero without snow). With snow, the
tile values `αˢᶠ` and `αˢⁿ` (and the emissivities) are also stored in the `albedo` and `emissivity` of the
`snow_free` and `snow` tile namespaces, from which the surface energy balance of each tile reads them.

The background albedo of bare ground varies linearly with the moisture of the uppermost soil layer
between a dry and a wet value, `α_bg = α_dry + (α_wet − α_dry)·w`, where the relative ground wetness
`w = clamp((θ₁ − θ_res) / (θ_fc − θ_res), 0, 1)` is the liquid water content `θ₁` of the uppermost soil
layer relative to the residual water content `θ_res` and the field capacity `θ_fc`. Without a soil
component (`nothing`), the dry value is used. The dry and wet albedos and the ground emissivity are
spatially constant parameters; the ground emissivity does not (yet) depend on soil moisture.

Properties:
$TYPEDFIELDS
"""
@parameterized @kwdef struct DiagnosticAlbedo{NF} <: AbstractAlbedo{NF}
    "Albedo of dry bare ground"
    @param dry_ground_albedo::NF = 0.3 (bounds = UnitInterval,)

    "Albedo of wet bare ground"
    @param wet_ground_albedo::NF = 0.15 (bounds = UnitInterval,)

    "Emissivity of bare ground"
    @param ground_emissivity::NF = 0.97 (bounds = UnitInterval,)
end

DiagnosticAlbedo(::Type{NF}; kwargs...) where {NF} = DiagnosticAlbedo{NF}(; kwargs...)

variables(::DiagnosticAlbedo) = (
    auxiliary(:albedo, Surface(XY()), bounds = UnitInterval, desc = "Diagnosed surface albedo [-]"),
    auxiliary(:emissivity, Surface(XY()), bounds = UnitInterval, desc = "Diagnosed surface emissivity [-]"),
)

"""
    $TYPEDSIGNATURES

Diagnose the blended surface albedo and emissivity, weighting the bare-ground, vegetation, and snow
values by the vegetated area fraction of the optional `vegetation` component and the snow-covered area
fraction of the optional `snow` component. The bare-ground albedo depends on the moisture of the
uppermost layer of the optional `soil` component.
"""
function compute_auxiliary!(
        state, grid,
        albedo::DiagnosticAlbedo,
        soil::Optional{AbstractSoil} = nothing,
        vegetation::Optional{AbstractVegetation} = nothing,
        snow::Optional{AbstractSnow} = nothing,
        args...
    )
    out = auxiliary_fields(state, albedo)
    fields = get_fields(state, albedo, soil, vegetation, snow; except = out)
    launch!(grid, XY, compute_albedo_kernel!, out, fields, albedo, soil, vegetation, snow)
    return nothing
end

"""
    $TYPEDSIGNATURES

Diagnose the albedo and emissivity of the snow-free and snow-covered surface `tiles` (see the methods of
[`compute_albedo`](@ref) for [`SnowFree`](@ref) and [`SnowCovered`](@ref)) together with their grid-cell
(root) blend in a single launch, storing the tile values in the `albedo` and `emissivity` of the tile
namespaces `snow_free` and `snow` and the blend at the root (see [`compute_albedo!`](@ref)).
"""
function compute_auxiliary!(
        state, grid,
        albedo::DiagnosticAlbedo,
        tiles::Tuple{SnowFree, SnowCovered},
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::AbstractSnow,
        args...
    )
    root_out = auxiliary_fields(state, albedo)
    tile_out = (
        snow_free = auxiliary_fields(state, SnowFree(), albedo),
        snow = auxiliary_fields(state, SnowCovered(), albedo),
    )
    out = merge(root_out, tile_out)
    fields = get_fields(state, albedo, soil, vegetation, snow; except = root_out)
    launch!(grid, XY, compute_albedo_kernel!, out, fields, tiles, albedo, soil, vegetation, snow)
    return nothing
end

# Kernel functions

"""
    $TYPEDSIGNATURES

Compute the albedo of bare ground, `α_bg = α_dry + (α_wet − α_dry)·w`, from the dry and wet ground albedos and
the relative wetness `w = clamp((θ₁ − θ_res) / (θ_fc − θ_res), 0, 1)` of the uppermost layer of the `soil`
component (see [`relative_saturation`](@ref)). `w` is zero for dry ground and one for ground at or above field
capacity (not full saturation). Without a soil component, the ground is treated as dry.
"""
@propagate_inbounds function compute_ground_albedo(i, j, grid, fields, albedo::DiagnosticAlbedo, soil::AbstractSoil)
    ground_grid = ground_domain(grid)
    strat = get_stratigraphy(soil)
    hydrology = get_hydrology(soil)
    bgc = get_biogeochemistry(soil)
    (; θw, θres, θfc) = soil_water_content(i, j, ground_grid.Nz, grid, fields, strat, hydrology, bgc)
    w = relative_saturation(θw, θres, θfc)
    α_dry = albedo.dry_ground_albedo
    α_wet = albedo.wet_ground_albedo
    α_bg = α_dry + (α_wet - α_dry) * w
    return α_bg
end

# without soil, the ground is treated as dry
@inline compute_ground_albedo(i, j, grid, fields, albedo::DiagnosticAlbedo, ::Nothing) = albedo.dry_ground_albedo

"""
    $TYPEDSIGNATURES

Compute the albedo and emissivity `(α, ϵ)` of the snow-free tile at `i, j` as the blend of bare ground
and vegetation weighted by the vegetated area fraction `f_veg` of the optional `vegetation` component,
`α = (1 − f_veg)·α_bg + f_veg·α_veg` (and likewise for the emissivity), where the bare-ground albedo `α_bg`
depends on the moisture of the uppermost layer of the optional `soil` component (see
[`compute_ground_albedo`](@ref)).

This is the method for the snow-free tile ([`SnowFree`](@ref)), which is also the whole grid cell in
configurations without snow; it is not weighted by a snow-covered area fraction, and `snow` is not used.
"""
@propagate_inbounds function compute_albedo(
        i, j, grid, fields,
        ::SnowFree,
        albedo::DiagnosticAlbedo{NF},
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::Optional{AbstractSnow},
        args...
    ) where {NF}
    α₀ = compute_ground_albedo(i, j, grid, fields, albedo, soil)
    ϵ₀ = albedo.ground_emissivity
    f_veg = vegetation_area_fraction(i, j, grid, fields, vegetation)
    α_veg = compute_albedo(i, j, grid, fields, vegetation)
    ϵ_veg = compute_emissivity(i, j, grid, fields, vegetation)
    α = (1 - f_veg) * α₀ + f_veg * α_veg
    ϵ = (1 - f_veg) * ϵ₀ + f_veg * ϵ_veg
    return α, ϵ
end

"""
    $TYPEDSIGNATURES

Compute the albedo and emissivity `(α, ϵ)` of the snow-covered tile at `i, j` as the blend of snow and
vegetation weighted by the vegetated area fraction `f_veg` of the optional `vegetation` component,
`α = (1 − f_veg)·α_snow + f_veg·α_veg` (and likewise for the emissivity). The canopy over the vegetated
fraction stays above the snow and masks it, which limits the albedo of snow-covered forest.

This is the method for the snow-covered tile ([`SnowCovered`](@ref)); it is not weighted by the snow-covered
area fraction. The `soil` argument is accepted for a uniform call signature and is not used.
"""
@propagate_inbounds function compute_albedo(
        i, j, grid, fields,
        ::SnowCovered,
        albedo::DiagnosticAlbedo{NF},
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::AbstractSnow,
        args...
    ) where {NF}
    # TODO: this canopy masking is an interim measure. Short vegetation is buried by the snow and should
    # not mask it (this needs a burial fraction from the snow depth and the canopy height), and the shortwave
    # absorbed by the canopy currently enters the energy balance of the snow-covered tile, and thus the
    # snowmelt, rather than a canopy energy balance.
    α_snow = compute_albedo(i, j, grid, fields, snow)
    ϵ_snow = compute_emissivity(i, j, grid, fields, snow)
    f_veg = vegetation_area_fraction(i, j, grid, fields, vegetation)
    α_veg = compute_albedo(i, j, grid, fields, vegetation)
    ϵ_veg = compute_emissivity(i, j, grid, fields, vegetation)
    α = (1 - f_veg) * α_snow + f_veg * α_veg
    ϵ = (1 - f_veg) * ϵ_snow + f_veg * ϵ_veg
    return α, ϵ
end

"""
    $TYPEDSIGNATURES

Compute the grid-cell albedo and emissivity `(α, ϵ)` at `i, j` with a `snow` component: the snow-free and
snow-covered tile values (the methods of this function for [`SnowFree`](@ref) and [`SnowCovered`](@ref))
are weighted by the snow-covered area fraction
`f_snow`, `α = (1 − f_snow)·αˢᶠ + f_snow·αˢⁿ` (and likewise for the emissivity).
"""
@propagate_inbounds function compute_albedo(
        i, j, grid, fields,
        albedo::DiagnosticAlbedo{NF},
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::AbstractSnow,
        args...
    ) where {NF}
    # Blend the tile values by the snow-covered area fraction
    f_snow = snow_cover_fraction(i, j, grid, fields, snow)
    α_sf, ϵ_sf = compute_albedo(i, j, grid, fields, SnowFree(), albedo, soil, vegetation, snow)
    α_sn, ϵ_sn = compute_albedo(i, j, grid, fields, SnowCovered(), albedo, soil, vegetation, snow)
    α_eff = (1 - f_snow) * α_sf + f_snow * α_sn
    ϵ_eff = (1 - f_snow) * ϵ_sf + f_snow * ϵ_sn
    return α_eff, ϵ_eff
end

"""
    $TYPEDSIGNATURES

Compute the grid-cell albedo and emissivity `(α, ϵ)` at `i, j` without snow, i.e. the snow-free tile
values ([`SnowFree`](@ref)).
"""
@propagate_inbounds compute_albedo(
    i, j, grid, fields,
    albedo::DiagnosticAlbedo,
    soil::Optional{AbstractSoil},
    vegetation::Optional{AbstractVegetation},
    snow::Nothing,
    args...
) = compute_albedo(i, j, grid, fields, SnowFree(), albedo, soil, vegetation, snow)

"""
    $TYPEDSIGNATURES

Compute the grid-cell albedo and emissivity (see [`compute_albedo`](@ref)) and store them into the
auxiliary output fields `out`.
"""
@propagate_inbounds function compute_albedo!(
        out, i, j, grid, fields,
        albedo::DiagnosticAlbedo,
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::Optional{AbstractSnow},
        args...
    )
    α, ϵ = compute_albedo(i, j, grid, fields, albedo, soil, vegetation, snow)
    out.albedo[i, j, end] = α
    out.emissivity[i, j, end] = ϵ
    return nothing
end

"""
    $TYPEDSIGNATURES

Compute the albedo and emissivity of the snow-free and snow-covered `tiles` at `i, j` (see the methods of
[`compute_albedo`](@ref) for [`SnowFree`](@ref) and [`SnowCovered`](@ref)) and store them in the tile
outputs `out.snow_free` and `out.snow`, together with the grid-cell blend `α = f·αˢⁿ + (1 − f)·αˢᶠ` (and
likewise for the emissivity) for the snow-covered area fraction `f` at the root of `out`.
"""
@propagate_inbounds function compute_albedo!(
        out, i, j, grid, fields,
        tiles::Tuple{SnowFree, SnowCovered},
        albedo::DiagnosticAlbedo,
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::AbstractSnow,
        args...
    )
    f = snow_cover_fraction(i, j, grid, fields, snow)
    α_sf, ϵ_sf = compute_albedo(i, j, grid, fields, SnowFree(), albedo, soil, vegetation, snow)
    α_sn, ϵ_sn = compute_albedo(i, j, grid, fields, SnowCovered(), albedo, soil, vegetation, snow)
    # Grid-cell blend f·Xˢⁿ + (1 − f)·Xˢᶠ
    α = weighted_mean(f, α_sn, α_sf)
    ϵ = weighted_mean(f, ϵ_sn, ϵ_sf)
    out.snow_free.albedo[i, j, end] = α_sf
    out.snow_free.emissivity[i, j, end] = ϵ_sf
    out.snow.albedo[i, j, end] = α_sn
    out.snow.emissivity[i, j, end] = ϵ_sn
    out.albedo[i, j, end] = α
    out.emissivity[i, j, end] = ϵ
    return nothing
end

# Kernels

@kernel inbounds = true function compute_albedo_kernel!(out, grid, fields, args::Vararg{Any, N}) where {N}
    i, j = @index(Global, NTuple)
    compute_albedo!(out, i, j, grid, fields, args...)
end
