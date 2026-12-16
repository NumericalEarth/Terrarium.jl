"""
    $TYPEDEF

Standard implementation of the surface energy balance (SEB) that computes the radiative,
turbulent, and ground energy fluxes at the surface. The SEB is also responsible for defining
and solving the so-called *skin temperature* (effective emission temperature of the land surface)
as well as the albedo.

Each flux group is an exchangeable sub-process with (at least) a `Prescribed` and a `Diagnosed`
implementation, so that any subset of the surface fluxes may be supplied externally. Note that the
type parameters are declared in the same order as the fields.
"""
struct SurfaceEnergyBalance{
        NF,
        SkinTemperature <: AbstractSkinTemperature{NF},
        RadiativeFluxes <: AbstractRadiativeFluxes{NF},
        TurbulentFluxes <: AbstractTurbulentFluxes{NF},
        GroundHeatFlux <: AbstractGroundHeatFlux{NF},
        Albedo <: AbstractAlbedo{NF},
    } <: AbstractSurfaceEnergyBalance{NF}
    "Scheme for determining the skin temperature"
    skin_temperature::SkinTemperature

    "Scheme for determining the net radiation budget"
    radiative_fluxes::RadiativeFluxes

    "Scheme for computing turbulent (sensible and latent) heat fluxes"
    turbulent_fluxes::TurbulentFluxes

    "Scheme for determining the ground heat flux"
    ground_heat_flux::GroundHeatFlux

    "Scheme for parameterizing surface albedo"
    albedo::Albedo
end

"""
    $TYPEDSIGNATURES

Construct a `SurfaceEnergyBalance` with number format `NF`. The defaults reproduce the standalone
land model configuration: an implicitly solved skin temperature with all surface fluxes diagnosed
internally.

Not every combination of `skin_temperature` and `ground_heat_flux` is valid; the supported
pairs are documented on the surface energy balance documentation page.
"""
function SurfaceEnergyBalance(
        ::Type{NF};
        radiative_fluxes::AbstractRadiativeFluxes = DiagnosedRadiativeFluxes(NF),
        turbulent_fluxes::AbstractTurbulentFluxes = DiagnosedTurbulentFluxes(NF),
        skin_temperature::AbstractSkinTemperature = ImplicitSkinTemperature(NF),
        ground_heat_flux::AbstractGroundHeatFlux = DiagnosedGroundHeatFlux(NF),
        albedo::AbstractAlbedo = DiagnosticAlbedo(NF)
    ) where {NF}
    return SurfaceEnergyBalance(skin_temperature, radiative_fluxes, turbulent_fluxes, ground_heat_flux, albedo)
end

"""
    PrescribedSurfaceEnergyBalance{NF, Albedo}

Type alias for a [`SurfaceEnergyBalance`](@ref) in which *all four* surface energy fluxes, i.e. the
skin temperature, the radiative fluxes, the turbulent fluxes, and the ground heat flux, are supplied
externally as input variables. This is the configuration used when an external coupler owns the
atmosphere-land interface and Terrarium should not re-close the surface energy budget itself.

The albedo is deliberately left free: with prescribed radiative fluxes it only feeds a computation
that is itself prescribed, so it is inert.

!!! warning
    With all fluxes prescribed, the residual identity `G = R_net + H + LE` is not enforced by
    construction. It is the caller's responsibility to supply a mutually consistent set of fluxes.
"""
const PrescribedSurfaceEnergyBalance{NF, Albedo} = SurfaceEnergyBalance{
    NF,
    <:PrescribedSkinTemperature{NF},
    <:PrescribedRadiativeFluxes{NF},
    <:PrescribedTurbulentFluxes{NF},
    <:PrescribedGroundHeatFlux{NF},
    Albedo,
}

"""
    $TYPEDSIGNATURES

Construct a [`PrescribedSurfaceEnergyBalance`](@ref) with number format `NF`.
"""
function PrescribedSurfaceEnergyBalance(::Type{NF}; albedo::AbstractAlbedo = ConstantAlbedo(NF)) where {NF}
    return SurfaceEnergyBalance(
        NF;
        skin_temperature = PrescribedSkinTemperature(NF),
        radiative_fluxes = PrescribedRadiativeFluxes(NF),
        turbulent_fluxes = PrescribedTurbulentFluxes(NF),
        ground_heat_flux = PrescribedGroundHeatFlux(NF),
        albedo
    )
end

variables(seb::SurfaceEnergyBalance) = tuplejoin(
    variables(seb.albedo),
    variables(seb.skin_temperature),
    variables(seb.radiative_fluxes),
    variables(seb.turbulent_fluxes),
    variables(seb.ground_heat_flux)
)

"""
    $TYPEDSIGNATURES

Variables of the surface energy balance on the snow-covered surface `tile`: its auxiliary variables (its skin
temperature, fluxes, albedo, and emissivity per unit snow-covered area, as on the snow-free tile by default)
and the auxiliary `snow_melt_energy_flux`, the surface-melt energy flux per unit snow-covered area in excess
of snow-top conduction (see [`compute_snow_melt_energy_flux!`](@ref)). The root variables keep their
grid-cell meaning (area-weighted over the tiles; see [`solve_surface_energy_balance!`](@ref)).
"""
function variables(::SnowCovered, seb::SurfaceEnergyBalance)
    melt_flux = auxiliary(
        :snow_melt_energy_flux,
        Surface(XY()),
        units = u"W/m^2",
        desc = "Surface-melt energy flux per unit snow-covered area in excess of snow-top conduction, positive upward (negative while melting)"
    )
    return (auxiliary_variables(variables(seb))..., melt_flux)
end

"""
    $TYPEDSIGNATURES

Variables of the surface energy balance coupled to a `snow` component, which splits each grid cell into a
snow-free and a snow-covered surface tile: the root variables of `seb` (see the one-argument `variables`),
followed by the namespaces `snow_free` and `snow` holding the variables of `seb` on each tile (see the
methods of [`variables`](@ref) with a surface tile). Without snow (`nothing`), these are just the root
variables of `seb`.
"""
variables(seb::SurfaceEnergyBalance, ::AbstractSnow) = (
    variables(seb)...,
    namespace(nameof(SnowFree()), variables(SnowFree(), seb)),
    namespace(nameof(SnowCovered()), variables(SnowCovered(), seb)),
)

"""
    $TYPEDSIGNATURES

With all surface fluxes prescribed, the coupler owns the surface energy balance, so the surface is not
split into tiles and the variables are those of `seb` alone, with or without snow. This method is needed
because `PrescribedSurfaceEnergyBalance` is a specialization of `SurfaceEnergyBalance`, whose method for a
snow component declares the tiles.
"""
variables(seb::PrescribedSurfaceEnergyBalance, ::AbstractSnow) = variables(seb)

"""
    $TYPEDSIGNATURES

With all surface fluxes prescribed, the surface energy balance is not split into tiles, so it has no
variables on either tile. These methods are needed
because `PrescribedSurfaceEnergyBalance` is a specialization of `SurfaceEnergyBalance`, whose variables are
replicated on the tiles otherwise.
"""
variables(::SnowFree, ::PrescribedSurfaceEnergyBalance) = ()
variables(::SnowCovered, ::PrescribedSurfaceEnergyBalance) = ()

# Tile dispatches of the state field accessors (see `get_fields` and `auxiliary_fields` in state_variables.jl)

"""
    $TYPEDSIGNATURES

Retrieves a single `NamedTuple` of `Field`s for evaluating kernel functions on the surface `tile`
(see [`SnowFree`](@ref) and [`SnowCovered`](@ref)). Kernel functions read tile variables by name (e.g.
`fields.skin_temperature` or `fields.albedo`), so a tile launch needs a single `fields` tuple in which
those names resolve to the fields of the tile namespace `nameof(tile)`, while shared
quantities (the atmospheric forcing, `ground_temperature`, the snow state, or the ground evaporation
resistance factor) still resolve to the root. This lets the unchanged kernel functions be evaluated per tile.

The returned tuple holds the non-tendency fields of `components` from the root of `state` (except those
named in `except`), merged with the auxiliary fields of the tile namespace (tiles declare no prognostic
variables). Tile fields
shadow root fields of the same name (e.g. `albedo` or `skin_temperature`), so that kernel functions see the
tile values of the tile variables and the shared root values of everything else.
"""
@inline function get_fields(state, tile::AbstractSurfaceTile, components...; except = (;))
    root_fields = get_fields(state, components...; except)
    tile_state = getproperty(state, nameof(tile))
    tile_fields = getfield(tile_state, :auxiliary)
    return merge(root_fields, tile_fields)
end

"""
    $TYPEDSIGNATURES

Retrieves the output `Field`s of the given `components` evaluated on the surface `tile`: the auxiliary fields
of `components` at the root of `state`, merged with the fields of their variables on the tile (see
[`variables`](@ref) with a surface tile) from the namespace `nameof(tile)`. Tile fields take precedence over
root fields of the same name, as in [`get_fields`](@ref) with a tile marker, so that the output resolves to
the tile for the tiled variables and to the root for the variables that do not differ between tiles (e.g. the
ground evaporation resistance factor).
"""
@inline function auxiliary_fields(state, tile::AbstractSurfaceTile, components...)
    root_fields = auxiliary_fields(state, components...)
    tile_vars = tuplejoin(fastmap(component -> variables(tile, component), components)...)
    tile_fields = get_fields(getproperty(state, nameof(tile)), tile_vars)
    return merge(root_fields, tile_fields)
end

""" $TYPEDSIGNATURES """
@inline function compute_auxiliary!(
        state, grid,
        seb::SurfaceEnergyBalance,
        soil::Optional{AbstractSoil} = nothing,
        vegetation::Optional{AbstractVegetation} = nothing,
        snow::Optional{AbstractSnow} = nothing,
        args...
    )
    # diagnose the (optionally soil-moisture-, vegetation-, and snow-aware) albedo
    compute_auxiliary!(state, grid, seb.albedo, soil, vegetation, snow)
    return nothing
end

"""
    $TYPEDSIGNATURES

With snow, diagnose the grid-cell (blended) albedo and emissivity as well as those of the snow-free and
snow-covered tiles, which the tile solves of [`solve_surface_energy_balance!`](@ref) read.
"""
@inline function compute_auxiliary!(
        state, grid,
        seb::SurfaceEnergyBalance,
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::AbstractSnow,
        args...
    )
    compute_auxiliary!(state, grid, seb.albedo, (SnowFree(), SnowCovered()), soil, vegetation, snow)
    return nothing
end

"""
    $TYPEDSIGNATURES

The prescribed surface energy balance is not split into tiles, so only the grid-cell albedo is diagnosed.
"""
@inline function compute_auxiliary!(
        state, grid,
        seb::PrescribedSurfaceEnergyBalance,
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::AbstractSnow,
        args...
    )
    compute_auxiliary!(state, grid, seb.albedo, soil, vegetation, snow)
    return nothing
end

""" $TYPEDSIGNATURES """
initialize!(state, grid, seb::SurfaceEnergyBalance, args...) = initialize!(state, grid, seb.skin_temperature, args...)

"""
    $TYPEDSIGNATURES

The prescribed surface energy balance is not split into tiles, so `snow` plays no role in its initialization.
"""
initialize!(state, grid, seb::PrescribedSurfaceEnergyBalance, ::AbstractSnow) = initialize!(state, grid, seb.skin_temperature)

"""
    $TYPEDSIGNATURES

Solve the surface energy balance for the skin temperature on `grid` based on the current atmospheric and
surface hydrology state. Without snow, the grid cell is a single (snow-free) surface whose skin temperature
and fluxes are stored in the root of `state`.
"""
function solve_surface_energy_balance!(
        state, grid,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology} = nothing,
        args...
    )
    out = auxiliary_fields(state, seb)
    fields = get_fields(state, seb, atmos, hydrology)
    launch!(grid, XY, solve_surface_energy_balance_kernel!, out, fields, SnowFree(), seb, constants, atmos, hydrology, nothing)
    return nothing
end

"""
    $TYPEDSIGNATURES

Solve the surface energy balance on `grid` with a `snow` component, which splits each grid cell into a
snow-free tile (area fraction `1 − f`) and a snow-covered tile (area fraction `f`, the snow-covered area
fraction), each with its own skin temperature and energy balance `R_net + H + LE = G`. Three kernels are
launched in order:

1. The snow-free tile (namespace `snow_free`) solves for `Tₛˢᶠ` with the ground conduction `Gˢᶠ` and the
   evapotranspiration latent heat flux, recomputes the evapotranspiration fluxes at `Tₛˢᶠ`, and stores its
   fluxes.
2. The snow-covered tile (namespace `snow`) solves for the unconstrained root `T̂ₛˢⁿ` with the snow conduction
   `Gˢⁿ` and the sublimation latent heat flux, limits it to the melting point, `Tₛˢⁿ = min(T̂ₛˢⁿ, 0 °C)`,
   recomputes the sublimation at `Tₛˢⁿ` (see [`compute_sublimation!`](@ref)), and stores its fluxes at `Tₛˢⁿ`,
   including `Gˢⁿ(Tₛˢⁿ)` in its `ground_heat_flux`, and its surface-melt energy flux
   `snow_melt_energy_flux = Q_top − Gˢⁿ` per unit snow-covered area (see [`compute_snow_melt_energy_flux!`](@ref)).
3. The aggregation writes the grid-cell (root) fields (see [`finalize_grid_surface_energy_balance!`](@ref)): the
   area-weighted fluxes, the snow-free `ground_heat_flux`, the snow-top flux `snow_surface_heat_flux = f·Q_top`
   with `Q_top = R_netˢⁿ + Hˢⁿ + LEˢⁿ` at `Tₛˢⁿ`, the grid-cell means `(1 − f)·Eˢᶠ` of the
   evapotranspiration fluxes of the snow-free tile and `f·E_subl` of the sublimation of the snow-covered tile
   (see [`compute_grid_evapotranspiration!`](@ref)), and the radiative skin temperature in `skin_temperature`.
"""
function solve_surface_energy_balance!(
        state, grid,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology},
        snow::AbstractSnow
    )
    # Snow-free tile
    out_snow_free = auxiliary_fields(state, SnowFree(), seb)
    fields_snow_free = get_fields(state, SnowFree(), seb, atmos, hydrology, snow)
    launch!(grid, XY, solve_surface_energy_balance_kernel!, out_snow_free, fields_snow_free, SnowFree(), seb, constants, atmos, hydrology, snow)
    # Snow-covered tile; the sublimation is recomputed at its solved skin temperature
    out_snow = merge(
        auxiliary_fields(state, SnowCovered(), seb),
        auxiliary_fields(state, SnowCovered(), hydrology),
    )
    fields_snow = get_fields(state, SnowCovered(), seb, atmos, hydrology, snow)
    launch!(grid, XY, solve_snow_covered_tile_kernel!, out_snow, fields_snow, SnowCovered(), seb, constants, atmos, hydrology, snow)
    # Aggregation of the tiles into the grid-cell fields; the snow-top flux is an input of the snow component
    out = merge(
        auxiliary_fields(state, seb),
        (; snow_surface_heat_flux = state.snow_surface_heat_flux),
        evapotranspiration_out(state, hydrology),
    )
    # The root fields with the tile namespaces `snow_free` and `snow` as nested tuples
    fields = get_fields(state, tuplejoin(variables(seb, snow), variables(hydrology, snow), variables(snow), variables(atmos)))
    launch!(grid, XY, aggregate_surface_tiles_kernel!, out, fields, seb, constants, atmos, hydrology, snow)
    return nothing
end

"""
    $TYPEDSIGNATURES

Output fields of the surface tile aggregation that belong to the surface `hydrology`: the grid-cell (root)
evapotranspiration fields and the root `sublimation` (an input of the snow component), or none without
surface hydrology.
"""
evapotranspiration_out(state, ::Nothing) = (;)
evapotranspiration_out(state, hydrology::AbstractSurfaceHydrology) = merge(
    get_fields(state, variables(SnowFree(), get_evapotranspiration(hydrology))),
    (; sublimation = state.sublimation),
)


"""
    $TYPEDSIGNATURES

The prescribed surface energy balance is not split into tiles (the coupler owns the fluxes), so it is
evaluated on the grid-cell state with or without snow. The evapotranspiration is still split: it is
recomputed on the `snow_free` namespace at the (prescribed) grid-cell skin temperature, and its grid-cell
means `(1 − f)·Eˢᶠ` and the sublimation mean `f·E_subl` of the snow-covered tile are then formed (see
[`compute_grid_evapotranspiration!`](@ref)).
"""
function solve_surface_energy_balance!(
        state, grid,
        seb::PrescribedSurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology},
        snow::AbstractSnow
    )
    out = auxiliary_fields(state, seb)
    # the snow-free namespace holds only the evapotranspiration variables here, so the surface energy balance
    # fields resolve to the root while the evapotranspiration recompute writes the snow-free tile
    fields = get_fields(state, SnowFree(), seb, atmos, hydrology, snow)
    launch!(grid, XY, solve_surface_energy_balance_kernel!, out, fields, SnowFree(), seb, constants, atmos, hydrology, snow)
    aggregate_evapotranspiration!(state, grid, hydrology, snow)
    return nothing
end

"""
    $TYPEDSIGNATURES

Launch the aggregation of the evapotranspiration of the surface tiles into the grid-cell (root) fields (see
[`compute_grid_evapotranspiration!`](@ref)); a no-op without surface hydrology.
"""
aggregate_evapotranspiration!(state, grid, ::Nothing, snow::AbstractSnow) = nothing
function aggregate_evapotranspiration!(state, grid, hydrology::AbstractSurfaceHydrology, snow::AbstractSnow)
    out = evapotranspiration_out(state, hydrology)
    # The root fields with the tile namespaces `snow_free` and `snow` as nested tuples
    fields = get_fields(state, tuplejoin(variables(hydrology, snow), variables(snow)))
    launch!(grid, XY, aggregate_evapotranspiration_kernel!, out, fields, hydrology, snow)
    return nothing
end

"""
    $TYPEDSIGNATURES

Compute the surface energy fluxes on `grid` from the current skin temperature and atmospheric state. This
standalone launch operates on the grid-cell (root) state and is meant for configurations without snow; with a
snow component, the tile fluxes are computed and aggregated by [`solve_surface_energy_balance!`](@ref) instead.
"""
function compute_surface_energy_fluxes!(
        state, grid,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology} = nothing,
        args...
    )
    out = auxiliary_fields(state, seb)
    fields = get_fields(state, seb, atmos, hydrology)
    launch!(grid, XY, compute_surface_energy_fluxes_kernel!, out, fields, seb, constants, atmos, hydrology)
    return nothing
end

# Kernel functions

"""
    $TYPEDSIGNATURES

Fused kernel function that computes the radiative and turbulent fluxes, as well as the ground heat flux, of
the surface `tile` from its current skin temperature and stores them into the output fields `out` of the
tile. The radiative fluxes read the albedo and emissivity of the tile, the latent heat flux is the
evapotranspiration flux on the snow-free tile and the sublimation flux on the snow-covered tile, and the
ground heat flux is the conductive flux below the skin of the tile (into the ground on the snow-free tile and
from the snowpack on the snow-covered tile).
"""
@propagate_inbounds function compute_surface_energy_fluxes!(
        out, i, j, grid, fields,
        tile::AbstractSurfaceTile,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology} = nothing,
        snow::Optional{AbstractSnow} = nothing
    )
    # Each flux group is stored by a per-process mutating variant, so a prescribed process (whose
    # fluxes are supplied as input fields) is a no-op while a diagnosed one computes and stores.
    # Radiative fluxes (net radiation, and upwelling SW/LW where diagnosed).
    compute_radiative_fluxes!(out, i, j, grid, fields, seb.radiative_fluxes, seb.skin_temperature, seb.albedo, constants, atmos)
    # Turbulent fluxes; the latent heat flux depends on the tile.
    compute_turbulent_fluxes!(out, i, j, grid, fields, tile, seb.turbulent_fluxes, seb.skin_temperature, constants, atmos, hydrology, snow)
    # Ground heat flux, evaluated last since it depends on the other three flux terms.
    compute_ground_heat_flux!(out, i, j, grid, fields, tile, seb.ground_heat_flux, seb.skin_temperature, seb, constants, snow)
    return out
end

"""
    $TYPEDSIGNATURES

Fused kernel function that computes the surface energy fluxes of the grid cell without snow, i.e. those of
the snow-free tile (see the method for [`SnowFree`](@ref)).
"""
@propagate_inbounds compute_surface_energy_fluxes!(
    out, i, j, grid, fields,
    seb::SurfaceEnergyBalance,
    constants::PhysicalConstants,
    atmos::AbstractAtmosphere,
    hydrology::Optional{AbstractSurfaceHydrology} = nothing
) = compute_surface_energy_fluxes!(out, i, j, grid, fields, SnowFree(), seb, constants, atmos, hydrology, nothing)

"""
    $TYPEDSIGNATURES

Store the area-weighted means (see [`weighted_mean`](@ref)) of the upwelling shortwave and longwave
radiation and the net radiation of the snow-covered (`fields.snow`) and snow-free (`fields.snow_free`) tiles
into the grid-cell output fields `out`, for the snow-covered area fraction of `snow`.
"""
@propagate_inbounds function compute_grid_radiative_fluxes!(
        out, i, j, grid, fields,
        ::DiagnosedRadiativeFluxes,
        snow::AbstractSnow
    )
    f = snow_cover_fraction(i, j, grid, fields, snow)
    # Upwelling shortwave and longwave radiation and net radiation of the snow-covered tile
    SW_up_snow = fields.snow.surface_shortwave_up[i, j, end]
    LW_up_snow = fields.snow.surface_longwave_up[i, j, end]
    R_net_snow = fields.snow.surface_net_radiation[i, j, end]
    # ... and of the snow-free tile
    SW_up_snow_free = fields.snow_free.surface_shortwave_up[i, j, end]
    LW_up_snow_free = fields.snow_free.surface_longwave_up[i, j, end]
    R_net_snow_free = fields.snow_free.surface_net_radiation[i, j, end]
    # Grid-cell means f·Xˢⁿ + (1 − f)·Xˢᶠ
    out.surface_shortwave_up[i, j, end] = weighted_mean(f, SW_up_snow, SW_up_snow_free)
    out.surface_longwave_up[i, j, end] = weighted_mean(f, LW_up_snow, LW_up_snow_free)
    out.surface_net_radiation[i, j, end] = weighted_mean(f, R_net_snow, R_net_snow_free)
    return nothing
end

"""
    $TYPEDSIGNATURES

With prescribed radiative fluxes, the upwelling radiation is an input shared by both tiles, so only the net
radiation is aggregated.
"""
@propagate_inbounds function compute_grid_radiative_fluxes!(
        out, i, j, grid, fields,
        ::PrescribedRadiativeFluxes,
        snow::AbstractSnow
    )
    f = snow_cover_fraction(i, j, grid, fields, snow)
    # Net radiation of the snow-covered and snow-free tiles
    R_net_snow = fields.snow.surface_net_radiation[i, j, end]
    R_net_snow_free = fields.snow_free.surface_net_radiation[i, j, end]
    # Grid-cell mean f·R_netˢⁿ + (1 − f)·R_netˢᶠ
    out.surface_net_radiation[i, j, end] = weighted_mean(f, R_net_snow, R_net_snow_free)
    return nothing
end

"""
    $TYPEDSIGNATURES

Store the area-weighted means (see [`weighted_mean`](@ref)) of the sensible and latent heat fluxes of
the snow-covered and snow-free tiles into the grid-cell output fields `out`.
"""
@propagate_inbounds function compute_grid_turbulent_fluxes!(
        out, i, j, grid, fields,
        ::DiagnosedTurbulentFluxes,
        snow::AbstractSnow
    )
    f = snow_cover_fraction(i, j, grid, fields, snow)
    # Sensible and latent heat fluxes of the snow-covered tile
    H_snow = fields.snow.sensible_heat_flux[i, j, end]
    LE_snow = fields.snow.latent_heat_flux[i, j, end]
    # ... and of the snow-free tile
    H_snow_free = fields.snow_free.sensible_heat_flux[i, j, end]
    LE_snow_free = fields.snow_free.latent_heat_flux[i, j, end]
    # Grid-cell means f·Xˢⁿ + (1 − f)·Xˢᶠ
    out.sensible_heat_flux[i, j, end] = weighted_mean(f, H_snow, H_snow_free)
    out.latent_heat_flux[i, j, end] = weighted_mean(f, LE_snow, LE_snow_free)
    return nothing
end

# Prescribed turbulent fluxes are inputs shared by both tiles, so there is nothing to aggregate.
@propagate_inbounds compute_grid_turbulent_fluxes!(out, i, j, grid, fields, ::PrescribedTurbulentFluxes, ::AbstractSnow) = nothing

"""
    $TYPEDSIGNATURES

Store the ground heat flux of the snow-free tile, `Gˢᶠ`, in the grid-cell `ground_heat_flux`. It keeps its
meaning as the per-unit-area conductive flux into the bare ground, from which the soil-top boundary flux is
formed (see [`compute_snow_interface_fluxes!`](@ref)).
"""
@propagate_inbounds function compute_grid_ground_heat_flux!(out, i, j, grid, fields, ::DiagnosedGroundHeatFlux)
    out.ground_heat_flux[i, j, end] = fields.snow_free.ground_heat_flux[i, j, end]
    return nothing
end

# A prescribed ground heat flux is an input field, so it is left untouched.
@propagate_inbounds compute_grid_ground_heat_flux!(out, i, j, grid, fields, ::PrescribedGroundHeatFlux) = nothing

"""
    $TYPEDSIGNATURES

Store the radiative skin temperature (see [`compute_radiative_skin_temperature`](@ref)) of the grid cell in
its `skin_temperature`, computed from the aggregated `surface_longwave_up` and the blended `emissivity` in
`fields`.
"""
@propagate_inbounds function compute_skin_temperature!(
        out, i, j, grid, fields,
        ::ImplicitSkinTemperature,
        rad::AbstractRadiativeFluxes,
        abd::AbstractAlbedo,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    out.skin_temperature[i, j, end] = compute_radiative_skin_temperature(i, j, grid, fields, rad, abd, constants, atmos)
    return nothing
end

# A prescribed skin temperature is an input field shared by both tiles, so it is left untouched.
@propagate_inbounds compute_skin_temperature!(out, i, j, grid, fields, ::PrescribedSkinTemperature, args...) = nothing

"""
    $TYPEDSIGNATURES

Compute the snow-top heat flux of the converged snow-covered tile (`fields.snow`) and store its grid-cell
mean `snow_surface_heat_flux = f·Q_top` (positive upward) in `out`, for the snow-covered area fraction `f` of
`snow`. Here `Q_top = R_netˢⁿ + Hˢⁿ + LEˢⁿ` is the demand of the snow-covered tile at its limited skin
temperature `Tₛˢⁿ` (see [`compute_ground_heat_flux_demand`](@ref)), per unit snow-covered area. It equals the
snow-top conduction `Gˢⁿ(Tₛˢⁿ)` (stored in the `ground_heat_flux` of the tile) whenever the melting-point
limit is inactive, and otherwise also carries the surface-melt surplus that conduction alone could not (see
[`compute_snow_melt_energy_flux!`](@ref)). The snow state and its energy tendency are grid-cell means, so
the flux they receive is scaled by `f`.
"""
@propagate_inbounds function compute_snow_grid_surface_heat_flux!(
        out, i, j, grid, fields,
        seb::SurfaceEnergyBalance,
        snow::AbstractSnow
    )
    ghf = get_ground_heat_flux(seb)
    f = snow_cover_fraction(i, j, grid, fields, snow)
    # The snow-covered tile shadows the root, as in the tile solve, so that the demand reads the tile fluxes
    fields_snow = merge(fields, fields.snow)
    Q_top = compute_ground_heat_flux_demand(i, j, grid, fields_snow, ghf, seb)
    # Grid-cell mean f·Q_top
    Q_top_mean = f * Q_top
    out.snow_surface_heat_flux[i, j, end] = Q_top_mean
    return nothing
end

"""
    $TYPEDSIGNATURES

Compute the surface-melt energy flux of the snow-covered `tile` per unit snow-covered area and store it in
`out.snow_melt_energy_flux` (positive upward),

    Q_melt = Q_top − Gˢⁿ(Tₛˢⁿ) ≤ 0

while the melting-point limit is active (`Tₛˢⁿ = 0 °C`), and exactly zero otherwise: below the melting point
`Q_top` and `Gˢⁿ` agree only to solver tolerance, and that difference is deliberately not reported as melt.
`Q_top = R_netˢⁿ + Hˢⁿ + LEˢⁿ`
is the demand of the tile at its limited skin temperature `Tₛˢⁿ` (see [`compute_ground_heat_flux_demand`](@ref))
and `Gˢⁿ` the snow-top conduction stored in its `ground_heat_flux`; `fields` must be those of the tile (see
[`get_fields`](@ref) with a tile marker), with the fluxes already recomputed at `Tₛˢⁿ`.
"""
@propagate_inbounds function compute_snow_melt_energy_flux!(
        out, i, j, grid, fields,
        ::SnowCovered,
        seb::SurfaceEnergyBalance
    )
    ghf = get_ground_heat_flux(seb)
    skinT = get_skin_temperature(seb)
    NF = eltype(grid)
    # Melting point of the snow surface (°C)
    T_melt = zero(NF)
    Ts = skin_temperature(i, j, grid, fields, skinT)
    Q_top = compute_ground_heat_flux_demand(i, j, grid, fields, ghf, seb)
    G = fields.ground_heat_flux[i, j, end]
    # Surface-melt surplus Q_melt = Q_top − Gˢⁿ (zero unless the melting-point limit is active)
    Q_melt = ifelse(Ts < T_melt, zero(NF), Q_top - G)
    out.snow_melt_energy_flux[i, j, end] = Q_melt
    return nothing
end

"""
    $TYPEDSIGNATURES

Store the grid-cell means of the evapotranspiration fluxes of the snow-free tile (`fields.snow_free`),
`X = (1 − f)·Xˢᶠ` for the snow-covered area fraction `f` of `snow`, and of the sublimation of the
snow-covered tile (`fields.snow`), `f·E_subl`, in the root fields `out` (see the methods of this function
for the evapotranspiration schemes and [`compute_grid_sublimation!`](@ref)). A no-op without surface
hydrology.
"""
@propagate_inbounds compute_grid_evapotranspiration!(out, i, j, grid, fields, ::Nothing, ::AbstractSnow) = nothing
@propagate_inbounds function compute_grid_evapotranspiration!(out, i, j, grid, fields, hydrology::AbstractSurfaceHydrology, snow::AbstractSnow)
    compute_grid_evapotranspiration!(out, i, j, grid, fields, get_evapotranspiration(hydrology), snow)
    compute_grid_sublimation!(out, i, j, grid, fields, snow)
    return nothing
end

"""
    $TYPEDSIGNATURES

Aggregate the snow-free (`fields.snow_free`) and snow-covered (`fields.snow`) surface tiles at grid cell
`i, j` into the grid-cell output fields `out`, with the snow-covered area fraction `f` of `snow`:

- `surface_shortwave_up`, `surface_longwave_up`, `surface_net_radiation`, `sensible_heat_flux`, and
  `latent_heat_flux` as `f·Xˢⁿ + (1 − f)·Xˢᶠ` (see [`weighted_mean`](@ref));
- `ground_heat_flux` as the snow-free `Gˢᶠ` (see [`compute_grid_ground_heat_flux!`](@ref));
- the snow-top flux `snow_surface_heat_flux` (see [`compute_snow_grid_surface_heat_flux!`](@ref));
- the evapotranspiration fluxes as `(1 − f)·Eˢᶠ` and the `sublimation` as `f·E_subl` (see
  [`compute_grid_evapotranspiration!`](@ref));
- the radiative skin temperature `T_rad` in `skin_temperature` (see
  [`compute_radiative_skin_temperature`](@ref)), from the aggregated longwave radiation and the blended
  emissivity.

The surface energy is conserved by construction: the area-weighted demand of the tiles,
`f·(R_net + H + LE)ˢⁿ + (1 − f)·(R_net + H + LE)ˢᶠ`, equals the grid-cell `R_net + H + LE` and the flux
`f·Q_top + (1 − f)·Gˢᶠ` delivered by the snowpack and the ground (the latter to solver tolerance).
"""
@propagate_inbounds function finalize_grid_surface_energy_balance!(
        out, i, j, grid, fields,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology},
        snow::AbstractSnow
    )
    compute_grid_radiative_fluxes!(out, i, j, grid, fields, seb.radiative_fluxes, snow)
    compute_grid_turbulent_fluxes!(out, i, j, grid, fields, seb.turbulent_fluxes, snow)
    compute_grid_ground_heat_flux!(out, i, j, grid, fields, seb.ground_heat_flux)
    compute_snow_grid_surface_heat_flux!(out, i, j, grid, fields, seb, snow)
    compute_grid_evapotranspiration!(out, i, j, grid, fields, hydrology, snow)
    # The radiative skin temperature reads the aggregated upwelling longwave radiation just stored in `out`
    compute_skin_temperature!(out, i, j, grid, fields, seb.skin_temperature, seb.radiative_fluxes, seb.albedo, constants, atmos)
    return out
end

"""
    $TYPEDSIGNATURES

Store the snow-top heat flux of the snowpack in the snow interface kernel (see
[`compute_snow_interface_fluxes!`](@ref)). With a tiled surface energy balance, the snow-top heat flux is
computed from the snow-covered tile in the aggregation of [`solve_surface_energy_balance!`](@ref), so there
is nothing to do here.
"""
@propagate_inbounds compute_snow_top_fluxes!(out, i, j, grid, fields, snow::AbstractSnow, seb::SurfaceEnergyBalance, constants::PhysicalConstants) = nothing

"""
    $TYPEDSIGNATURES

With a prescribed surface energy balance, which is not split into tiles, the snow-top heat flux is the
conductive flux `snow_surface_heat_flux = f·Gˢⁿ` at the prescribed grid-cell skin temperature (see
[`compute_snow_surface_heat_flux`](@ref)).
"""
@propagate_inbounds function compute_snow_top_fluxes!(
        out, i, j, grid, fields,
        snow::AbstractSnow,
        seb::PrescribedSurfaceEnergyBalance,
        constants::PhysicalConstants
    )
    f = snow_cover_fraction(i, j, grid, fields, snow)
    skinT = get_skin_temperature(seb)
    G_snow = compute_snow_surface_heat_flux(i, j, grid, fields, snow, skinT, constants)
    # Grid-cell mean f·Gˢⁿ
    G_snow_mean = f * G_snow
    out.snow_surface_heat_flux[i, j, end] = G_snow_mean
    return nothing
end

# Kernels (fused)

@kernel inbounds = true function solve_surface_energy_balance_kernel!(
        out, grid, fields,
        tile::SnowFree,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology},
        snow::Optional{AbstractSnow}
    )
    i, j = @index(Global, NTuple)

    # Solve for the skin temperature of the snow-free tile (or of the grid cell without snow)
    solve_skin_temperature!(out, i, j, grid, fields, tile, seb.skin_temperature, seb, constants, atmos, hydrology, snow)
    if !isnothing(hydrology)
        # Recompute the evapotranspiration component fluxes from the final skin temperature; with snow, these
        # are the fields of the snow-free tile, per unit snow-free area
        evtr = get_evapotranspiration(hydrology)
        interception = get_canopy_interception(hydrology)
        out_evtr = auxiliary_fields(fields, evtr)
        compute_evapotranspiration_fluxes!(out_evtr, i, j, grid, fields, evtr, interception, constants, atmos)
    end
    # Recompute the fluxes from the final skin temperature
    compute_surface_energy_fluxes!(out, i, j, grid, fields, tile, seb, constants, atmos, hydrology, snow)
end

@kernel inbounds = true function solve_snow_covered_tile_kernel!(
        out, grid, fields,
        tile::SnowCovered,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology},
        snow::AbstractSnow
    )
    i, j = @index(Global, NTuple)

    # Solve for the skin temperature of the snow-covered tile, limited to the melting point
    solve_skin_temperature!(out, i, j, grid, fields, tile, seb.skin_temperature, seb, constants, atmos, hydrology, snow)
    # Recompute the sublimation at the limited skin temperature (per unit snow-covered area)
    compute_sublimation!(out, i, j, grid, fields, constants, atmos, hydrology)
    # Recompute the fluxes at the limited skin temperature, including the snow-top conduction Gˢⁿ
    compute_surface_energy_fluxes!(out, i, j, grid, fields, tile, seb, constants, atmos, hydrology, snow)
    # Surface-melt energy flux Q_melt = Q_top − Gˢⁿ from the recomputed fluxes (per unit snow-covered area)
    compute_snow_melt_energy_flux!(out, i, j, grid, fields, tile, seb)
end

@kernel inbounds = true function aggregate_surface_tiles_kernel!(
        out, grid, fields,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology},
        snow::AbstractSnow
    )
    i, j = @index(Global, NTuple)
    finalize_grid_surface_energy_balance!(out, i, j, grid, fields, seb, constants, atmos, hydrology, snow)
end

@kernel inbounds = true function aggregate_evapotranspiration_kernel!(
        out, grid, fields,
        hydrology::AbstractSurfaceHydrology,
        snow::AbstractSnow
    )
    i, j = @index(Global, NTuple)
    compute_grid_evapotranspiration!(out, i, j, grid, fields, hydrology, snow)
end

@kernel inbounds = true function compute_surface_energy_fluxes_kernel!(
        out, grid, fields,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        hydrology::Optional{AbstractSurfaceHydrology}
    )
    i, j = @index(Global, NTuple)

    # Compute fluxes based on current skin temperature
    compute_surface_energy_fluxes!(out, i, j, grid, fields, seb, constants, atmos, hydrology)
end
