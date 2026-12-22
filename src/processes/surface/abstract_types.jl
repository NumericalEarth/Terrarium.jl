# Surface roughness

"""
Base type for surface roughness parameterizations, i.e. schemes that provide the aerodynamic roughness
lengths of the land surface for momentum and heat. Used by aerodynamics schemes that compute the neutral
exchange coefficient from the roughness (see [`BulkRichardsonAerodynamics`](@ref)).
"""
abstract type AbstractSurfaceRoughness{NF} end

# Surface energy processes

"""
Base type for surface energy balance schemes which couple together the relevant processes
for radiative and turbulent surface fluxes.
"""
abstract type AbstractSurfaceEnergyBalance{NF} <: AbstractCoupledProcesses{NF} end

## Getter methods for SEB types
"""
    get_radiative_fluxes(seb)

Return the `radiative_fluxes` component of the surface energy balance.
"""
@inline get_radiative_fluxes(seb::AbstractSurfaceEnergyBalance) = seb.radiative_fluxes

"""
    get_turbulent_fluxes(seb)

Return the `turbulent_fluxes` component of the surface energy balance.
"""
@inline get_turbulent_fluxes(seb::AbstractSurfaceEnergyBalance) = seb.turbulent_fluxes

"""
    get_skin_temperature(seb)

Return the `skin_temperature` process from the surface energy balance.
"""
@inline get_skin_temperature(seb::AbstractSurfaceEnergyBalance) = seb.skin_temperature

"""
    get_ground_heat_flux(seb)

Return the `ground_heat_flux` process from the surface energy balance.
"""
@inline get_ground_heat_flux(seb::AbstractSurfaceEnergyBalance) = seb.ground_heat_flux

"""
    get_albedo(seb)

Return the `albedo` parameterization associated with the surface energy balance.
"""
@inline get_albedo(seb::AbstractSurfaceEnergyBalance) = seb.albedo

"""
    compute_surface_energy_fluxes!(state, grid, ::AbstractSurfaceEnergyBalance, args...)

Compute the surface energy fluxes and skin temperature from the current `state` and `grid`.
The required `args` are implementation dependent.
"""
function compute_surface_energy_fluxes! end

"""
Base type for skin temperature schemes, i.e. schemes that determine the effective longwave emission
temperature of the land surface. The ground heat flux is a separate sub-process; see
[`AbstractGroundHeatFlux`](@ref).
"""
abstract type AbstractSkinTemperature{NF} <: AbstractProcess{NF} end

"""
    skin_temperature(i, j, grid, fields, ::AbstractSkinTemperature)

Return the current skin temperature at the given indices.
"""
@propagate_inbounds skin_temperature(i, j, grid, fields, ::AbstractSkinTemperature) = fields.skin_temperature[i, j]

"""
Base type for ground heat flux schemes, i.e. schemes that determine the energy flux `G` across the
top of the ground (soil) column. All fluxes are positive upward.
"""
abstract type AbstractGroundHeatFlux{NF} <: AbstractProcess{NF} end

"""
    ground_heat_flux(i, j, grid, fields, ::AbstractGroundHeatFlux)

Return the current ground heat flux at the given indices.
"""
@propagate_inbounds ground_heat_flux(i, j, grid, fields, ::AbstractGroundHeatFlux) = fields.ground_heat_flux[i, j]

"""
    compute_ground_heat_flux_demand(ghf::AbstractGroundHeatFlux, args...)

Return the ground heat flux *demanded* by the rest of the surface energy balance, which the skin
temperature schemes invert their conduction relations against.
"""
function compute_ground_heat_flux_demand end

"""
Base type for radiative flux parameterizations.
"""
abstract type AbstractRadiativeFluxes{NF} <: AbstractProcess{NF} end

"""
    shortwave_up(i, j, grid, fields, ::AbstractRadiativeFluxes)

Return the current outgoing (upwelling) shortwave radiation at the surface.
"""
@propagate_inbounds shortwave_up(i, j, grid, fields, ::AbstractRadiativeFluxes) = fields.surface_shortwave_up[i, j]

"""
    longwave_up(i, j, grid, fields, ::AbstractRadiativeFluxes)

Return the current outgoing (upwelling) longwave radiation at the given indices `i, j`.
"""
@propagate_inbounds longwave_up(i, j, grid, fields, ::AbstractRadiativeFluxes) = fields.surface_longwave_up[i, j]

"""
    surface_net_radiation(i, j, grid, fields, ::AbstractRadiativeFluxes)

Return the current surface net radiation at the given indices `i, j`.
"""
@propagate_inbounds surface_net_radiation(i, j, grid, fields, ::AbstractRadiativeFluxes) = fields.surface_net_radiation[i, j]

"""
Base type for turbulent (latent and sensible) heat flux parameterizations.
"""
abstract type AbstractTurbulentFluxes{NF} <: AbstractProcess{NF} end

"""
    sensible_heat_flux(i, j, grid, fields, ::AbstractTurbulentFluxes)

Return the current sensible heat flux at the given indices.
"""
@propagate_inbounds sensible_heat_flux(i, j, grid, fields, ::AbstractTurbulentFluxes) = fields.sensible_heat_flux[i, j]

"""
    latent_heat_flux(i, j, grid, fields, ::AbstractTurbulentFluxes)

Return the current latent heat flux at the given indices.
"""
@propagate_inbounds latent_heat_flux(i, j, grid, fields, ::AbstractTurbulentFluxes) = fields.latent_heat_flux[i, j]

# Surface albedo parameterizations

"""
Base type for surface albedo and emissivity parameterizations.
"""
abstract type AbstractAlbedo{NF} end

"""
    albedo(i, j, grid, fields, ::AbstractAlbedo)

Return the current albedo at the given indices.
"""
@propagate_inbounds albedo(i, j, grid, fields, ::AbstractAlbedo) = fields.albedo[i, j]

"""
    emissivity(i, j, grid, fields, ::AbstractAlbedo)

Return the current emissivity at the given indices.
"""
@propagate_inbounds emissivity(i, j, grid, fields, ::AbstractAlbedo) = fields.emissivity[i, j]

# Albedo schemes that read prescribed/constant values (e.g. `PrescribedAlbedo`, `ConstantAlbedo`) require
# no auxiliary pass. Diagnostic schemes override this to compute their fields (optionally using snow).
@inline compute_auxiliary!(state, grid, ::AbstractAlbedo, args...) = nothing

# Surface hydrology process types

"""
Base type for coupled surface hydrology processes.
"""
abstract type AbstractSurfaceHydrology{NF} <: AbstractCoupledProcesses{NF} end

@inline get_canopy_interception(hydrology::AbstractSurfaceHydrology) = hydrology.canopy_interception

@inline get_evapotranspiration(hydrology::AbstractSurfaceHydrology) = hydrology.evapotranspiration

@inline get_surface_runoff(hydrology::AbstractSurfaceHydrology) = hydrology.surface_runoff

# Surface tile markers

"""
Base type for the surface tile markers. With a snow component, each grid cell is split into a snow-free and
a snow-covered surface tile; this is currently the only level of surface tiling, so the only markers are the
snow tile markers [`SnowFree`](@ref) and [`SnowCovered`](@ref). A tile marker passed right after `fields` selects the per-tile method of a
surface kernel function (e.g. [`compute_skin_temperature`](@ref), [`compute_latent_heat_flux`](@ref), or
[`compute_albedo`](@ref)), whereas the method without a tile marker computes the grid-cell value. The
marker also names the variable namespace that holds the tile's state, returned by `nameof(tile)`.

!!! note
    The snow tile markers are a stopgap until full surface tiling (e.g. by land cover, with the snow split
    applied within each cover tile) is implemented, at which point they are expected to be replaced.
"""
abstract type AbstractSurfaceTile end

"""
    $TYPEDEF

Marker for the snow-free surface tile, i.e. the snow-free fraction `1 − f_snow` of a grid cell, or the
whole grid cell without snow. Its variables live in the namespace `snow_free`.
"""
struct SnowFree <: AbstractSurfaceTile end

"""
    $TYPEDEF

Marker for the snow-covered surface tile, i.e. the snow-covered fraction `f_snow` of a grid cell. Its
variables live in the namespace `snow`.
"""
struct SnowCovered <: AbstractSurfaceTile end

"""
    $TYPEDSIGNATURES

Return the name of the variable namespace that holds the state of the snow-free surface tile.
"""
Base.nameof(::SnowFree) = :snow_free

"""
    $TYPEDSIGNATURES

Return the name of the variable namespace that holds the state of the snow-covered surface tile.
"""
Base.nameof(::SnowCovered) = :snow

"""
    $TYPEDSIGNATURES

Variables of `process` that live in the namespace `nameof(tile)` of the surface `tile`, i.e. the values per
unit area of the tile. The variables at the root of the state are those of `variables(process)`: the
variables shared by all tiles and the grid-cell values of the tiled quantities, which hold the area-weighted
means over the tiles with tiling (an untiled configuration corresponds to a single tile covering the grid
cell). By default, a tile holds the auxiliary variables of `process`, while its input and prognostic
variables stay at the root. Processes define methods where a tile differs from this default, e.g. for
auxiliary variables that do not differ between tiles, or for variables that exist on one tile only.
"""
variables(::AbstractSurfaceTile, process) = auxiliary_variables(variables(process))

include("canopy_interception/abstract_types.jl")

include("evapotranspiration/abstract_types.jl")

include("runoff/abstract_types.jl")
