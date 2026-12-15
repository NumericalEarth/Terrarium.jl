"""
    $TYPEDEF

Default representation of coupled surface hydrology processes including
canopy rain/snow interception, evapotranspiration, and surface runoff.

Properties:
$FIELDS
"""
struct SurfaceHydrology{
        NF,
        CanopyInterception <: AbstractCanopyInterception{NF},
        Evapotranspiration <: AbstractEvapotranspiration{NF},
        SurfaceRunoff <: AbstractSurfaceRunoff{NF},
    } <: AbstractSurfaceHydrology{NF}
    "Canopy hydrology scheme"
    canopy_interception::CanopyInterception

    "Canopy evapotranspiration scheme"
    evapotranspiration::Evapotranspiration

    "Surface runoff scheme"
    surface_runoff::SurfaceRunoff
end

function SurfaceHydrology(
        ::Type{NF};
        canopy_interception::CI = PALADYNCanopyInterception(NF),
        evapotranspiration::ET = PALADYNCanopyEvapotranspiration(NF),
        surface_runoff::SR = DirectSurfaceRunoff(NF)
    ) where {NF, CI, ET, SR}
    return SurfaceHydrology{NF, CI, ET, SR}(canopy_interception, evapotranspiration, surface_runoff)
end

"""
    $TYPEDSIGNATURES

Variables of the surface hydrology coupled to an optional `snow` component: those of its sub-processes,
with the evapotranspiration variables declared together with the snow (see the two-argument `variables` of
[`AbstractEvapotranspiration`](@ref)).
"""
variables(hydrology::SurfaceHydrology, snow::Optional{AbstractSnow}) = tuplejoin(
    variables(hydrology.canopy_interception),
    variables(hydrology.evapotranspiration, snow),
    variables(hydrology.surface_runoff),
)

"""
    $TYPEDSIGNATURES

Compute the auxiliary variables of the surface hydrology. With a `snow` component, the evapotranspiration is
launched per surface tile (see the methods of the evapotranspiration `compute_auxiliary!` taking a surface
tile marker): the snow-free tile stores the ground evaporation resistance factor at the root and its fluxes in the `snow_free`
namespace, per unit snow-free area and at the snow-free skin temperature, and the snow-covered tile stores
its sublimation in the `snow` namespace, per unit snow-covered area and at the snow-covered skin temperature. The grid-cell means
read by the soil, canopy, and snow processes are formed afterwards by the surface energy balance (see
[`compute_grid_evapotranspiration!`](@ref)).
"""
function compute_auxiliary!(
        state, grid,
        hydrology::SurfaceHydrology,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil} = nothing,
        vegetation::Optional{AbstractVegetation} = nothing,
        snow::Optional{AbstractSnow} = nothing,
        args...
    )
    compute_auxiliary!(state, grid, hydrology.canopy_interception, atmos)
    compute_evapotranspiration!(state, grid, hydrology, constants, atmos, soil, vegetation, snow)
    # `snow` makes the surface runoff scheme's water input snow-aware (meltwater + bare-ground throughfall)
    compute_auxiliary!(state, grid, hydrology.surface_runoff, hydrology.canopy_interception, soil, snow)
    return nothing
end

""" $TYPEDSIGNATURES """
function compute_tendencies!(
        state, grid,
        hydrology::SurfaceHydrology,
        args...,
    )
    # Compute tendencies for canopy interception
    compute_tendencies!(state, grid, hydrology.canopy_interception, hydrology.evapotranspiration)
    # Compute tendencies for the surface excess water pool owned by the runoff scheme
    compute_tendencies!(state, grid, hydrology.surface_runoff)
    return nothing
end

"""
    $TYPEDSIGNATURES

Compute the evapotranspiration of the surface `hydrology`. Without snow, the evapotranspiration scheme is
evaluated on the grid cell; with a `snow` component, it is evaluated on the snow-free surface tile
([`SnowFree`](@ref)), i.e. in the `snow_free` namespace, per unit snow-free area and at the snow-free skin
temperature.
"""
function compute_evapotranspiration!(state, grid, hydrology::SurfaceHydrology, constants, atmos, soil, vegetation, ::Nothing)
    compute_auxiliary!(state, grid, hydrology.evapotranspiration, hydrology.canopy_interception, constants, atmos, soil, vegetation, nothing)
    return nothing
end
function compute_evapotranspiration!(state, grid, hydrology::SurfaceHydrology, constants, atmos, soil, vegetation, snow::AbstractSnow)
    compute_auxiliary!(state, grid, SnowFree(), hydrology.evapotranspiration, hydrology.canopy_interception, constants, atmos, soil, vegetation)
    compute_auxiliary!(state, grid, SnowCovered(), hydrology.evapotranspiration, hydrology.canopy_interception, constants, atmos, soil, vegetation)
    return nothing
end
