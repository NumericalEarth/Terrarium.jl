"""
    $TYPEDSIGNATURES

Variables of the evapotranspiration scheme on the snow-covered surface `tile`, which sublimates instead of
evaporating: the `sublimation` rate per unit snow-covered area at the snow-covered skin temperature (see
[`compute_sublimation_flux`](@ref)), which does not depend on the evapotranspiration scheme. The root
`sublimation`, the grid-cell mean `f_snow·E_subl`, is an input of the snow component. The snow-free tile holds
the fluxes of the scheme per unit snow-free area at the snow-free skin temperature (see the methods for
`SnowFree`), and the root holds their grid-cell means `(1 − f_snow)·Eˢᶠ` (see
[`compute_grid_evapotranspiration!`](@ref)). The ground evaporation resistance factor does not differ between
tiles and is stored at the root only. The vapor conductances are not stored: they are evaluated at the skin
temperature wherever they are used (see [`compute_evapotranspiration_conductances`](@ref)).
"""
variables(::SnowCovered, ::AbstractEvapotranspiration) = (
    auxiliary(:sublimation, Surface(XY()), units = u"m/s", desc = "Sublimation rate per unit snow-covered area (SWE)"),
)

# Compatibility dispatch for vegetation-free configurations
# TODO: This suggests a need for a redesign of the call interface
function compute_auxiliary!(
        state, grid,
        evaporation::AbstractEvapotranspiration,
        interception::NoCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil},
        vegetation::Nothing,
        snow::Optional{AbstractSnow},
        args...
    )
    return compute_auxiliary!(state, grid, evaporation, interception, constants, atmos, soil, snow)
end
function compute_auxiliary!(
        state, grid,
        tile::AbstractSurfaceTile,
        evaporation::AbstractEvapotranspiration,
        interception::NoCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil},
        vegetation::Nothing
    )
    return compute_auxiliary!(state, grid, tile, evaporation, interception, constants, atmos, soil)
end

"""
    $TYPEDSIGNATURES

Total evapotranspiration flux (m/s liquid water) of the snow-covered `tile` stored in `fields`, i.e. its
`sublimation` per unit snow-covered area; `fields` must be those of the tile (see [`get_fields`](@ref) with a
tile marker).
"""
@propagate_inbounds total_evapotranspiration_flux(i, j, grid, fields, ::SnowCovered) = fields.sublimation[i, j, end]

"""
    $TYPEDSIGNATURES

Vapor conductance (m/s) of the saturated snow surface at grid cell `i, j`, `g = 1/rₐ` for the aerodynamic
resistance `rₐ` at the skin temperature in `fields`, i.e. without a surface resistance factor. It is not
stored but evaluated wherever it is used, so that it follows the skin temperature through the aerodynamic
resistance.
"""
@propagate_inbounds function compute_sublimation_conductance(i, j, grid, fields, constants::PhysicalConstants, atmos::AbstractAtmosphere)
    rₐ = aerodynamic_resistance(i, j, grid, fields, constants, atmos)
    g = 1 / rₐ
    return g
end

"""
    $TYPEDSIGNATURES

Sublimation rate (m/s SWE) at grid cell `i, j` of a snow surface at the `skin_temperature` in `fields`. The
snow surface is treated as saturated: a bulk-aerodynamic vapor flux `g·Δq` evaluated at the skin temperature,
with the vapor conductance `g` of the snow surface at that temperature (see
[`compute_sublimation_conductance`](@ref)) and `Δq` taken over ice for a sub-freezing surface (the saturation
humidity already dispatches over ice for `T ≤ 0`; see [`saturation_specific_humidity_vapor`](@ref)). The
water-vapor mass flux `ρₐ·g·Δq` is converted to a snow-water-equivalent rate via `ρ_w`. With a snow
component, this is the flux per unit snow-covered area; the grid-cell mean `f_snow·E_subl` is formed by the
surface tile aggregation.
"""
@propagate_inbounds function compute_sublimation_flux(
        i, j, grid, fields,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    Tₛ = fields.skin_temperature[i, j]
    g = compute_sublimation_conductance(i, j, grid, fields, constants, atmos)
    Δq = compute_specific_humidity_difference(i, j, grid, fields, atmos, constants, Tₛ) # over ice for Tₛ ≤ 0
    ρ_a = air_density(i, j, grid, fields, atmos, constants)
    ρ_w = constants.material.density_water
    # Kinematic humidity flux and its conversion to a snow-water-equivalent rate
    Q_h = g * Δq
    E_subl = ρ_a * Q_h / ρ_w
    return E_subl
end

"""
    $TYPEDSIGNATURES

Compute and store the sublimation rate of the snow-covered tile at its skin temperature (see
[`compute_sublimation_flux`](@ref)) in `out.sublimation`. A trailing surface hydrology argument is ignored,
except that without one (`nothing`) there is no sublimation field and nothing is computed; the tiled surface
energy balance passes its hydrology so that it can call this unconditionally.
"""
@propagate_inbounds function compute_sublimation!(
        out, i, j, grid, fields,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        args...
    )
    E_subl = compute_sublimation_flux(i, j, grid, fields, constants, atmos)
    out.sublimation[i, j, end] = E_subl
    return nothing
end
@propagate_inbounds compute_sublimation!(out, i, j, grid, fields, ::PhysicalConstants, ::AbstractAtmosphere, ::Nothing) = nothing

"""
    $TYPEDSIGNATURES

Store the grid-cell mean `f·E_subl` of the sublimation of the snow-covered tile (`fields.snow`) in the root
`sublimation` of `out`, for the snow-covered area fraction `f` of `snow`, as the snow mass balance expects.
"""
@propagate_inbounds function compute_grid_sublimation!(out, i, j, grid, fields, snow::AbstractSnow)
    f = snow_cover_fraction(i, j, grid, fields, snow)
    # Per-area sublimation of the snow-covered tile
    E_subl = fields.snow.sublimation[i, j, end]
    # Grid-cell mean f·E_subl
    out.sublimation[i, j, end] = f * E_subl
    return nothing
end

@kernel inbounds = true function compute_sublimation_kernel!(out, grid, fields, constants::PhysicalConstants, atmos::AbstractAtmosphere)
    i, j = @index(Global, NTuple)
    compute_sublimation!(out, i, j, grid, fields, constants, atmos)
end

"""
    $TYPEDSIGNATURES

Compute an evapotranspiration flux (m/s, positive upwards) as the product of a vapor
conductance `g` (m/s) and a specific humidity difference `Δq` (kg/kg).
"""
@inline humidity_flux(::AbstractEvapotranspiration, Δq, g) = Δq * g

# Forcing interface for soil hydrology

"""
    $TYPEDSIGNATURES

Compute and return the evapotranspiration forcing for soil moisture at the given indices `i, j, k`.
The ET forcing is just the `ground_evapotranspiration_flux` rescaled by the thickness of layer `k`.
"""
@inline function forcing(i, j, k, grid, clock, fields, evapotranspiration::AbstractEvapotranspiration, ::AbstractSoilHydrology, args...)
    let Δz = Δzᵃᵃᶜ(i, j, k, grid)
        E = ground_evapotranspiration_flux(i, j, grid, fields, evapotranspiration) # liquid water flux [m³m⁻²s⁻¹]
        # Rescale by layer thickness and ratio of air to water density to get water content flux
        ∂θ∂t = -E / Δz
        return ∂θ∂t * (k == grid.Nz)
    end
end

# Fallback soil hydrology forcing for ET = nothing
forcing(i, j, k, grid, clock, fields, ::Nothing, ::AbstractSoilHydrology, args...) = zero(eltype(grid))
