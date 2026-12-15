"""
    $TYPEDSIGNATURES

Variables of the evapotranspiration scheme `evtr` coupled to a snow component. Evapotranspiration belongs
to the snow-free surface tile, so its flux variables (see [`flux_variables`](@ref)) are replicated in the
`snow_free` namespace, where they hold the values per unit snow-free area at the snow-free skin temperature.
The resistance factors (see [`resistance_factor_variables`](@ref)) do not depend on the snow cover or on the
skin temperature, so they stay at the root only and are read from there by the snow-free tile. The vapor
conductances are not stored: they are evaluated at the skin temperature wherever they are used (see
[`compute_evapotranspiration_conductances`](@ref)). The snow-covered tile sublimates instead; its
`sublimation` rate per unit snow-covered area is declared in the `snow` namespace and computed at the
snow-covered skin temperature (see [`compute_sublimation_flux`](@ref)). The root flux variables
keep their names and hold the grid-cell means read by the soil, canopy, and snow processes, formed by the
surface tile aggregation (see [`compute_grid_evapotranspiration!`](@ref)): the fluxes as
`(1 − f_snow)·Eˢᶠ` and the root `sublimation` (an input of the snow component) as `f_snow·E_subl` of the
per-area `snow => sublimation`.
"""
function variables(evtr::AbstractEvapotranspiration, ::AbstractSnow)
    sublimation_vars = (
        auxiliary(:sublimation, Surface(XY()), units = u"m/s", desc = "Sublimation rate per unit snow-covered area (SWE)"),
    )
    return (
        variables(evtr)...,
        namespace(:snow_free, flux_variables(evtr)),
        namespace(:snow, sublimation_vars),
    )
end

"""
    resistance_factor_variables(evtr::AbstractEvapotranspiration)

Auxiliary variables of the evapotranspiration scheme `evtr` that hold the resistance factors of its vapor
conductances, i.e. the factors that depend on the soil and are therefore stored. They do not depend on the
skin temperature, and with a snow component they are declared at the root only (see [`variables`](@ref)).
"""
function resistance_factor_variables end

"""
    $TYPEDSIGNATURES

Auxiliary variables of the evapotranspiration scheme `evtr` that hold its fluxes, i.e. its auxiliary
variables other than the resistance factors (see [`resistance_factor_variables`](@ref)). With a snow component, these
are replicated in the `snow_free` namespace and hold grid-cell means at the root.
"""
function flux_variables(evtr::AbstractEvapotranspiration)
    factor_names = map(varname, resistance_factor_variables(evtr))
    return filter(var -> varname(var) ∉ factor_names, auxiliary_variables(variables(evtr)))
end

"""
    $TYPEDSIGNATURES

Output fields of the evapotranspiration scheme `evtr` on the snow-free `tile`: the resistance factors from
the root, where they are declared with a snow component, and the fluxes from the `snow_free` namespace.
"""
@inline function auxiliary_fields(state, tile::SnowFree, evtr::AbstractEvapotranspiration)
    factors = get_fields(state, resistance_factor_variables(evtr))
    fluxes = get_fields(getproperty(state, nameof(tile)), flux_variables(evtr))
    return merge(factors, fluxes)
end

"""
    $TYPEDSIGNATURES

Output fields of the evapotranspiration scheme on the snow-covered `tile`: the `sublimation` rate of the
saturated snow surface in the `snow` namespace, which does not depend on the evapotranspiration scheme (see
[`compute_sublimation!`](@ref)).
"""
@inline function auxiliary_fields(state, tile::SnowCovered, ::AbstractEvapotranspiration)
    tile_state = getproperty(state, nameof(tile))
    return (; sublimation = tile_state.sublimation)
end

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
        tile::AbstractSnowTile,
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
