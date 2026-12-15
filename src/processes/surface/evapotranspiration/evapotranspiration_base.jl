"""
    $TYPEDSIGNATURES

Variables of the evapotranspiration scheme `evtr` coupled to a snow component. Evapotranspiration belongs
to the snow-free surface tile, so its flux variables (see [`flux_variables`](@ref)) are replicated in the
`snow_free` namespace, where they hold the values per unit snow-free area at the snow-free skin temperature.
The vapor conductances (see [`conductance_variables`](@ref)) do not depend on the snow cover and are held fixed
during the skin temperature solve, so they stay at the root only and are read from there by the snow-free tile. The snow-covered
tile sublimates instead; its vapor conductance `sublimation_conductance` and its `sublimation` rate per unit
snow-covered area are declared in the `snow` namespace, the conductance held fixed during the skin
temperature solve and the rate computed at the snow-covered skin temperature (see
[`compute_sublimation_conductance`](@ref) and [`compute_sublimation_flux`](@ref)). The root flux variables
keep their names and hold the grid-cell means read by the soil, canopy, and snow processes, formed by the
surface tile aggregation (see [`compute_grid_evapotranspiration!`](@ref)): the fluxes as
`(1 − f_snow)·Eˢᶠ` and the root `sublimation` (an input of the snow component) as `f_snow·E_subl` of the
per-area `snow => sublimation`.
"""
function variables(evtr::AbstractEvapotranspiration, ::AbstractSnow)
    sublimation_vars = (
                # Vapor conductance 1/rₐ of the saturated snow surface (held fixed during the SEB solve)
                auxiliary(:sublimation_conductance, Surface(XY()), units = u"m/s", desc = "Vapor conductance of the saturated snow surface"),
                auxiliary(:sublimation, Surface(XY()), units = u"m/s", desc = "Sublimation rate per unit snow-covered area (SWE)"),
            )
    return (
        variables(evtr)...,
        namespace(:snow_free, flux_variables(evtr)),
        namespace(:snow, sublimation_vars),
    )
end

"""
    conductance_variables(evtr::AbstractEvapotranspiration)

Auxiliary variables of the evapotranspiration scheme `evtr` that hold its vapor conductances. They are
held fixed during the skin temperature solve; with a snow
component they are declared at the root only (see [`variables`](@ref)).
"""
function conductance_variables end

"""
    $TYPEDSIGNATURES

Auxiliary variables of the evapotranspiration scheme `evtr` that hold its fluxes, i.e. its auxiliary
variables other than the conductances (see [`conductance_variables`](@ref)). With a snow component, these
are replicated in the `snow_free` namespace and hold grid-cell means at the root.
"""
function flux_variables(evtr::AbstractEvapotranspiration)
    conductance_names = map(varname, conductance_variables(evtr))
    return filter(var -> varname(var) ∉ conductance_names, auxiliary_variables(variables(evtr)))
end

"""
    $TYPEDSIGNATURES

Output fields of the evapotranspiration scheme `evtr` on the snow-free `tile`: the conductances from the
root, where they are declared with a snow component, and the fluxes from the `snow_free` namespace.
"""
@inline function auxiliary_fields(state, tile::SnowFree, evtr::AbstractEvapotranspiration)
    conductances = get_fields(state, conductance_variables(evtr))
    fluxes = get_fields(getproperty(state, nameof(tile)), flux_variables(evtr))
    return merge(conductances, fluxes)
end

"""
    $TYPEDSIGNATURES

Output fields of the evapotranspiration scheme on the snow-covered `tile`: the vapor conductance
`sublimation_conductance` and the `sublimation` rate of the saturated snow surface in the `snow` namespace,
which do not depend on the evapotranspiration scheme (see [`compute_sublimation_conductance!`](@ref) and
[`compute_sublimation!`](@ref)).
"""
@inline function auxiliary_fields(state, tile::SnowCovered, ::AbstractEvapotranspiration)
    tile_state = getproperty(state, nameof(tile))
    return (; sublimation_conductance = tile_state.sublimation_conductance, sublimation = tile_state.sublimation)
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
resistance `rₐ`, i.e. without a surface resistance factor. It is held fixed during the skin temperature solve,
like the conductances of the snow-free tile.
"""
@propagate_inbounds function compute_sublimation_conductance(i, j, grid, fields, constants::PhysicalConstants, atmos::AbstractAtmosphere)
    rₐ = aerodynamic_resistance(i, j, grid, fields, constants, atmos)
    g = 1 / rₐ
    return g
end

"""
    $TYPEDSIGNATURES

Compute and store the vapor conductance of the saturated snow surface (see
[`compute_sublimation_conductance`](@ref)) in `out.sublimation_conductance`.
"""
@propagate_inbounds function compute_sublimation_conductance!(out, i, j, grid, fields, constants::PhysicalConstants, atmos::AbstractAtmosphere)
    out.sublimation_conductance[i, j, end] = compute_sublimation_conductance(i, j, grid, fields, constants, atmos)
    return nothing
end

"""
    $TYPEDSIGNATURES

Vapor conductance of the snow surface as seen by the surface energy balance: the stored
`sublimation_conductance` of the snow-covered tile with a surface `hydrology`, or `1/rₐ` evaluated directly
without one (see [`compute_sublimation_conductance`](@ref)).
"""
@propagate_inbounds sublimation_conductance(i, j, grid, fields, ::AbstractSurfaceHydrology, ::PhysicalConstants, atmos::AbstractAtmosphere) = fields.sublimation_conductance[i, j]
@propagate_inbounds sublimation_conductance(i, j, grid, fields, ::Nothing, constants::PhysicalConstants, atmos::AbstractAtmosphere) = compute_sublimation_conductance(i, j, grid, fields, constants, atmos)

"""
    $TYPEDSIGNATURES

Sublimation rate (m/s SWE) at grid cell `i, j` of a snow surface at the `skin_temperature` in `fields` with
the vapor conductance `g`. The snow surface is treated as saturated: a bulk-aerodynamic vapor flux `g·Δq`
evaluated at the skin temperature, with `Δq` taken over ice for a sub-freezing surface (the saturation
humidity already dispatches over ice for `T ≤ 0`; see [`saturation_specific_humidity_vapor`](@ref)). The
water-vapor mass flux `ρₐ·g·Δq` is converted to a snow-water-equivalent rate via `ρ_w`. With a snow
component, this is the flux per unit snow-covered area; the grid-cell mean `f_snow·E_subl` is formed by the
surface tile aggregation. Without `g`, the stored `sublimation_conductance` in `fields` is used.
"""
@propagate_inbounds function compute_sublimation_flux(
        i, j, grid, fields,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        g
    )
    Tₛ = fields.skin_temperature[i, j]
    Δq = compute_specific_humidity_difference(i, j, grid, fields, atmos, constants, Tₛ) # over ice for Tₛ ≤ 0
    ρ_a = air_density(i, j, grid, fields, atmos, constants)
    ρ_w = constants.material.density_water
    # Kinematic humidity flux and its conversion to a snow-water-equivalent rate
    Q_h = g * Δq
    E_subl = ρ_a * Q_h / ρ_w
    return E_subl
end
@propagate_inbounds function compute_sublimation_flux(
        i, j, grid, fields,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    g = fields.sublimation_conductance[i, j]
    return compute_sublimation_flux(i, j, grid, fields, constants, atmos, g)
end

"""
    $TYPEDSIGNATURES

Compute and store the sublimation rate of the snow-covered tile from its stored conductance (see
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
    # First compute the conductance, then the flux from the stored conductance
    compute_sublimation_conductance!(out, i, j, grid, fields, constants, atmos)
    fields = merge(fields, (; sublimation_conductance = out.sublimation_conductance))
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
