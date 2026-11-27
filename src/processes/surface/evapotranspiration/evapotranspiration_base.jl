"""
    $TYPEDSIGNATURES

Without snow, the variables of the evapotranspiration scheme are not split into surface tiles.
"""
variables(evtr::AbstractEvapotranspiration, ::Nothing) = variables(evtr)

"""
    $TYPEDSIGNATURES

Variables of the evapotranspiration scheme `evtr` coupled to a snow component. Evapotranspiration belongs
to the snow-free surface tile, so the auxiliary variables (conductances and fluxes) are replicated in the
`snow_free` namespace, where they hold the values per unit snow-free area at the snow-free skin temperature.
The snow-covered tile sublimates instead; its `sublimation` rate per unit snow-covered area is declared in the
`snow` namespace. The root variables keep their names and hold the grid-cell values read by the soil, canopy,
and snow processes, formed by the surface tile aggregation (see [`compute_aggregated_evapotranspiration!`](@ref)):
the fluxes as grid-cell means `(1 − f_snow)·Eˢᶠ` and the conductances as the snow-free tile values. The root
`sublimation` (an input of the snow component) is the grid-cell mean `f_snow·E_subl` of the per-area
`snow => sublimation`.
"""
function variables(evtr::AbstractEvapotranspiration, ::AbstractSnow)
    root_vars = variables(evtr)
    snow_tile_vars = (
        auxiliary(:sublimation, Surface(XY()), units = u"m/s", desc = "Sublimation rate per unit snow-covered area (SWE)"),
    )
    tile_namespaces = (
        namespace(:snow_free, auxiliary_variables(root_vars)),
        namespace(:snow, snow_tile_vars),
    )
    return tuplejoin(root_vars, tile_namespaces)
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
        tile::AbstractSurfaceTile,
        evaporation::AbstractEvapotranspiration,
        interception::NoCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil},
        vegetation::Nothing,
        snow::Optional{AbstractSnow},
        args...
    )
    return compute_auxiliary!(state, grid, tile, evaporation, interception, constants, atmos, soil, snow)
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
