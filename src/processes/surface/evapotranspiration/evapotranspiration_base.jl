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
`snow` namespace and computed at the snow-covered skin temperature (see [`compute_sublimation_flux`](@ref)).
The root variables keep their names and hold the grid-cell values read by the soil, canopy, and snow
processes, formed by the surface tile aggregation (see [`compute_aggregated_evapotranspiration!`](@ref)):
the fluxes as grid-cell means `(1 − f_snow)·Eˢᶠ`, the conductances as the snow-free tile values, and the root
`sublimation` (an input of the snow component) as the grid-cell mean `f_snow·E_subl` of the per-area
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
        tile::SnowFree,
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

Compute the sublimation of the snow-covered surface tile: the `sublimation` rate per unit snow-covered area
is stored in the `snow` namespace (see [`compute_sublimation!`](@ref)), evaluated at the skin temperature of
the snow-covered tile (see [`get_fields`](@ref)). The snow surface is saturated, so the sublimation does not
depend on the evapotranspiration scheme `evtr` or on the soil and vegetation; the tiled surface energy
balance recomputes it at the solved skin temperature of the tile.
"""
function compute_auxiliary!(
        state, grid,
        tile::SnowCovered,
        evtr::AbstractEvapotranspiration,
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil},
        vegetation::Optional{AbstractVegetation},
        snow::AbstractSnow
    )
    out = (; sublimation = getproperty(state, nameof(tile)).sublimation)
    fields = get_fields(state, tile, evtr, atmos; except = out)
    launch!(grid, XY, compute_sublimation_kernel!, out, fields, constants, atmos)
    return nothing
end

"""
    $TYPEDSIGNATURES

Sublimation rate (m/s SWE) at grid cell `i, j` of a snow surface at the `skin_temperature` in `fields`. The
snow surface is treated as saturated: a bulk-aerodynamic vapor flux `Δq/rₐ` evaluated at the skin
temperature, with `Δq` taken over ice for a sub-freezing surface (the saturation humidity already dispatches
over ice for `T ≤ 0`; see [`saturation_specific_humidity_vapor`](@ref)). The water-vapor mass flux `ρₐ·Δq/rₐ`
is converted to a snow-water-equivalent rate via `ρ_w`. With a snow component, this is the flux per unit
snow-covered area; the grid-cell mean `f_snow·E_subl` is formed by the surface tile aggregation.
"""
@propagate_inbounds function compute_sublimation_flux(
        i, j, grid, fields,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    Tₛ = fields.skin_temperature[i, j]
    rₐ = aerodynamic_resistance(i, j, grid, fields, atmos)
    Δq = compute_specific_humidity_difference(i, j, grid, fields, atmos, constants, Tₛ) # over ice for Tₛ ≤ 0
    ρ_a = air_density(i, j, grid, fields, atmos, constants)
    ρ_w = constants.material.density_water
    E_subl = ρ_a * (Δq / rₐ) / ρ_w
    return E_subl
end

"""
    $TYPEDSIGNATURES

Compute and store the sublimation rate of the snow-covered tile (see [`compute_sublimation_flux`](@ref)) in
`out.sublimation`.
"""
@propagate_inbounds function compute_sublimation!(
        out, i, j, grid, fields,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    out.sublimation[i, j, end] = compute_sublimation_flux(i, j, grid, fields, constants, atmos)
    return nothing
end

"""
    $TYPEDSIGNATURES

Store the grid-cell means of the evapotranspiration of the surface tiles in the root fields `out` for the
snow-covered area fraction `f`: the fluxes and conductances of the snow-free tile (`fields_snow_free`; see
the methods of this function for the evapotranspiration schemes) and the root `sublimation` as `f·E_subl` of
the snow-covered tile (`fields_snow`), as the snow mass balance expects.
"""
@propagate_inbounds function compute_aggregated_evapotranspiration!(out, i, j, grid, fields_snow_free, fields_snow, f, evtr::AbstractEvapotranspiration)
    compute_aggregated_evapotranspiration!(out, i, j, grid, fields_snow_free, f, evtr)
    out.sublimation[i, j, end] = f * fields_snow.sublimation[i, j, end]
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
