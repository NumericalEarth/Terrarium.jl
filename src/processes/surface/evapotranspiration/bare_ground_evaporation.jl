"""
    BareGroundEvaporation{NF, GR} <: AbstractEvapotranspiration

Evaporation scheme for bare ground that calculates the humidity flux as

```math
E = \\beta \\frac{\\Delta q}{r_a}
```
where `Δq` is the specific humidity difference, `rₐ` is aerodynamic resistance,
and `β` is an evaporation limiting factor.
"""
struct BareGroundEvaporation{NF, GR <: AbstractGroundEvaporationResistanceFactor} <: AbstractEvapotranspiration{NF}
    "Parameterization for ground resistance to evaporation/sublimation"
    ground_resistance::GR
end

BareGroundEvaporation(
    ::Type{NF};
    ground_resistance::GR = SoilMoistureResistanceFactor(NF)
) where {NF, GR} = BareGroundEvaporation{NF, GR}(ground_resistance)

@propagate_inbounds ground_evapotranspiration_flux(i, j, grid, fields, evaporation::BareGroundEvaporation, args...) = fields.evaporation_ground[i, j]

""" $TYPEDSIGNATURES """
@inline ground_evaporation_conductance(::BareGroundEvaporation, β, rₐ) = β / rₐ

"""
    $TYPEDSIGNATURES

Evaluate the bare-ground, kinematic surface humidity flux [m/s] from the current skin temperature and
evaporation conductance in `fields`.
"""
@propagate_inbounds function compute_surface_humidity_flux(
        i, j, grid, fields,
        evaporation::BareGroundEvaporation,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        args...
    )
    Qh_gnd = compute_surface_humidity_fluxes(i, j, grid, fields, evaporation, constants, atmos)
    return Qh_gnd
end

"""
    $TYPEDSIGNATURES

Total evapotranspiration flux (m/s liquid water) stored in `fields`, i.e. the ground evaporation.
"""
@propagate_inbounds total_evapotranspiration_flux(i, j, grid, fields, ::BareGroundEvaporation) = fields.evaporation_ground[i, j, end]

# Top-level interface methods

variables(evaporation::BareGroundEvaporation) = (
    conductance_variables(evaporation)...,
    auxiliary(:evaporation_ground, Ground(XY()), units = u"m/s", desc = "Ground evaporation flux in meters liquid water height"),
    input(:skin_temperature, Surface(XY()), units = u"°C", desc = "Skin temperature of the surface"),
)

""" $TYPEDSIGNATURES """
conductance_variables(::BareGroundEvaporation) = (
    # Skin-driven vapor conductance β/rₐ (independent of skin temperature; held fixed during the SEB solve)
    auxiliary(:ground_evaporation_conductance, Ground(XY()), units = u"m/s", desc = "Ground evaporation vapor conductance"),
)

""" $TYPEDSIGNATURES """
function compute_auxiliary!(
        state, grid,
        evaporation::BareGroundEvaporation,
        ::NoCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil} = nothing,
        snow::Optional{AbstractSnow} = nothing,
    )
    out = auxiliary_fields(state, evaporation)
    fields = get_fields(state, evaporation, atmos, soil; except = out)
    launch!(grid, XY, compute_auxiliary_kernel!, out, fields, evaporation, constants, atmos, soil)
    return nothing
end

"""
    $TYPEDSIGNATURES

Compute the bare-ground evaporation on the snow-free surface `tile`: the conductance and flux are stored in
the namespace of the tile (see [`auxiliary_fields`](@ref)), per unit snow-free area, and evaluated at the
skin temperature of the tile (see [`get_fields`](@ref)). The snow-covered tile sublimates instead (see
[`compute_sublimation!`](@ref)).
"""
function compute_auxiliary!(
        state, grid,
        tile::SnowFree,
        evaporation::BareGroundEvaporation,
        ::NoCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil} = nothing
    )
    out = auxiliary_fields(state, tile, evaporation)
    fields = get_fields(state, tile, evaporation, atmos, soil; except = out)
    launch!(grid, XY, compute_auxiliary_kernel!, out, fields, evaporation, constants, atmos, soil)
    return nothing
end

"""
    $TYPEDSIGNATURES

Compute the sublimation of the snow-covered surface `tile` for bare ground: the vapor conductance
`sublimation_conductance` and the `sublimation` rate per unit snow-covered area are stored in the `snow`
namespace (see [`auxiliary_fields`](@ref), [`compute_sublimation_conductance!`](@ref), and
[`compute_sublimation!`](@ref)), the rate evaluated at the skin temperature of the tile (see
[`get_fields`](@ref)). The snow surface is saturated, so the sublimation does not depend on the ground
resistance of the scheme nor on the `soil`; the tiled surface energy balance recomputes the rate at the solved
skin temperature of the tile.
"""
function compute_auxiliary!(
        state, grid,
        tile::SnowCovered,
        evaporation::BareGroundEvaporation,
        ::NoCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil} = nothing
    )
    out = auxiliary_fields(state, tile, evaporation)
    fields = get_fields(state, tile, evaporation, atmos; except = out)
    launch!(grid, XY, compute_sublimation_kernel!, out, fields, constants, atmos)
    return nothing
end

# Kernel functions

"""
    $TYPEDSIGNATURES

Compute the skin-driven ground evaporation vapor conductance β/rₐ at grid cell `i, j` for the
given bare-ground `evaporation` scheme. This conductance is independent of the skin temperature.
"""
@propagate_inbounds function compute_evapotranspiration_conductances(
        i, j, grid, fields,
        evaporation::BareGroundEvaporation,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil} = nothing
    )
    rₐ = aerodynamic_resistance(i, j, grid, fields, atmos) # aerodynamic resistance
    β = ground_evaporation_resistance_factor(i, j, grid, fields, evaporation.ground_resistance, soil)
    g_gnd = ground_evaporation_conductance(evaporation, β, rₐ)
    return g_gnd
end

"""
    $TYPEDSIGNATURES

Compute and store the skin-driven ground evaporation vapor conductance on `grid` for the given
bare-ground `evaporation` scheme.
"""
@propagate_inbounds function compute_evapotranspiration_conductances!(
        out, i, j, grid, fields,
        evaporation::BareGroundEvaporation,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil} = nothing
    )
    g_gnd = compute_evapotranspiration_conductances(i, j, grid, fields, evaporation, constants, atmos, soil)
    out.ground_evaporation_conductance[i, j, end] = g_gnd
    return out
end

@propagate_inbounds function compute_surface_humidity_fluxes(
        i, j, grid, fields,
        evaporation::BareGroundEvaporation,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    Ts = fields.skin_temperature[i, j]
    g = fields.ground_evaporation_conductance[i, j]
    Δq = compute_specific_humidity_difference(i, j, grid, fields, atmos, constants, Ts)
    Qh_gnd = humidity_flux(evaporation, Δq, g)
    return Qh_gnd
end

"""
    $TYPEDSIGNATURES

Compute the ground evaporation flux `evaporation_ground` (m/s liquid water) at `i, j` from the stored ground
evaporation conductance and the current skin temperature, and store it in `out`. The flux is per unit area of
the surface it is evaluated on (the grid cell without snow, or the snow-free tile with snow); with snow, the
grid-cell mean `(1 − f_snow)·E` is formed by the surface tile aggregation (see
[`compute_grid_evapotranspiration!`](@ref)).
"""
@propagate_inbounds function compute_evapotranspiration_fluxes!(
        out, i, j, grid, fields,
        evaporation::BareGroundEvaporation{NF},
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
    ) where {NF}
    # Compute raw evaporation flux
    Qh_gnd = compute_surface_humidity_fluxes(i, j, grid, fields, evaporation, constants, atmos)
    # Get air/water densities
    ρ_a = air_density(i, j, grid, fields, atmos, constants)
    ρ_w = constants.material.density_water
    # Scale by the air-water density ratio to get the evaporative flux E_gnd per unit area of the surface it
    # is evaluated on; with snow, the grid-cell mean (1 − f_snow)·E_gnd is formed by the tile aggregation
    E_gnd = Qh_gnd * ρ_a / ρ_w
    out.evaporation_ground[i, j, end] = E_gnd
    return out
end

"""
    $TYPEDSIGNATURES

Store the grid-cell means `(1 − f)·Eˢᶠ` of the evapotranspiration fluxes of the snow-free tile
(`fields.snow_free`) in the root fields `out`, for the snow-covered area fraction `f` of `snow` (see the
generic method of this function).
"""
@propagate_inbounds function compute_grid_evapotranspiration!(out, i, j, grid, fields, ::BareGroundEvaporation, snow::AbstractSnow)
    f = snow_cover_fraction(i, j, grid, fields, snow)
    # Per-area ground evaporation of the snow-free tile
    E_gnd = fields.snow_free.evaporation_ground[i, j, end]
    # Grid-cell mean (1 − f)·Eˢᶠ
    out.evaporation_ground[i, j, end] = (1 - f) * E_gnd
    return nothing
end

# Kernels


@kernel inbounds = true function compute_auxiliary_kernel!(
        out, grid, fields,
        evapotranspiration::BareGroundEvaporation,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere,
        soil::Optional{AbstractSoil} = nothing,
    )
    i, j = @index(Global, NTuple)

    # First compute conductances
    compute_evapotranspiration_conductances!(out, i, j, grid, fields, evapotranspiration, constants, atmos, soil)
    # TODO: Annoyingly, we need to explicitly add these to `fields`; need a better solution to this problem
    conductances = (ground_evaporation_conductance = out.ground_evaporation_conductance,)
    fields = merge(fields, conductances)
    # Compute ET fluxes from stored conductances
    compute_evapotranspiration_fluxes!(out, i, j, grid, fields, evapotranspiration, constants, atmos)
end
