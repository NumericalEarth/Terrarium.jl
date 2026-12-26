"""
    $TYPEDSIGNATURES

Launch [`compute_snow_interface_fluxes!`](@ref) to diagnose the snow↔surface/soil coupling fluxes from the
snow state and the surface energy balance outputs: the blended soil-top heat flux (`soil_heat_flux`) and the
grid-cell-mean snow-base flux (`snow_basal_heat_flux`), which drives the snowpack's own energy tendency
together with the snow-top flux `snow_surface_heat_flux`. With the tiled [`SurfaceEnergyBalance`](@ref),
the snow-top flux is computed from the snow-covered tile by [`solve_surface_energy_balance!`](@ref); with a
[`PrescribedSurfaceEnergyBalance`](@ref), it is computed here (see [`compute_snow_top_fluxes!`](@ref)). The
snow surface `sublimation` is computed by the evapotranspiration on the snow-covered tile in both cases.
Must run after the surface energy balance (which sets `ground_heat_flux` and the skin temperature). No-op
when there is no snowpack (`snow === nothing`).
"""
compute_snow_interface_fluxes!(state, grid, ::Nothing, args...) = nothing
function compute_snow_interface_fluxes!(
        state, grid,
        snow::SingleLayerSnow,
        seb::AbstractSurfaceEnergyBalance,
        soil::AbstractSoil,
        constants::PhysicalConstants
    )
    out = (
        soil_heat_flux = state.soil_heat_flux,
        snow_basal_heat_flux = state.snow_basal_heat_flux,
        snow_surface_heat_flux = state.snow_surface_heat_flux,
    )
    fields = get_fields(state, snow, seb, soil)
    launch!(grid, XY, compute_snow_interface_fluxes_kernel!, out, fields, snow, seb, soil, constants)
    return nothing
end

"""
    $TYPEDSIGNATURES

Snow→soil basal conductive heat flux `Q_base` (W/m²) at grid cell `i, j`, positive upward (soil → snow),
`Q_base = κ_base (T_soil − T_snow) / Δz_base`, between the midpoints of the uppermost soil cell and the snow
layer, `Δz_base = (Δz_soil + d_snow) / 2` apart, with the interface conductivity `κ_base` from
[`compute_snow_basal_thermal_conductivity`](@ref). The snow thickness is floored at
[`min_snow_conduction_thickness`](@ref).
"""
@propagate_inbounds function compute_snow_basal_heat_flux(
        i, j, grid, fields,
        snow::SingleLayerSnow,
        soil::AbstractSoil,
        constants::PhysicalConstants
    )
    κ_soil = compute_soil_top_thermal_conductivity(i, j, grid, fields, soil)
    Δz_soil = soil_top_thickness(i, j, grid)
    ρ_snow = compute_snow_density(i, j, grid, fields, snow.density)
    κ_snow = compute_thermal_conductivity(snow, constants.material, ρ_snow)
    d_snow = max(fields.snow_depth[i, j], min_snow_conduction_thickness(i, j, grid, fields, snow))
    T_soil = fields.ground_temperature[i, j]
    T_snow = fields.snow_temperature[i, j]
    κ_base = compute_snow_basal_thermal_conductivity(κ_soil, κ_snow, Δz_soil, d_snow)
    Δz_base = (Δz_soil + d_snow) / 2
    return κ_base * (T_soil - T_snow) / Δz_base
end

"""
    $TYPEDSIGNATURES

Return the thermal conductivity `κ_base` (W/m/K) of the snow–soil interface, the harmonic mean
`κ_base = (Δz_soil + d_snow) / (Δz_soil / κ_soil + d_snow / κ_snow)` of the soil and snow conductivities
weighted by the thickness `Δz_soil` of the uppermost soil cell and the snow thickness `d_snow`.
"""
@inline compute_snow_basal_thermal_conductivity(κ_soil, κ_snow, Δz_soil, d_snow) =
    (Δz_soil + d_snow) / (Δz_soil / κ_soil + d_snow / κ_snow)

"""
    $TYPEDSIGNATURES

Return the thermal conductivity `κ_soil` (W/m/K) of the uppermost soil cell at grid cell `i, j`.
"""
@propagate_inbounds function compute_soil_top_thermal_conductivity(i, j, grid, fields, soil::AbstractSoil)
    strat = get_stratigraphy(soil)
    hydrology = get_hydrology(soil)
    bgc = get_biogeochemistry(soil)
    energy = get_energy_balance(soil)
    k = ground_domain(grid).Nz
    composition = soil_composition(i, j, k, grid, fields, strat, hydrology, bgc)
    return compute_thermal_conductivity(energy.thermal_properties, composition)
end

# Thickness of the uppermost soil cell at grid cell `i, j`.
@propagate_inbounds function soil_top_thickness(i, j, grid)
    ground_grid = ground_domain(grid)
    return Δzᵃᵃᶜ(i, j, ground_grid.Nz, ground_grid)
end

"""
    $TYPEDSIGNATURES

Snow-top conductive heat flux `Gˢⁿ` (W/m²) at grid cell `i, j` (positive upward, i.e. energy leaving the snow
top into the skin), `Gˢⁿ = 2κ_snow(T_snow − T_skin)/max(d_snow, d_min)`, with the snow conduction target of
the skin temperature solve (see the method of [`Terrarium.thermal_interface`](@ref) for [`SnowCovered`](@ref)),
which does not depend on the skin temperature scheme `skinT`, and the `skin_temperature` in `fields`. This is a
per-unit-snow-area flux. With a [`PrescribedSurfaceEnergyBalance`](@ref), the snow-top flux `Q_top` of the
snowpack energy tendency ([`compute_snow_energy_tendency`](@ref)) is this conductive flux, as the grid-cell mean
`f_snow·Gˢⁿ` (see [`compute_snow_top_fluxes!`](@ref)); with the tiled [`SurfaceEnergyBalance`](@ref), `Q_top` is the demand of the snow-covered tile
instead, which equals `Gˢⁿ` at the tile's skin temperature unless the snow surface is melting.
"""
@propagate_inbounds function compute_snow_surface_heat_flux(
        i, j, grid, fields,
        snow::SingleLayerSnow,
        skinT::AbstractSkinTemperature,
        constants::PhysicalConstants
    )
    T_snow, κ_snow, d_snow = thermal_interface(i, j, grid, fields, SnowCovered(), skinT, constants, snow)
    Tₛ = fields.skin_temperature[i, j, end]
    Gˢⁿ = 2 * κ_snow * (T_snow - Tₛ) / d_snow
    return Gˢⁿ
end

"""
    $TYPEDSIGNATURES

Diagnose the snow↔surface/soil coupling fluxes at grid cell `i, j`, run after the surface energy balance:
the blended soil-top heat flux `f·Q_base + (1 − f)·G` (with `G` the bare-ground `ground_heat_flux`; used
only as the soil's top boundary condition) and the grid-cell-mean snow-base flux `f·Q_base` (see
[`compute_snow_basal_heat_flux`](@ref)). The snow-top heat flux `snow_surface_heat_flux` is stored by
[`compute_snow_top_fluxes!`](@ref), which is a no-op for the tiled surface energy balance that computes it
from the snow-covered tile. All snowpack fluxes are grid-cell means scaled by the snow cover
fraction `f` since the snow state is a grid-cell mean. The column (soil + snow) then loses
`(1 − f)·G + snow_surface_heat_flux`, the flux delivered to the skin.
"""
@propagate_inbounds function compute_snow_interface_fluxes!(
        out, i, j, grid, fields,
        snow::SingleLayerSnow,
        seb::AbstractSurfaceEnergyBalance,
        soil::AbstractSoil,
        constants::PhysicalConstants
    )
    f = snow_cover_fraction(i, j, grid, fields, snow)
    G = fields.ground_heat_flux[i, j, end]
    Q_base = compute_snow_basal_heat_flux(i, j, grid, fields, snow, soil, constants)
    out.soil_heat_flux[i, j, end] = f * Q_base + (one(f) - f) * G
    out.snow_basal_heat_flux[i, j, end] = f * Q_base
    # Snow-top heat flux (no-op with the tiled surface energy balance, which stores it)
    compute_snow_top_fluxes!(out, i, j, grid, fields, snow, seb, constants)
    return nothing
end

@kernel inbounds = true function compute_snow_interface_fluxes_kernel!(out, grid, fields, snow::SingleLayerSnow, args::Vararg{Any, N}) where {N}
    i, j = @index(Global, NTuple)
    compute_snow_interface_fluxes!(out, i, j, grid, fields, snow, args...)
end
