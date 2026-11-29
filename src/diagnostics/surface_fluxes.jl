"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the skin temperature residual over all grid cells.
"""
diagnose_skin_temperature_residual(state, model::LandModel) = diagnose_skin_temperature_residual(state, model, model.surface_energy_balance, model.snow)
function diagnose_skin_temperature_residual(
        state,
        model::AbstractModel,
        seb::SurfaceEnergyBalance,
        args...
    )
    return kernel_operation2D(state, model.grid, seb.skin_temperature, seb, model.constants) do i, j, grid, fields, skinT::ImplicitSkinTemperature, args...
        Ts_implicit = compute_skin_temperature(i, j, grid, fields, SnowFree(), skinT, args...)
        Ts_prev = fields.skin_temperature[i, j, end]
        return Ts_prev - Ts_implicit
    end
end

"""
    $TYPEDSIGNATURES

With snow, return a `KernelFunctionOperation` that computes the skin temperature residual of the snow-free
tile over all grid cells (see the method taking a surface tile marker).
"""
diagnose_skin_temperature_residual(state, model::AbstractModel, seb::SurfaceEnergyBalance, snow::AbstractSnow) =
    diagnose_skin_temperature_residual(state, model, seb, snow, SnowFree())

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the skin temperature residual of the surface `tile`
([`SnowFree`](@ref) or [`SnowCovered`](@ref)) of a `LandModel` with snow over all grid cells.
"""
diagnose_skin_temperature_residual(state, model::LandModel, tile::AbstractSnowTile) =
    diagnose_skin_temperature_residual(state, model, model.surface_energy_balance, model.snow, tile)

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the skin temperature residual of the surface `tile` over all
grid cells from the fluxes and the skin temperature stored in the tile namespace `nameof(tile)` (see
[`compute_skin_temperature_residual`](@ref)). The residual of the snow-free tile vanishes to solver tolerance
after a solve. That of the snow-covered tile vanishes while the melting-point limit is inactive and equals
`Q_melt·d_snow/(2κ_snow) ≤ 0` while it is active, where `Q_melt` is the surface-melt surplus per unit
snow-covered area (see [`compute_snow_tile_fluxes!`](@ref)).
"""
function diagnose_skin_temperature_residual(
        state,
        model::AbstractModel,
        seb::SurfaceEnergyBalance,
        snow::AbstractSnow,
        tile::AbstractSnowTile
    )
    fields = get_fields(state, tile, seb, snow)
    location = (Center, Center, Nothing)
    return KernelFunctionOperation{location...}(compute_skin_temperature_residual, ground_domain(model.grid), fields, tile, seb.skin_temperature, seb, model.constants, snow)
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the kinematic surface humidity flux [m/s] over all grid cells.
"""
diagnose_surface_humidity_flux(state, model::LandModel) =
    diagnose_surface_humidity_flux(state, model, get_evapotranspiration(model.surface_hydrology), model.constants, model.atmosphere)

function diagnose_surface_humidity_flux(
        state,
        model::AbstractModel,
        evapotranspiration::AbstractEvapotranspiration,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    return kernel_operation2D(compute_surface_humidity_flux, state, model.grid, evapotranspiration, constants, atmos)
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the grid-cell evapotranspiration flux (m/s liquid water) over
all grid cells, i.e. the sum of the stored grid-cell evapotranspiration fluxes (see
[`total_evapotranspiration_flux`](@ref)). With snow, these are already the grid-cell means formed by the
surface tile aggregation, so no snow-cover scaling is applied here.
"""
diagnose_evaporation_flux(state, model::LandModel) =
    diagnose_evaporation_flux(state, model, get_evapotranspiration(model.surface_hydrology))

function diagnose_evaporation_flux(state, model::AbstractModel, evapotranspiration::AbstractEvapotranspiration)
    return kernel_operation2D(total_evapotranspiration_flux, state, model.grid, evapotranspiration)
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the evapotranspiration flux (m/s liquid water) of the
surface `tile` of a `LandModel` with snow over all grid cells, per unit area of the tile (see the methods
for [`SnowFree`](@ref) and [`SnowCovered`](@ref)). For the snow-covered area fraction `f`, the grid-cell flux of
[`diagnose_evaporation_flux`](@ref) without a tile is `(1 − f)` times that of the snow-free tile, and the
grid-cell `sublimation` is `f` times that of the snow-covered tile.
"""
diagnose_evaporation_flux(state, model::LandModel, tile::AbstractSnowTile) =
    diagnose_evaporation_flux(state, model, get_evapotranspiration(model.surface_hydrology), tile)

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the evapotranspiration flux `Eˢᶠ` of the snow-free `tile` per
unit snow-free area over all grid cells, i.e. the sum of the evapotranspiration fluxes stored in the
`snow_free` namespace (see [`total_evapotranspiration_flux`](@ref)).
"""
function diagnose_evaporation_flux(state, model::AbstractModel, evapotranspiration::AbstractEvapotranspiration, tile::SnowFree)
    fields = get_fields(state, tile, evapotranspiration)
    location = (Center, Center, Nothing)
    return KernelFunctionOperation{location...}(total_evapotranspiration_flux, ground_domain(model.grid), fields, evapotranspiration)
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the evaporation flux of the snow-covered `tile` per unit
snow-covered area over all grid cells, i.e. its sublimation `E_subl` stored in the `snow` namespace (see
[`total_evapotranspiration_flux`](@ref) for [`SnowCovered`](@ref)); it does not depend on the
evapotranspiration scheme.
"""
function diagnose_evaporation_flux(state, model::AbstractModel, evapotranspiration::AbstractEvapotranspiration, tile::SnowCovered)
    fields = get_fields(state, tile, evapotranspiration)
    location = (Center, Center, Nothing)
    return KernelFunctionOperation{location...}(total_evapotranspiration_flux, ground_domain(model.grid), fields, tile)
end
