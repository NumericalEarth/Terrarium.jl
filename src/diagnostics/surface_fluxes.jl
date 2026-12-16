"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the skin temperature residual of a `LandModel` over all grid
cells (see the method taking the model components). This is defined only for a model without snow: with snow,
each surface tile has its own residual (see the method taking a surface tile marker).
"""
diagnose_skin_temperature_residual(state, model::LandModel) =
    diagnose_skin_temperature_residual(state, model.grid, model.surface_energy_balance, model.constants, model.snow)

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the skin temperature residual of the surface `tile`
([`SnowFree`](@ref) or [`SnowCovered`](@ref)) of a `LandModel` with snow over all grid cells (see the method
taking the model components).
"""
diagnose_skin_temperature_residual(state, model::LandModel, tile::AbstractSurfaceTile) =
    diagnose_skin_temperature_residual(state, model.grid, tile, model.surface_energy_balance, model.constants, model.snow)

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the skin temperature residual `Tₛ_prev − Tₛ_implicit` of the
surface energy balance `seb` without snow over all grid cells on `grid`, where `Tₛ_prev` is the stored
`skin_temperature` and `Tₛ_implicit` the conduction-side inverse of the grid cell (see
[`compute_skin_temperature`](@ref)). With snow, there is no residual of the grid cell, only those of the
surface tiles (see the method taking a surface tile marker).
"""
function diagnose_skin_temperature_residual(
        state, grid,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        ::Nothing
    )
    return kernel_operation2D(state, grid, seb.skin_temperature, seb, constants) do i, j, grid, fields, skinT::ImplicitSkinTemperature, args...
        Ts_implicit = compute_skin_temperature(i, j, grid, fields, skinT, args...)
        Ts_prev = fields.skin_temperature[i, j, end]
        return Ts_prev - Ts_implicit
    end
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the skin temperature residual of the surface `tile` over all
grid cells on `grid` from the fluxes and the skin temperature stored in the tile namespace `nameof(tile)` (see
[`compute_skin_temperature_residual`](@ref)). The residual of the snow-free tile vanishes to solver tolerance
after a solve. That of the snow-covered tile vanishes while the melting-point limit is inactive and equals
`Q_melt·d_snow/(2κ_snow) ≤ 0` while it is active, where `Q_melt` is the surface-melt surplus per unit
snow-covered area (see [`compute_snow_melt_energy_flux!`](@ref)).
"""
function diagnose_skin_temperature_residual(
        state, grid,
        tile::AbstractSurfaceTile,
        seb::SurfaceEnergyBalance,
        constants::PhysicalConstants,
        snow::AbstractSnow
    )
    fields = get_fields(state, tile, seb, snow)
    location = (Center, Center, Nothing)
    return KernelFunctionOperation{location...}(compute_skin_temperature_residual, ground_domain(grid), fields, tile, seb.skin_temperature, seb, constants, snow)
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the kinematic surface humidity flux (m/s) of a `LandModel`
over all grid cells (see the method taking the model components).
"""
diagnose_surface_humidity_flux(state, model::LandModel) =
    diagnose_surface_humidity_flux(
        state, model.grid,
        get_evapotranspiration(model.surface_hydrology),
        get_canopy_interception(model.surface_hydrology),
        model.constants, model.atmosphere
    )

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the kinematic surface humidity flux (m/s) of the
`evapotranspiration` scheme over all grid cells on `grid` (see [`compute_surface_humidity_flux`](@ref)).
"""
function diagnose_surface_humidity_flux(
        state, grid,
        evapotranspiration::AbstractEvapotranspiration,
        interception::AbstractCanopyInterception,
        constants::PhysicalConstants,
        atmos::AbstractAtmosphere
    )
    return kernel_operation2D(compute_surface_humidity_flux, state, grid, evapotranspiration, interception, constants, atmos)
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the grid-cell evapotranspiration flux (m/s liquid water) of a
`LandModel` over all grid cells (see the method taking the model components).
"""
diagnose_evaporation_flux(state, model::LandModel) =
    diagnose_evaporation_flux(state, model.grid, get_evapotranspiration(model.surface_hydrology))

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the evapotranspiration flux (m/s liquid water) of the
surface `tile` of a `LandModel` with snow over all grid cells, per unit area of the tile (see the methods
taking the model components and a surface tile marker).
"""
diagnose_evaporation_flux(state, model::LandModel, tile::AbstractSurfaceTile) =
    diagnose_evaporation_flux(state, model.grid, tile, get_evapotranspiration(model.surface_hydrology))

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the grid-cell evapotranspiration flux (m/s liquid water) over
all grid cells on `grid`, i.e. the sum of the stored grid-cell evapotranspiration fluxes of the
`evapotranspiration` scheme (see [`total_evapotranspiration_flux`](@ref)). With snow, these are already the
grid-cell means formed by the surface tile aggregation, so no snow-cover scaling is applied here: for the
snow-covered area fraction `f`, the grid-cell flux is `(1 − f)` times that of the snow-free tile, and the
grid-cell `sublimation` is `f` times that of the snow-covered tile (see the methods taking a surface tile
marker).
"""
function diagnose_evaporation_flux(state, grid, evapotranspiration::AbstractEvapotranspiration)
    return kernel_operation2D(total_evapotranspiration_flux, state, grid, evapotranspiration)
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the evapotranspiration flux `Eˢᶠ` of the snow-free `tile` per
unit snow-free area over all grid cells on `grid`, i.e. the sum of the evapotranspiration fluxes stored in
the `snow_free` namespace (see [`total_evapotranspiration_flux`](@ref)).
"""
function diagnose_evaporation_flux(state, grid, tile::SnowFree, evapotranspiration::AbstractEvapotranspiration)
    fields = get_fields(state, tile, evapotranspiration)
    location = (Center, Center, Nothing)
    return KernelFunctionOperation{location...}(total_evapotranspiration_flux, ground_domain(grid), fields, evapotranspiration)
end

"""
    $TYPEDSIGNATURES

Return a `KernelFunctionOperation` that computes the evaporation flux of the snow-covered `tile` per unit
snow-covered area over all grid cells on `grid`, i.e. its sublimation `E_subl` stored in the `snow` namespace
(see [`total_evapotranspiration_flux`](@ref) for [`SnowCovered`](@ref)).
"""
function diagnose_evaporation_flux(state, grid, tile::SnowCovered, evapotranspiration::AbstractEvapotranspiration)
    fields = get_fields(state, tile, evapotranspiration)
    location = (Center, Center, Nothing)
    return KernelFunctionOperation{location...}(total_evapotranspiration_flux, ground_domain(grid), fields, tile)
end
