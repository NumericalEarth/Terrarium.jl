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
tile over all grid cells.
"""
function diagnose_skin_temperature_residual(
        state,
        model::AbstractModel,
        seb::SurfaceEnergyBalance,
        snow::AbstractSnow
    )
    fields = get_fields(state, SnowFree(), seb, snow)
    function snow_free_skin_temperature_residual(i, j, grid, fields, skinT::ImplicitSkinTemperature, args...)
        Ts_implicit = compute_skin_temperature(i, j, grid, fields, SnowFree(), skinT, args...)
        Ts_prev = fields.skin_temperature[i, j, end]
        return Ts_prev - Ts_implicit
    end
    location = (Center, Center, Nothing)
    return KernelFunctionOperation{location...}(snow_free_skin_temperature_residual, ground_domain(model.grid), fields, seb.skin_temperature, seb, model.constants, snow)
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
