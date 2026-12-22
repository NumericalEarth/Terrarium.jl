using Terrarium
using Test

using Terrarium: InputVariable, Namespace, varname

# Variables of a tuple that are not namespaces, and the namespaces of a tuple, respectively
root_variables(vars::Tuple) = filter(var -> !isa(var, Namespace), vars)
variable_namespaces(vars::Tuple) = filter(var -> isa(var, Namespace), vars)

@testset "Surface tiles: root and tile variables of the SEB" begin
    NF = Float64
    seb = SurfaceEnergyBalance(NF)
    snow = SingleLayerSnow(NF)

    # Without snow, there are no tiles
    @test Terrarium.variables(seb, nothing) == Terrarium.variables(seb)

    vars = Terrarium.variables(seb, snow)
    namespaces = variable_namespaces(vars)
    @test map(varname, namespaces) == (:snow_free, :snow)
    # The root keeps the grid-cell skin temperature, fluxes, albedo, and emissivity, but no melt flux
    root_names = map(varname, root_variables(vars))
    for name in (:skin_temperature, :surface_shortwave_up, :surface_longwave_up, :surface_net_radiation, :sensible_heat_flux, :latent_heat_flux, :ground_heat_flux, :albedo, :emissivity, :ground_temperature)
        @test name ∈ root_names
    end
    @test :snow_melt_energy_flux ∉ root_names
    # Each tile owns the auxiliaries of the SEB but no input; the snow-covered tile adds its melt flux
    tile_names = map(varname, Terrarium.auxiliary_variables(Terrarium.variables(seb)))
    @test :skin_temperature ∈ tile_names
    @test :ground_temperature ∉ tile_names
    for ns in namespaces
        tile_vars = Terrarium.variables(ns)
        @test !any(var -> isa(var, InputVariable), tile_vars)
    end
    snow_free_ns, snow_ns = namespaces
    @test map(varname, Terrarium.variables(snow_free_ns)) == tile_names
    @test map(varname, Terrarium.variables(snow_ns)) == (tile_names..., :snow_melt_energy_flux)

    # The prescribed SEB is owned by the coupler and is not tiled
    prescribed_seb = PrescribedSurfaceEnergyBalance(NF)
    @test Terrarium.variables(prescribed_seb, snow) == Terrarium.variables(prescribed_seb)
    @test isempty(variable_namespaces(Terrarium.variables(prescribed_seb, snow)))
end

@testset "Surface tiles: LandModel root and tile variables" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 20))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    configurations = (
        (; vegetation = nothing),
        (;),
        (; vegetation = nothing, surface_energy_balance = PrescribedSurfaceEnergyBalance(NF)),
    )
    for kwargs in configurations
        model = LandModel(grid; soil, snow = SingleLayerSnow(NF), kwargs...)
        seb, hydrology = model.surface_energy_balance, model.surface_hydrology
        vars = Terrarium.variables(model)
        # The root holds the variables of the processes
        root_names = map(varname, root_variables(vars))
        for var in (Terrarium.variables(seb)..., Terrarium.variables(hydrology)...)
            @test varname(var) ∈ root_names
        end
        # Each tile namespace holds the variables of the processes on that tile
        for tile in (SnowFree(), SnowCovered())
            expected = map(varname, (Terrarium.variables(tile, seb)..., Terrarium.variables(tile, hydrology)...))
            namespaces = filter(var -> isa(var, Namespace) && varname(var) == nameof(tile), vars)
            @test map(varname, Terrarium.tuplejoin(map(Terrarium.variables, namespaces)...)) == expected
            @test all(var -> isa(var, Terrarium.AuxiliaryVariable), Terrarium.variables(tile, seb))
        end
    end
    # The ground evaporation resistance factor is at the root only
    evtr = PALADYNCanopyEvapotranspiration(NF)
    @test :ground_evaporation_resistance_factor ∈ map(varname, Terrarium.variables(evtr))
    @test :ground_evaporation_resistance_factor ∉ map(varname, Terrarium.variables(SnowFree(), evtr))
    @test map(varname, Terrarium.variables(SnowCovered(), evtr)) == (:sublimation,)
end

@testset "Surface tiles: LandModel state" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 20))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    initializers = (
        temperature = (x, z) -> 1.0 - 0.02 * z,
        saturation_water_ice = (x, z) -> 0.5,
        snow_water_equivalent = 0.05,
        snow_temperature = -3.0,
    )

    @testset "with snow" begin
        model = LandModel(grid; soil, snow = SingleLayerSnow(NF), vegetation = nothing)
        integrator = initialize(model; initializers)
        state = integrator.state
        @test :snow ∈ Terrarium.namespace_names(state)
        @test :snow_free ∈ Terrarium.namespace_names(state)
        # get_fields merges the tile namespaces declared by the surface energy balance and the hydrology
        seb, hydrology, snow = model.surface_energy_balance, model.surface_hydrology, model.snow
        fields = Terrarium.get_fields(state, Terrarium.tuplejoin(Terrarium.variables(seb, snow), Terrarium.variables(hydrology, snow)))
        @test :skin_temperature ∈ keys(fields.snow_free)
        @test :evaporation_ground ∈ keys(fields.snow_free)
        @test :ground_evaporation_resistance_factor ∉ keys(fields.snow_free)
        @test :ground_evaporation_resistance_factor ∈ keys(fields)
        # the vapor conductances are not stored
        @test :ground_evaporation_conductance ∉ keys(fields)
        @test :ground_evaporation_conductance ∉ keys(fields.snow_free)
        @test :skin_temperature ∈ keys(fields.snow)
        @test :sublimation ∈ keys(fields.snow)
        @test :sublimation_conductance ∉ keys(fields.snow)
        @test fields.snow.sublimation === state.snow.sublimation
        @test !hasproperty(state, :snow_melt_energy_flux)
        @test hasproperty(state.snow, :snow_melt_energy_flux)
        @test !hasproperty(state.snow_free, :snow_melt_energy_flux)
        @test all(iszero, interior(state.snow.snow_melt_energy_flux))
        for tile in (state.snow, state.snow_free)
            @test hasproperty(tile, :skin_temperature)
            @test hasproperty(tile, :albedo)
            @test hasproperty(tile, :sensible_heat_flux)
            @test !hasproperty(tile, :ground_temperature)
            # namespaced fields are distinct from the root fields
            @test tile.skin_temperature !== state.skin_temperature
        end
        # A tile namespace is itself a state from which the SEB auxiliaries can be retrieved
        tile_aux = Terrarium.auxiliary_fields(state.snow, model.surface_energy_balance)
        @test tile_aux.albedo === state.snow.albedo
        # Tile fields shadow the root fields of the same name and share the root inputs
        @test nameof(SnowCovered()) == :snow
        @test nameof(SnowFree()) == :snow_free
        tile_out = Terrarium.auxiliary_fields(state, SnowCovered(), model.surface_energy_balance)
        @test tile_out.skin_temperature === state.snow.skin_temperature
        @test tile_out.sensible_heat_flux === state.snow.sensible_heat_flux
        fields = get_fields(state, SnowCovered(), model.surface_energy_balance, model.atmosphere)
        @test fields.albedo === state.snow.albedo
        @test fields.skin_temperature === state.snow.skin_temperature
        @test fields.ground_temperature === state.ground_temperature
        @test fields.air_temperature === state.air_temperature
        # Time stepping is unaffected by the tile namespaces
        timestep!(integrator, 600.0)
        @test all(isfinite, interior(state.skin_temperature))
    end

    @testset "without snow" begin
        model = LandModel(grid; soil, snow = nothing, vegetation = nothing)
        vars = Terrarium.variables(model)
        @test !any(var -> isa(var, Namespace) && varname(var) ∈ (:snow, :snow_free), vars)
        @test :snow_melt_energy_flux ∉ map(varname, vars)
    end

    @testset "prescribed SEB with snow" begin
        model = LandModel(grid; soil, snow = SingleLayerSnow(NF), vegetation = nothing, surface_energy_balance = PrescribedSurfaceEnergyBalance(NF))
        # The prescribed SEB is not tiled, but the evapotranspiration is still split into the snow-free tile,
        # so the tile namespaces hold only the evapotranspiration variables and the snow tile sublimation
        evtr = Terrarium.get_evapotranspiration(model.surface_hydrology)
        evtr_names = map(varname, Terrarium.variables(SnowFree(), evtr))
        tile_namespaces = filter(var -> isa(var, Namespace) && varname(var) ∈ (:snow, :snow_free), Terrarium.variables(model))
        @test map(varname, tile_namespaces) == (:snow_free, :snow)
        @test map(varname, Terrarium.variables(tile_namespaces[1])) == evtr_names
        @test map(varname, Terrarium.variables(tile_namespaces[2])) == (:sublimation,)
        # The snow-free tile evaporates at the prescribed grid-cell skin temperature per unit snow-free area, and
        # the root ground evaporation is its grid-cell mean
        integrator = initialize(model; initializers)
        state = integrator.state
        set!(state.skin_temperature, 2.0)
        set!(state.specific_humidity, 0.002)
        Terrarium.closure!(state, model)
        compute_auxiliary!(state, model)
        compute_boundary_conditions!(state, model)
        f = state.snow_cover_fraction[1, 1, end]
        @test 0 < f < 1
        E_sf = state.snow_free.evaporation_ground[1, 1, end]
        @test E_sf > 0
        @test state.evaporation_ground[1, 1, end] ≈ (1 - f) * E_sf
        # the ground evaporation resistance factor stays at the root
        @test !hasproperty(state.snow_free, :ground_evaporation_resistance_factor)
        @test state.ground_evaporation_resistance_factor[1, 1, end] > 0
    end
end

@testset "Surface tiles: snow-free and snow-covered kernel functions" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 20))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    snow = SingleLayerSnow(NF)
    vegetation = PrescribedVegetation(NF)
    model = LandModel(grid; soil, snow, vegetation)
    initializers = (
        temperature = (x, z) -> 1.0 - 0.02 * z,
        saturation_water_ice = (x, z) -> 0.6,
        snow_water_equivalent = 0.01,
        snow_temperature = -3.0,
    )
    integrator = initialize(model; initializers)
    state = integrator.state
    set!(state.leaf_area_index, 2.0)
    set!(state.surface_shortwave_down, 300.0)
    set!(state.surface_longwave_down, 280.0)
    set!(state.air_temperature, 2.0)
    timestep!(integrator, 600.0)
    # solve the SEB for the current state so that the stored fluxes and skin temperature are consistent
    compute_auxiliary!(state, model)
    compute_boundary_conditions!(state, model)

    seb = model.surface_energy_balance
    skinT = seb.skin_temperature
    tur = seb.turbulent_fluxes
    hydrology = model.surface_hydrology
    atmos = model.atmosphere
    constants = model.constants
    f = state.snow_cover_fraction[1, 1, 1]
    # partial snow cover, so that both tiles contribute to the blends
    @test 0 < f < 1

    # Tile fields: the tile namespace merged with the shared root fields
    fields_sf = get_fields(state, SnowFree(), seb, atmos, hydrology, snow)
    fields_sn = get_fields(state, SnowCovered(), seb, atmos, hydrology, snow)

    @testset "skin temperature inverses" begin
        # demands of the two tiles, each from its own stored fluxes
        G₀_sf = state.snow_free.surface_net_radiation[1, 1] + state.snow_free.sensible_heat_flux[1, 1] + state.snow_free.latent_heat_flux[1, 1]
        G₀_sn = state.snow.surface_net_radiation[1, 1] + state.snow.sensible_heat_flux[1, 1] + state.snow.latent_heat_flux[1, 1]
        Tg, κg, Δzg = Terrarium.thermal_interface(1, 1, grid, state, SnowFree(), skinT)
        Tsnow, κsnow, dsnow = Terrarium.thermal_interface(1, 1, grid, state, SnowCovered(), skinT, constants, snow)
        @test Tsnow ≈ state.snow_temperature[1, 1, 1]
        Ts_sf = Terrarium.compute_skin_temperature(1, 1, grid, fields_sf, SnowFree(), skinT, seb, constants, snow)
        Ts_sn = Terrarium.compute_skin_temperature(1, 1, grid, fields_sn, SnowCovered(), skinT, seb, constants, snow)
        # the snow-free tile ignores the snow component and coincides with the grid cell without snow
        @test Terrarium.compute_skin_temperature(1, 1, grid, fields_sf, SnowFree(), skinT, seb, constants, nothing) == Ts_sf
        @test Terrarium.compute_skin_temperature(1, 1, grid, fields_sf, skinT, seb, constants, nothing) == Ts_sf
        # snow-free tile: invert the ground conduction
        @test Ts_sf ≈ Tg - G₀_sf * Δzg / (2κg)
        # snow tile: invert the snow conduction alone, independently of the snow cover fraction
        @test Ts_sn ≈ Tsnow - G₀_sn * dsnow / (2κsnow)
        @test 2κsnow * (Tsnow - Ts_sn) / dsnow ≈ G₀_sn
        # the solved snow-free skin temperature is the root of its own relation
        @test state.snow_free.skin_temperature[1, 1] ≈ Ts_sf atol = 1.0e-6
        # the snow tile skin temperature never exceeds the melting point
        @test state.snow.skin_temperature[1, 1] <= 0
    end

    @testset "latent heat fluxes" begin
        ρₐ = Terrarium.air_density(1, 1, grid, state, atmos, constants)
        L_lv = constants.thermodynamics.latent_heat_vaporization
        L_sg = constants.thermodynamics.latent_heat_sublimation
        ρ_w = constants.material.density_water
        evtr = Terrarium.get_evapotranspiration(hydrology)
        interception = Terrarium.get_canopy_interception(hydrology)
        Q_h = Terrarium.compute_surface_humidity_flux(1, 1, grid, fields_sf, evtr, interception, constants, atmos)
        LE_sf = Terrarium.compute_latent_heat_flux(1, 1, grid, fields_sf, SnowFree(), tur, skinT, constants, atmos, hydrology, snow)
        LE_sn = Terrarium.compute_latent_heat_flux(1, 1, grid, fields_sn, SnowCovered(), tur, skinT, constants, atmos, hydrology, snow)
        # snow-free tile: evapotranspiration latent flux at its own skin temperature, unweighted
        @test LE_sf ≈ L_lv * ρₐ * Q_h
        @test state.snow_free.latent_heat_flux[1, 1] ≈ LE_sf
        # snow tile: sublimation latent flux at its own skin temperature, unweighted
        E_subl = Terrarium.compute_sublimation_flux(1, 1, grid, fields_sn, constants, atmos)
        @test state.snow.sublimation[1, 1] ≈ E_subl
        @test LE_sn ≈ ρ_w * L_sg * E_subl
        @test state.snow.latent_heat_flux[1, 1] ≈ LE_sn
        # the grid-cell latent heat flux is the area-weighted mean of the tiles
        @test Terrarium.compute_latent_heat_flux(1, 1, grid, fields_sf, tur, skinT, constants, atmos, hydrology, nothing) == LE_sf
        @test state.latent_heat_flux[1, 1] ≈ (1 - f) * LE_sf + f * LE_sn
        # the grid-cell sublimation is the snow tile's, weighted by the snow-covered fraction
        @test state.sublimation[1, 1, end] ≈ f * E_subl
        # without surface hydrology, the snow-free latent flux is the saturated bare-ground flux
        Tₛ = state.skin_temperature[1, 1]
        rₐ = Terrarium.aerodynamic_resistance(1, 1, grid, state, constants, atmos)
        Δq = Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmos, constants, Tₛ)
        @test Terrarium.compute_latent_heat_flux(1, 1, grid, state, tur, skinT, constants, atmos) ≈ L_lv * ρₐ * Δq / rₐ
    end

    @testset "albedo and emissivity" begin
        albedo = seb.albedo
        α_sn, ϵ_sn = Terrarium.compute_albedo(1, 1, grid, state, SnowCovered(), albedo, soil, vegetation, snow)
        α_sf, ϵ_sf = Terrarium.compute_albedo(1, 1, grid, state, SnowFree(), albedo, soil, vegetation, snow)
        f_veg = Terrarium.vegetation_area_fraction(1, 1, grid, state, vegetation)
        @test 0 < f_veg < 1
        α_bg = Terrarium.compute_ground_albedo(1, 1, grid, state, albedo, soil)
        α_veg = Terrarium.compute_albedo(1, 1, grid, state, vegetation)
        ϵ_veg = Terrarium.compute_emissivity(1, 1, grid, state, vegetation)
        # snow tile: snow and vegetation blend, the canopy masking the snow over the vegetated fraction
        @test α_sn ≈ (1 - f_veg) * snow.albedo.snow_albedo + f_veg * α_veg
        @test ϵ_sn ≈ (1 - f_veg) * snow.albedo.snow_emissivity + f_veg * ϵ_veg
        # without vegetation, the snow albedo and emissivity alone
        @test Terrarium.compute_albedo(1, 1, grid, state, SnowCovered(), albedo, soil, nothing, snow) == (snow.albedo.snow_albedo, snow.albedo.snow_emissivity)
        # snow-free tile: ground and vegetation blend
        @test α_sf ≈ (1 - f_veg) * α_bg + f_veg * α_veg
        @test ϵ_sf ≈ (1 - f_veg) * albedo.ground_emissivity + f_veg * ϵ_veg
        # the grid-cell values are the area-weighted blend, and the root fields keep them
        α_cell, ϵ_cell = Terrarium.compute_albedo(1, 1, grid, state, albedo, soil, vegetation, snow)
        @test α_cell ≈ (1 - f) * α_sf + f * α_sn
        @test ϵ_cell ≈ (1 - f) * ϵ_sf + f * ϵ_sn
        @test Terrarium.compute_albedo(1, 1, grid, state, albedo, soil, vegetation, nothing) == (α_sf, ϵ_sf)
        # the tile namespaces hold the tile values
        @test state.snow_free.albedo[1, 1] ≈ α_sf
        @test state.snow_free.emissivity[1, 1] ≈ ϵ_sf
        @test state.snow.albedo[1, 1] == α_sn
        @test state.snow.emissivity[1, 1] == ϵ_sn
        compute_auxiliary!(state, grid, albedo, soil, vegetation, snow)
        @test state.albedo[1, 1] ≈ (1 - f) * α_sf + f * α_sn
        @test state.emissivity[1, 1] ≈ (1 - f) * ϵ_sf + f * ϵ_sn
        @test state.albedo[1, 1] ≈ (1 - f) * (1 - f_veg) * α_bg + (1 - f) * f_veg * α_veg + f * α_sn
    end
end
