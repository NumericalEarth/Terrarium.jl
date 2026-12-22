using Terrarium
using Test

# Single-column land model with optional snow, for the tiled surface energy balance tests
function tile_test_model(NF; snow = SingleLayerSnow(NF), vegetation = nothing)
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 20))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    return LandModel(grid; soil, snow, vegetation)
end

# Initialize the model and set constant atmospheric forcing
function tile_test_state(
        model; snow_water_equivalent = 0.0, snow_temperature = -2.0, ground_temperature = 2.0, saturation = 0.5,
        air_temperature, specific_humidity, windspeed = 3.0, surface_shortwave_down, surface_longwave_down
    )
    initializers = (
        temperature = (x, z) -> ground_temperature,
        saturation_water_ice = (x, z) -> saturation,
    )
    if !isnothing(model.snow)
        initializers = merge(initializers, (; snow_water_equivalent, snow_temperature))
    end
    integrator = initialize(model; initializers)
    state = integrator.state
    set!(state.air_temperature, air_temperature)
    set!(state.specific_humidity, specific_humidity)
    set!(state.windspeed, windspeed)
    set!(state.surface_shortwave_down, surface_shortwave_down)
    set!(state.surface_longwave_down, surface_longwave_down)
    set!(state.rainfall, 0.0)
    if !isnothing(model.snow)
        set!(state.snowfall, 0.0)
    end
    return integrator
end

# Solve the surface energy balance for the current state
function solve_surface!(state, model)
    Terrarium.closure!(state, model)
    compute_auxiliary!(state, model)
    compute_boundary_conditions!(state, model)
    return state
end

value(field) = field[1, 1, end]
tile_demand(tile) = value(tile.surface_net_radiation) + value(tile.sensible_heat_flux) + value(tile.latent_heat_flux)

const warm_forcing = (air_temperature = 15.0, specific_humidity = 0.008, surface_shortwave_down = 250.0, surface_longwave_down = 320.0)
const cold_forcing = (air_temperature = -10.0, specific_humidity = 0.001, surface_shortwave_down = 0.0, surface_longwave_down = 230.0)

# Checks of the aggregation that hold in every configuration with snow
function test_tile_aggregation(state, model)
    f = value(state.snow_cover_fraction)
    sf, sn = state.snow_free, state.snow
    weighted(name) = f * value(getproperty(sn, name)) + (1 - f) * value(getproperty(sf, name))
    # the grid-cell fluxes are the area-weighted means of the tiles
    for name in (:surface_shortwave_up, :surface_longwave_up, :surface_net_radiation, :sensible_heat_flux, :latent_heat_flux)
        @test value(getproperty(state, name)) ≈ weighted(name) rtol = 1.0e-12
    end
    # the grid-cell ground heat flux is the snow-free tile's
    @test value(state.ground_heat_flux) == value(sf.ground_heat_flux)
    # the snow-top flux is the demand of the snow tile, and the melt flux the excess over snow-top conduction
    Q_top = tile_demand(sn)
    G_sn = value(sn.ground_heat_flux)
    @test value(state.snow_surface_heat_flux) ≈ f * Q_top rtol = 1.0e-12
    # energy closure: the tile demands equal the fluxes delivered by the snowpack and the ground
    @test value(state.surface_net_radiation) + value(state.sensible_heat_flux) + value(state.latent_heat_flux) ≈
        value(state.snow_surface_heat_flux) + (1 - f) * value(sf.ground_heat_flux) atol = 1.0e-6
    # the snow-free tile is converged, so its demand equals its conductive flux
    @test tile_demand(sf) ≈ value(sf.ground_heat_flux) atol = 1.0e-6
    # radiative temperature: ϵσT_rad⁴ + (1 − ϵ)L↓ reproduces the grid-cell upwelling longwave radiation
    constants = model.constants
    ϵ = value(state.emissivity)
    T_rad = Terrarium.celsius_to_kelvin(constants.thermodynamics, value(state.skin_temperature))
    σ = constants.universal.stefan_boltzmann_constant
    @test ϵ * σ * T_rad^4 + (1 - ϵ) * value(state.surface_longwave_down) ≈ value(state.surface_longwave_up) rtol = 1.0e-10
    # the snow tile never exceeds the melting point
    @test value(sn.skin_temperature) <= 0
    return (; f, Q_top, G_sn)
end

@testset "Tiled SEB: zero snow cover reproduces the snow-free solve" begin
    NF = Float64
    for forcing in (warm_forcing, cold_forcing)
        model_snow = tile_test_model(NF)
        model_nosnow = tile_test_model(NF; snow = nothing)
        integrator_snow = tile_test_state(model_snow; snow_water_equivalent = 0.0, forcing...)
        integrator_nosnow = tile_test_state(model_nosnow; forcing...)
        state_snow = integrator_snow.state
        state_nosnow = integrator_nosnow.state
        # seed the snow-free tile like the grid cell without snow
        set!(state_snow.snow_free.skin_temperature, state_nosnow.skin_temperature)
        solve_surface!(state_snow, model_snow)
        solve_surface!(state_nosnow, model_nosnow)
        @test value(state_snow.snow_cover_fraction) == 0
        for name in (:surface_shortwave_up, :surface_longwave_up, :surface_net_radiation, :sensible_heat_flux, :latent_heat_flux, :ground_heat_flux)
            @test value(getproperty(state_snow, name)) ≈ value(getproperty(state_nosnow, name)) rtol = 1.0e-12
        end
        @test value(state_snow.snow_free.skin_temperature) == value(state_nosnow.skin_temperature)
        # the radiative temperature reproduces the skin temperature up to round-off
        @test value(state_snow.skin_temperature) ≈ value(state_nosnow.skin_temperature) atol = 1.0e-9
        # the melt flux is per unit snow-covered area, so it need not vanish with the snow cover, but never heats
        @test value(state_snow.snow.snow_melt_energy_flux) <= 0
        @test value(state_snow.snow_surface_heat_flux) == 0
        @test value(state_snow.sublimation) == 0
        test_tile_aggregation(state_snow, model_snow)
    end
end

@testset "Tiled SEB: melting-point limit" begin
    NF = Float64
    model = tile_test_model(NF)

    @testset "warm forcing" begin
        integrator = tile_test_state(model; snow_water_equivalent = 0.3, snow_temperature = -1.0, warm_forcing...)
        state = solve_surface!(integrator.state, model)
        (; f, Q_top, G_sn) = test_tile_aggregation(state, model)
        @test 0 < f < 1
        # the limit is active: the snow surface is at the melting point and the surplus melts snow
        @test value(state.snow.skin_temperature) == 0
        @test value(state.snow.snow_melt_energy_flux) < 0
        @test value(state.snow.snow_melt_energy_flux) ≈ Q_top - G_sn rtol = 1.0e-12
        @test value(state.snow_surface_heat_flux) < f * G_sn
        # the snow-free tile is warmer than the snow tile
        @test value(state.snow_free.skin_temperature) > 0
        # the pack takes up energy and melts over a few steps; the meltwater is first retained in the pack (and
        # deposition from the moist air adds mass), so melt shows in the liquid fraction rather than in the SWE
        U₀ = value(state.snow_energy)
        for _ in 1:8
            timestep!(integrator)
        end
        @test value(state.snow.skin_temperature) == 0
        @test value(state.snow_energy) > U₀
        @test value(state.snow_liquid_fraction) > 0
    end

    @testset "cold forcing" begin
        integrator = tile_test_state(model; snow_water_equivalent = 0.3, snow_temperature = -5.0, ground_temperature = -2.0, cold_forcing...)
        # seed both tiles at exactly 0 °C, where a previously melting snow surface sits: the solves iterate in
        # Kelvin, so the step-bounded Newton iteration can leave that seed
        set!(integrator.state.snow.skin_temperature, 0.0)
        set!(integrator.state.snow_free.skin_temperature, 0.0)
        state = solve_surface!(integrator.state, model)
        (; f, Q_top, G_sn) = test_tile_aggregation(state, model)
        @test 0 < f < 1
        # the limit is inactive: the snow tile is converged, its demand is the snow-top conduction, and nothing melts
        @test value(state.snow.skin_temperature) < 0
        @test Q_top ≈ G_sn atol = 1.0e-6
        @test value(state.snow.snow_melt_energy_flux) == 0
    end
end

@testset "Tiled SEB: patchy snow over dark wet ground" begin
    # Half-covered cell (W = W_ref = 0.01 m gives f = 0.5) over dark, wet, warm ground under strong sunshine and cold,
    # dry air: the snow-free tile settles above 0 °C while the snow tile stays below it and does not melt, which a
    # single shared skin temperature cannot represent.
    NF = Float64
    model = tile_test_model(NF)
    integrator = tile_test_state(
        model;
        snow_water_equivalent = 0.01, snow_temperature = -5.0, ground_temperature = 5.0, saturation = 0.9,
        air_temperature = -5.0, specific_humidity = 0.0005, windspeed = 3.0,
        surface_shortwave_down = 600.0, surface_longwave_down = 200.0,
    )
    state = integrator.state
    # seed the snow-free tile from the ground temperature
    set!(state.snow_free.skin_temperature, state.ground_temperature)
    solve_surface!(state, model)
    (; f) = test_tile_aggregation(state, model)
    @test f ≈ 0.5 atol = 0.01
    @test value(state.snow_free.albedo) < value(state.snow.albedo)
    @test value(state.snow_free.skin_temperature) > 0
    @test value(state.snow.skin_temperature) < 0
    @test value(state.snow.snow_melt_energy_flux) == 0
end

@testset "Tiled SEB: standalone flux launches without snow" begin
    NF = Float64
    # without snow, the standalone launches operate on the grid-cell state as before
    model_nosnow = tile_test_model(NF; snow = nothing)
    state_nosnow = tile_test_state(model_nosnow; warm_forcing...).state
    seb_nosnow = model_nosnow.surface_energy_balance
    grid_nosnow = get_grid(model_nosnow)
    Terrarium.compute_surface_energy_fluxes!(state_nosnow, grid_nosnow, seb_nosnow, model_nosnow.constants, model_nosnow.atmosphere, model_nosnow.surface_hydrology)
    @test isfinite(value(state_nosnow.latent_heat_flux))
end

@testset "Tiled evapotranspiration: root and tile variables" begin
    NF = Float64
    snow = SingleLayerSnow(NF)
    for evtr in (BareGroundEvaporation(NF), PALADYNCanopyEvapotranspiration(NF))
        # the surface hydrology declares the tile namespaces of its evapotranspiration
        hydrology = SurfaceHydrology(NF; evapotranspiration = evtr)
        @test Terrarium.variables(hydrology, nothing) == Terrarium.variables(hydrology)
        vars = Terrarium.variables(hydrology, snow)
        namespaces = filter(var -> isa(var, Terrarium.Namespace), vars)
        @test map(Terrarium.varname, namespaces) == (:snow_free, :snow)
        # the root keeps all variables of the scheme, including the grid-cell flux means
        root_names = map(Terrarium.varname, filter(var -> !isa(var, Terrarium.Namespace), vars))
        @test root_names == map(Terrarium.varname, Terrarium.variables(hydrology))
        @test all(name -> name ∈ root_names, map(Terrarium.varname, Terrarium.variables(evtr)))
        @test :evaporation_ground ∈ root_names
        # no inputs in the namespaces; the snow-free tile replicates the fluxes, the snow tile holds the sublimation
        for ns in namespaces
            @test !any(var -> isa(var, Terrarium.InputVariable), Terrarium.variables(ns))
        end
        @test map(Terrarium.varname, Terrarium.variables(namespaces[1])) == map(Terrarium.varname, Terrarium.variables(SnowFree(), evtr))
        @test map(Terrarium.varname, Terrarium.variables(namespaces[2])) == (:sublimation,)
    end
end

@testset "Tiled evapotranspiration: water closure" begin
    NF = Float64
    for vegetation in (nothing, PrescribedVegetation(NF))
        model = tile_test_model(NF; vegetation)
        integrator = tile_test_state(
            model; snow_water_equivalent = 0.01, snow_temperature = -2.0, ground_temperature = 5.0, saturation = 0.8,
            air_temperature = 8.0, specific_humidity = 0.003, surface_shortwave_down = 400.0, surface_longwave_down = 300.0,
        )
        state = integrator.state
        isnothing(vegetation) || set!(state.leaf_area_index, 2.0)
        solve_surface!(state, model)
        f = value(state.snow_cover_fraction)
        @test 0 < f < 1
        sf, sn = state.snow_free, state.snow
        evtr = Terrarium.get_evapotranspiration(model.surface_hydrology)
        flux_names = isnothing(vegetation) ? (:evaporation_ground,) : (:evaporation_ground, :transpiration, :evaporation_canopy)
        # the root fluxes are the snow-free tile fluxes weighted by the snow-free fraction
        for name in flux_names
            @test value(getproperty(state, name)) ≈ (1 - f) * value(getproperty(sf, name)) rtol = 1.0e-12
        end
        # the root sublimation is the snow tile's per-area sublimation weighted by the snow-covered fraction
        @test value(state.sublimation) ≈ f * value(sn.sublimation) rtol = 1.0e-12
        # the latent heat flux is the latent heat of the evaporated and sublimated water
        constants = model.constants
        ρ_w = constants.material.density_water
        L_lv = constants.thermodynamics.latent_heat_vaporization
        L_sg = constants.thermodynamics.latent_heat_sublimation
        E_sf = Terrarium.total_evapotranspiration_flux(1, 1, get_grid(model), sf, evtr)
        @test value(state.latent_heat_flux) ≈ ρ_w * ((1 - f) * L_lv * E_sf + f * L_sg * value(sn.sublimation)) rtol = 1.0e-10
        # the evaporation diagnostic reads the root means
        E_diag = Terrarium.diagnose_evaporation_flux(state, model)
        @test E_diag[1, 1, 1] ≈ (1 - f) * E_sf rtol = 1.0e-12
    end
end

@testset "Tiled SEB: initialization and persistence of the tile skin temperatures" begin
    NF = Float64
    model = tile_test_model(NF)
    integrator = tile_test_state(model; snow_water_equivalent = 0.3, snow_temperature = -4.0, ground_temperature = 2.0, warm_forcing...)
    state = integrator.state
    grid = get_grid(model)
    seb = model.surface_energy_balance
    # the snow-free tile and the grid cell are seeded from the ground temperature, the snow-covered tile from the
    # snow temperature limited to the melting point
    Terrarium.initialize!(state, grid, seb, model.snow)
    T_ground = value(state.ground_temperature)
    @test value(state.skin_temperature) == T_ground
    @test value(state.snow_free.skin_temperature) == T_ground
    @test value(state.snow.skin_temperature) == value(state.snow_temperature)
    @test value(state.snow.skin_temperature) < 0
    set!(state.snow_temperature, 0.5)
    Terrarium.initialize!(state, grid, seb, model.snow)
    @test value(state.snow.skin_temperature) == 0
    set!(state.snow_temperature, -4.0)
    # the solved tile skin temperatures persist as the initial guesses of the next solve: re-solving the same
    # state starts at the roots and leaves them unchanged
    solve_surface!(state, model)
    Ts_snow_free = value(state.snow_free.skin_temperature)
    Ts_snow = value(state.snow.skin_temperature)
    @test Ts_snow_free != T_ground
    solve_surface!(state, model)
    @test value(state.snow_free.skin_temperature) ≈ Ts_snow_free atol = 1.0e-8
    @test value(state.snow.skin_temperature) ≈ Ts_snow atol = 1.0e-8
end

@testset "Tiled SEB: per-tile diagnostics" begin
    NF = Float64
    model = tile_test_model(NF)
    grid = get_grid(model)
    constants = model.constants
    skinT = model.surface_energy_balance.skin_temperature
    evtr = Terrarium.get_evapotranspiration(model.surface_hydrology)
    for (forcing, limited) in ((warm_forcing, true), (cold_forcing, false))
        integrator = tile_test_state(model; snow_water_equivalent = 0.05, snow_temperature = -2.0, ground_temperature = 2.0, forcing...)
        state = solve_surface!(integrator.state, model)
        f = value(state.snow_cover_fraction)
        @test 0 < f < 1
        # skin temperature residuals: the snow-free tile is converged, and there is no grid-cell residual with snow
        r_snow_free = Terrarium.diagnose_skin_temperature_residual(state, model, SnowFree())[1, 1, 1]
        @test r_snow_free ≈ 0 atol = 1.0e-6
        @test_throws MethodError Terrarium.diagnose_skin_temperature_residual(state, model)
        # the snow-covered tile is converged while the limit is inactive; while it is active, the residual is the
        # surface-melt surplus Q_melt carried across the snow conduction, Q_melt·d_snow/(2κ_snow) ≤ 0
        r_snow = Terrarium.diagnose_skin_temperature_residual(state, model, SnowCovered())[1, 1, 1]
        _, κ_snow, d_snow = Terrarium.thermal_interface(1, 1, grid, state, SnowCovered(), skinT, constants, model.snow)
        Q_melt = value(state.snow.snow_melt_energy_flux)
        if limited
            @test Q_melt < 0
            @test r_snow ≈ Q_melt * d_snow / (2κ_snow) rtol = 1.0e-8
        else
            @test Q_melt == 0
            @test r_snow ≈ 0 atol = 1.0e-6
        end
        # evaporation per unit tile area: the snow-free evapotranspiration and the snow-covered sublimation, whose
        # area-weighted values are the grid-cell means
        E_snow_free = Terrarium.diagnose_evaporation_flux(state, model, SnowFree())[1, 1, 1]
        E_snow = Terrarium.diagnose_evaporation_flux(state, model, SnowCovered())[1, 1, 1]
        @test E_snow_free ≈ Terrarium.total_evapotranspiration_flux(1, 1, grid, state.snow_free, evtr) rtol = 1.0e-12
        @test E_snow == value(state.snow.sublimation)
        @test Terrarium.diagnose_evaporation_flux(state, model)[1, 1, 1] ≈ (1 - f) * E_snow_free rtol = 1.0e-12
        @test value(state.sublimation) ≈ f * E_snow rtol = 1.0e-12
    end
end
