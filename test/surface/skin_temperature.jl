using Terrarium
using Thermodynamics
using Oceananigans
using Test

"""
    set_skin_temperature_inputs!(state, grid, model; kwargs...)

Set the inputs of the skin temperature solve in `state` from the keyword arguments (see
`test_skin_temperature_solve!`) and update the state, which solves for the skin temperature.
"""
function set_skin_temperature_inputs!(
        state,
        grid::Terrarium.AbstractGrid{NF},
        model::Terrarium.AbstractModel{NF};
        surface_shortwave_down,
        surface_longwave_down,
        air_pressure,
        air_temperature,
        relative_humidity,
        ground_temperature,
        windspeed,
        snow_water_equivalent = zero(NF),
        soil_moisture = one(NF),
        leaf_area_index = zero(NF),
        skin_temperature_seed = ground_temperature,
    ) where {NF}
    set!(state.surface_shortwave_down, NF(surface_shortwave_down))
    set!(state.surface_longwave_down, NF(surface_longwave_down))
    set!(state.air_pressure, NF(air_pressure))
    set!(state.air_temperature, NF(air_temperature))
    thermodynamics_constants = model.constants.thermodynamics
    air_density = Thermodynamics.air_density(thermodynamics_constants, air_temperature + NF(273.15), air_pressure)
    specific_humidity_saturation = Terrarium.saturation_specific_humidity_vapor(thermodynamics_constants, air_temperature, air_density)
    set!(state.specific_humidity, NF(relative_humidity * specific_humidity_saturation))
    set!(state.windspeed, NF(windspeed))
    # Seed the implicit solve with a physical initial guess (by default the ground temperature),
    # mirroring the SEB initializer used in the coupled model. With snow, seed the snow-free tile
    # likewise and the snow tile at or below the melting point.
    set!(state.skin_temperature, skin_temperature_seed)
    if has_surface_tiles(state)
        set!(state.snow_free.skin_temperature, skin_temperature_seed)
        set!(state.snow.skin_temperature, min(skin_temperature_seed, zero(NF)))
    end
    set!(state.ground_temperature, NF(ground_temperature))
    # Conditional settings
    if hasproperty(state, :temperature)
        set!(state.temperature, NF(ground_temperature)) # set full temperature profile to ground_temperature
    end
    if hasproperty(state, :saturation_water_ice)
        set!(state.saturation_water_ice, NF(soil_moisture)) # same for soil moisture
    end
    if hasproperty(state, :snow_water_equivalent)
        set!(state.snow_water_equivalent, NF(snow_water_equivalent))
    end
    if hasproperty(state, :leaf_area_index)
        set!(state.leaf_area_index, NF(leaf_area_index))
    end

    # Update model state
    Terrarium.update_state!(state, model, InputSources(eltype(grid)))
    return state
end

"""
    skin_temperature_converged(state, grid, model; tolerance, Ts_min, Ts_max)

Whether the solved skin temperature in `state` passes the convergence checks of `test_skin_temperature_solve!`
without recording any tests: finite and within `(Ts_min, Ts_max)`, the snow-free tile (or grid cell) converged, and,
with snow, the snow tile at or below the melting point and converged unless limited to it.
"""
function skin_temperature_converged(
        state,
        grid::Terrarium.AbstractGrid{NF},
        model::Terrarium.AbstractModel{NF};
        tolerance = NF(1.0e-5),
        Ts_min = NF(-100),
        Ts_max = NF(100)
    ) where {NF}
    seb = model.surface_energy_balance
    skinT = seb.skin_temperature
    constants = model.constants
    snow = hasproperty(model, :snow) ? model.snow : nothing
    Ts = state.skin_temperature[1, 1]
    ok = isfinite(Ts) && Ts_min < Ts < Ts_max
    tiled = has_surface_tiles(state)
    fields = tiled ? get_fields(state, SnowFree(), seb, model.atmosphere, snow) : state
    Ts_sf = fields.skin_temperature[1, 1]
    Ts_sf_implicit = Terrarium.compute_skin_temperature(1, 1, grid, fields, SnowFree(), skinT, seb, constants, snow)
    ok &= abs(Ts_sf - Ts_sf_implicit) < tolerance
    if tiled
        fields_sn = get_fields(state, SnowCovered(), seb, model.atmosphere, snow)
        Ts_sn = fields_sn.skin_temperature[1, 1]
        Ts_sn_implicit = Terrarium.compute_skin_temperature(1, 1, grid, fields_sn, SnowCovered(), skinT, seb, constants, snow)
        ok &= Ts_sn <= 0 && (Ts_sn == 0 || abs(Ts_sn - Ts_sn_implicit) < tolerance)
    end
    return ok
end

"""
    test_skin_temperature_solve!(state, grid, seb, model; kwargs...)

Iteratively solve for the implicit skin temperature until convergence by alternating between
computing surface energy fluxes and updating the skin temperature. All input values are set
inside this function from keyword arguments.

## Returns
Named tuple with fields: `skin_temperature`, `residual`, `net_radiation`, `latent_heat_flux`,
`sensible_heat_flux`, `ground_heat_flux`.
"""
has_surface_tiles(state) = :snow_free ∈ Terrarium.namespace_names(state)

function test_skin_temperature_solve!(
        state,
        grid::Terrarium.AbstractGrid{NF},
        model::Terrarium.AbstractModel{NF};
        surface_shortwave_down,
        surface_longwave_down,
        air_pressure,
        air_temperature,
        relative_humidity,
        ground_temperature,
        windspeed,
        snow_water_equivalent = zero(NF),
        soil_moisture = one(NF),
        leaf_area_index = zero(NF),
        skin_temperature_seed = ground_temperature,
        tolerance = NF(1.0e-5),
        Ts_min = NF(-100),
        Ts_max = NF(100)
    ) where {NF}
    set_skin_temperature_inputs!(
        state, grid, model;
        surface_shortwave_down, surface_longwave_down, air_pressure, air_temperature, relative_humidity,
        ground_temperature, windspeed, snow_water_equivalent, soil_moisture, leaf_area_index, skin_temperature_seed,
    )

    # Check that the skin temperature is finite and within plausible range
    @test all(isfinite.(state.skin_temperature)) && all(state.skin_temperature .> -100) && all(state.skin_temperature .< 100)

    # Check convergence in temperature space, mirroring what `compute_skin_temperature_residual!`
    # computes: the atmosphere-side demand (R_net + H + LE) inverted through the conduction relation
    # should reproduce the current skin temperature. Also check that the *stored* `ground_heat_flux` is the
    # explicit conductive flux at that Ts (see the `ImplicitSkinTemperature`-specific
    # `compute_ground_heat_flux` in ground_heat_flux.jl). With snow, this holds for the snow-free tile
    # (ground conduction) and, unless it is limited to the melting point, the snow tile (snow conduction),
    # each with its own fields; the grid-cell ground heat flux is the snow-free tile's.
    seb = model.surface_energy_balance
    skinT = seb.skin_temperature
    constants = model.constants
    snow = hasproperty(model, :snow) ? model.snow : nothing
    tiled = has_surface_tiles(state)
    # fields of the snow-free tile (or of the grid cell without snow)
    fields = tiled ? get_fields(state, SnowFree(), seb, model.atmosphere, snow) : state
    Tg, κg, Δzg = Terrarium.thermal_interface(1, 1, grid, fields, SnowFree(), skinT)
    Ts_sf = fields.skin_temperature[1, 1]
    G = fields.ground_heat_flux[1, 1]
    G_gradient = 2 * κg * (Tg - Ts_sf) / Δzg
    Ts_implicit = Terrarium.compute_skin_temperature(1, 1, grid, fields, SnowFree(), skinT, seb, constants, snow)
    Ts_residual = Ts_sf - Ts_implicit
    G_residual = G - G_gradient
    Ts = state.skin_temperature[1, 1]
    R_net = state.surface_net_radiation[1, 1]
    H_s = state.sensible_heat_flux[1, 1]
    H_l = state.latent_heat_flux[1, 1]
    if tiled
        # the grid-cell ground heat flux is the snow-free tile's
        @test state.ground_heat_flux[1, 1] == G
        # snow tile: at or below the melting point, converged unless limited, and melting only when limited
        fields_sn = get_fields(state, SnowCovered(), seb, model.atmosphere, snow)
        Ts_sn = fields_sn.skin_temperature[1, 1]
        Tsnow, κsnow, dsnow = Terrarium.thermal_interface(1, 1, grid, fields_sn, SnowCovered(), skinT, constants, snow)
        @test Ts_sn <= 0
        @test fields_sn.ground_heat_flux[1, 1] ≈ 2 * κsnow * (Tsnow - Ts_sn) / dsnow
        Ts_sn_implicit = Terrarium.compute_skin_temperature(1, 1, grid, fields_sn, SnowCovered(), skinT, seb, constants, snow)
        if Ts_sn < 0
            @test abs(Ts_sn - Ts_sn_implicit) < tolerance
            @test state.snow.snow_melt_energy_flux[1, 1] == 0
        else
            @test state.snow.snow_melt_energy_flux[1, 1] <= 0
        end
    end

    results = (
        skin_temperature = Ts,
        residual = Ts_residual,
        surface_net_radiation = R_net,
        latent_heat_flux = H_l,
        sensible_heat_flux = H_s,
        ground_heat_flux = G,
        ground_heat_flux_residual = G_residual,
    )

    G_check = abs(G_residual) < tolerance
    resid_check = abs(Ts_residual) < tolerance
    Ts_check = Ts_min < results.skin_temperature < Ts_max

    if !G_check || !resid_check
        inputs = (; surface_shortwave_down, surface_longwave_down, air_temperature, ground_temperature, air_pressure, relative_humidity, windspeed)
        @warn "SEB solve failed to converge for inputs $inputs; output: $results"
    end

    @test G_check && resid_check && Ts_check

    return results
end

@testset "Prescribed skin temperature" begin
    grid = ColumnGrid(CPU(), Float64, ExponentialSpacing(N = 10))
    skin_temperature = PrescribedSkinTemperature(eltype(grid))
    seb = SurfaceEnergyBalance(Float64; skin_temperature)
    model = SurfaceEnergyModel(grid, surface_energy_balance = seb)
    state = StateVariables(model)
    @test hasproperty(state.inputs, :skin_temperature)
    set!(state.skin_temperature, 1.0)
    compute_auxiliary!(state, grid, skin_temperature)
    @test all(state.skin_temperature .≈ 1.0)
end

@testset "Prescribed skin temperature, full SEB" begin
    # Configuration used when the surface turbulent fluxes are computed by an external
    # coupler (e.g. NumericalEarth's Monin-Obukhov scheme) and prescribed to Terrarium:
    # the skin temperature and sensible/latent fluxes are inputs, radiation is diagnosed
    # locally, and the ground heat flux closes as the residual G = R_net + H_s + H_l.
    grid = ColumnGrid(CPU(), Float64, ExponentialSpacing(Δz_max = 1.0, N = 20))
    NF = eltype(grid)
    seb = SurfaceEnergyBalance(
        NF;
        skin_temperature = PrescribedSkinTemperature(NF),
        turbulent_fluxes = PrescribedTurbulentFluxes(NF),
        radiative_fluxes = DiagnosedRadiativeFluxes(NF),
        albedo = DiagnosticAlbedo(NF)
    )
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    land = LandModel(grid; soil, surface_energy_balance = seb, vegetation = nothing)
    integrator = initialize(
        land;
        initializers = (
            temperature = (x, z) -> 5.0 - 0.02 * z,
            saturation_water_ice = (x, z) -> 0.5,
        )
    )
    state = integrator.state

    # Prescribe the skin temperature and the turbulent heat fluxes.
    set!(state.skin_temperature, 10.0)
    set!(state.sensible_heat_flux, 20.0)
    set!(state.latent_heat_flux, 30.0)
    Terrarium.closure!(state, land)
    compute_auxiliary!(state, land)
    compute_boundary_conditions!(state, land)

    R_net = Array(interior(state.surface_net_radiation))
    G = Array(interior(state.ground_heat_flux))
    # Radiation is diagnosed from the prescribed skin temperature (so it is nonzero) and
    # the ground heat flux is the residual of the prescribed components.
    @test all(abs.(R_net) .> 0)
    @test all(isapprox.(G, R_net .+ 20 .+ 30; rtol = 1.0e-6))

    # The soil integrates against the prescribed-flux boundary condition.
    timestep!(integrator, 60.0)
    @test all(isfinite.(interior(state.internal_energy)))
    @test all(isfinite.(interior(state.ground_heat_flux)))
end

@testset "Implicit skin temperature: Smoke tests" begin
    grid = ColumnGrid(CPU(), Float64, ExponentialSpacing(N = 10))
    solver = Terrarium.default_skin_temperature_solver(eltype(grid))
    skin_temperature = ImplicitSkinTemperature(eltype(grid); κₛ = 0.5, solver)
    aerodynamics = Terrarium.ConstantAerodynamics(Cₕ = 2.0e-3)
    atmosphere = Terrarium.PrescribedAtmosphere(Float64; aerodynamics = aerodynamics)
    seb = SurfaceEnergyBalance(Float64; skin_temperature)
    model = SurfaceEnergyModel(grid, surface_energy_balance = seb, atmosphere = atmosphere)

    @testset "Sunny and dry" begin
        # Sunny and dry in Bergen Norway (Figure 5.11, Shuttleworth 2012)
        state = StateVariables(model)
        results = test_skin_temperature_solve!(
            state, grid, model;
            surface_shortwave_down = 600.0,
            surface_longwave_down = 300.0,
            air_pressure = 101_325,
            air_temperature = 10.0,
            relative_humidity = 0.75,
            ground_temperature = 13.0,
            windspeed = 5.0,
        )
        @test all(results.sensible_heat_flux .> 0)
        @test all(results.latent_heat_flux .> 0)
        @test all(results.ground_heat_flux .< 0)
        @test all(results.surface_net_radiation .< 0)
    end

    @testset "Sunny and humid" begin
        state = StateVariables(model)
        results = test_skin_temperature_solve!(
            state, grid, model;
            surface_shortwave_down = 600.0,
            surface_longwave_down = 300.0,
            air_pressure = 101_325,
            air_temperature = 10.0,
            relative_humidity = 0.97,
            ground_temperature = 13.0,
            windspeed = 5.0,
        )
        @test all(results.sensible_heat_flux .> 0)
        @test all(results.latent_heat_flux .> 0)
        @test all(results.ground_heat_flux .< 0)
        @test all(results.surface_net_radiation .< 0)
    end

    @testset "Cloudy and dry" begin
        state = StateVariables(model)
        results = test_skin_temperature_solve!(
            state, grid, model;
            surface_shortwave_down = 150.0,
            surface_longwave_down = 200.0,
            air_pressure = 101_325,
            air_temperature = 5.0,
            relative_humidity = 0.6,
            ground_temperature = 10.0,
            windspeed = 10.0
        )
        @test all(results.sensible_heat_flux .< 0)
        @test all(results.latent_heat_flux .> 0)
        @test all(results.ground_heat_flux .> 0)
        @test all(results.surface_net_radiation .> 0)
    end

    @testset "Cloudy and humid" begin
        state = StateVariables(model)
        results = test_skin_temperature_solve!(
            state, grid, model;
            surface_shortwave_down = 150.0,
            surface_longwave_down = 200.0,
            air_pressure = 101_325,
            air_temperature = 5.0,
            relative_humidity = 0.9,
            ground_temperature = 10.0,
            windspeed = 10.0
        )
        @test all(results.sensible_heat_flux .> 0)
        @test all(results.latent_heat_flux .> 0)
        @test all(results.ground_heat_flux .> 0)
        @test all(results.surface_net_radiation .> 0)
    end
end

@testset "Implicit skin temperature: BulkRichardsonAerodynamics" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(N = 10))
    solver = Terrarium.default_skin_temperature_solver(NF)
    skin_temperature = ImplicitSkinTemperature(NF; κₛ = 0.5, solver)
    seb = SurfaceEnergyBalance(NF; skin_temperature)
    stable_functions = (
        "no stable correction" => Terrarium.NoStableCorrection(NF),
        "inverse linear" => Terrarium.InverseLinearStableFunction(NF; stable_factor = 5.0),
        "quadratic cutoff" => Terrarium.QuadraticCutoffStableFunction(NF),
    )
    # (shortwave down, longwave down, air temperature, ground temperature, wind speed): daytime heating,
    # a nighttime inversion at moderate wind, and a nighttime inversion at low wind
    conditions = (
        "daytime heating" => (800.0, 300.0, 15.0, 13.0, 3.0),
        "nighttime inversion" => (0.0, 250.0, 5.0, 1.0, 2.0),
        "low wind inversion" => (0.0, 230.0, 5.0, 1.0, 0.1),
    )
    for (stable_name, stable) in stable_functions, (condition_name, condition) in conditions
        @testset "$stable_name, $condition_name" begin
            aerodynamics = Terrarium.BulkRichardsonAerodynamics(NF; stability_function = Terrarium.PiecewiseStabilityFunction(NF; stable))
            atmosphere = Terrarium.PrescribedAtmosphere(NF; aerodynamics)
            model = SurfaceEnergyModel(grid, surface_energy_balance = seb, atmosphere = atmosphere)
            state = StateVariables(model)
            SW, LW, T_air, T_ground, wind = condition
            results = test_skin_temperature_solve!(
                state, grid, model;
                surface_shortwave_down = SW,
                surface_longwave_down = LW,
                air_pressure = 101_325,
                air_temperature = T_air,
                relative_humidity = 0.7,
                ground_temperature = T_ground,
                windspeed = wind,
            )
            @test isfinite(results.sensible_heat_flux)
            # repeated solves under fixed forcing do not oscillate between steps
            Ts = [state.skin_temperature[1, 1]]
            LEs = [state.latent_heat_flux[1, 1]]
            for _ in 1:6
                Terrarium.update_state!(state, model, InputSources(NF))
                push!(Ts, state.skin_temperature[1, 1])
                push!(LEs, state.latent_heat_flux[1, 1])
            end
            @test all(isfinite, Ts)
            @test all(isfinite, LEs)
            ΔTs = diff(Ts)
            @test abs(ΔTs[end]) < 1.0e-3
            @test !any(i -> ΔTs[i] * ΔTs[i + 1] < 0 && abs(ΔTs[i]) > 1.0e-3, 1:(length(ΔTs) - 1))
            # ... and neither does the latent heat flux
            ΔLEs = diff(LEs)
            @test abs(ΔLEs[end]) < 1.0e-2
            @test !any(i -> ΔLEs[i] * ΔLEs[i + 1] < 0 && abs(ΔLEs[i]) > 1.0e-2, 1:(length(ΔLEs) - 1))
        end
    end
end

@testset "Implicit skin temperature: vapor conductances at the solved skin temperature" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(N = 10))
    atmosphere = Terrarium.PrescribedAtmosphere(NF; aerodynamics = Terrarium.BulkRichardsonAerodynamics(NF))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    # (shortwave down, longwave down, air temperature, ground temperature, wind speed): daytime heating and a nighttime inversion
    conditions = (
        "daytime heating" => (800.0, 300.0, 15.0, 13.0, 3.0),
        "nighttime inversion" => (0.0, 250.0, 5.0, 1.0, 2.0),
    )
    solve(state, grid, model, condition; kwargs...) = test_skin_temperature_solve!(
        state, grid, model;
        surface_shortwave_down = condition[1],
        surface_longwave_down = condition[2],
        air_pressure = 101_325,
        air_temperature = condition[3],
        relative_humidity = 0.7,
        ground_temperature = condition[4],
        windspeed = condition[5],
        kwargs...
    )

    @testset "Bare ground, $condition_name" for (condition_name, condition) in conditions
        model = LandModel(grid; soil, atmosphere, vegetation = nothing)
        state = StateVariables(model)
        solve(state, grid, model, condition)
        constants = model.constants
        ρ_air = Terrarium.air_density(1, 1, grid, state, atmosphere, constants)
        L_lv = constants.thermodynamics.latent_heat_vaporization
        Tₛ = state.skin_temperature[1, 1]
        β = state.ground_evaporation_resistance_factor[1, 1]
        rₐ = Terrarium.aerodynamic_resistance(1, 1, grid, state, constants, atmosphere)
        Δq = Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmosphere, constants, Tₛ)
        # the latent heat flux uses the conductance β/rₐ at the solved skin temperature
        @test state.latent_heat_flux[1, 1] ≈ L_lv * ρ_air * β * Δq / rₐ rtol = 1.0e-8
        # the sensible heat flux uses the same aerodynamic resistance
        Tₐ = state.air_temperature[1, 1]
        pₐ = state.air_pressure[1, 1]
        qₐ = state.specific_humidity[1, 1]
        cₐ = Terrarium.specific_heat_capacity_moist_air(constants.thermodynamics, qₐ)
        ρₐ = Thermodynamics.air_density(constants.thermodynamics, Terrarium.celsius_to_kelvin(constants.thermodynamics, Tₐ), pₐ, qₐ)
        @test state.sensible_heat_flux[1, 1] ≈ cₐ * ρₐ * (Tₛ - Tₐ) / rₐ rtol = 1.0e-8
        # under unstable stratification, the aerodynamic resistance depends on the skin temperature, so that a lagged conductance would differ
        if Tₛ > Tₐ
            fields_neutral = merge(Terrarium.get_fields(state, atmosphere, model.surface_energy_balance), (; skin_temperature = state.air_temperature))
            rₐ_neutral = Terrarium.aerodynamic_resistance(1, 1, grid, fields_neutral, constants, atmosphere)
            @test abs(rₐ - rₐ_neutral) > 1.0e-3 * rₐ
        end
    end

    @testset "Vegetated, $condition_name" for (condition_name, condition) in conditions
        model = LandModel(grid; soil, atmosphere, vegetation = PrescribedVegetation(NF))
        state = StateVariables(model)
        solve(state, grid, model, condition; leaf_area_index = NF(2))
        constants = model.constants
        evtr = Terrarium.get_evapotranspiration(model.surface_hydrology)
        interception = Terrarium.get_canopy_interception(model.surface_hydrology)
        ρ_air = Terrarium.air_density(1, 1, grid, state, atmosphere, constants)
        L_lv = constants.thermodynamics.latent_heat_vaporization
        Tₛ = state.skin_temperature[1, 1]
        Tg = state.ground_temperature[1, 1]
        β = state.ground_evaporation_resistance_factor[1, 1]
        g_stm = state.canopy_water_conductance[1, 1]
        f_can = state.saturation_canopy_water[1, 1]
        rₐ = Terrarium.aerodynamic_resistance(1, 1, grid, state, constants, atmosphere)
        rₐ_can = Terrarium.aerodynamic_resistance(1, 1, grid, state, atmosphere, evtr)
        Δq_s = Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmosphere, constants, Tₛ)
        # ground humidity difference blended with the canopy cover, at the ground temperature under the canopy
        f_v = 1 - exp(-state.leaf_area_index[1, 1] - state.stem_area_index[1, 1])
        Δq_g = f_v * Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmosphere, constants, Tg) + (1 - f_v) * Δq_s
        # conductances recomputed from the stored factors and the aerodynamic resistance at the solved skin temperature
        g_gnd = β / (rₐ + rₐ_can)
        g_can = f_can / rₐ
        g_trp = g_stm / (1 + g_stm * rₐ)
        Q_h = Δq_g * g_gnd + Δq_s * g_can + max(Δq_s * g_trp, 0)
        @test state.latent_heat_flux[1, 1] ≈ L_lv * ρ_air * Q_h rtol = 1.0e-8
        @test Terrarium.compute_surface_humidity_flux(1, 1, grid, state, evtr, interception, constants, atmosphere) ≈ Q_h rtol = 1.0e-8
        ρ_w = constants.material.density_water
        @test state.evaporation_ground[1, 1] ≈ Δq_g * g_gnd * ρ_air / ρ_w rtol = 1.0e-8
        @test state.transpiration[1, 1] ≈ max(Δq_s * g_trp, 0) * ρ_air / ρ_w rtol = 1.0e-8
    end

    @testset "Snow tiles, $condition_name" for (condition_name, condition) in conditions
        snow = SingleLayerSnow(NF)
        model = LandModel(grid; soil, atmosphere, snow, vegetation = nothing)
        state = StateVariables(model)
        solve(state, grid, model, condition; snow_water_equivalent = NF(0.001))
        constants = model.constants
        seb = model.surface_energy_balance
        hydrology = model.surface_hydrology
        L_lv = constants.thermodynamics.latent_heat_vaporization
        L_sg = constants.thermodynamics.latent_heat_sublimation
        ρ_w = constants.material.density_water
        # snow-free tile
        fields_sf = get_fields(state, SnowFree(), seb, atmosphere, hydrology, snow)
        ρ_air = Terrarium.air_density(1, 1, grid, fields_sf, atmosphere, constants)
        Tₛ = fields_sf.skin_temperature[1, 1]
        β = state.ground_evaporation_resistance_factor[1, 1]
        rₐ = Terrarium.aerodynamic_resistance(1, 1, grid, fields_sf, constants, atmosphere)
        Δq = Terrarium.compute_specific_humidity_difference(1, 1, grid, fields_sf, atmosphere, constants, Tₛ)
        @test state.snow_free.latent_heat_flux[1, 1] ≈ L_lv * ρ_air * β * Δq / rₐ rtol = 1.0e-8
        # snow-covered tile
        fields_sn = get_fields(state, SnowCovered(), seb, atmosphere, hydrology, snow)
        Tₛ_sn = fields_sn.skin_temperature[1, 1]
        rₐ_sn = Terrarium.aerodynamic_resistance(1, 1, grid, fields_sn, constants, atmosphere)
        Δq_sn = Terrarium.compute_specific_humidity_difference(1, 1, grid, fields_sn, atmosphere, constants, Tₛ_sn)
        E_subl = ρ_air * Δq_sn / (rₐ_sn * ρ_w)
        @test state.snow.sublimation[1, 1] ≈ E_subl rtol = 1.0e-8
        @test state.snow.latent_heat_flux[1, 1] ≈ ρ_w * L_sg * E_subl rtol = 1.0e-8
    end
end

@testset "Implicit skin temperature: LandModel stress test" begin
    grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.01, N = 100))
    NF = eltype(grid)
    # Soil + snow + surface energy/hydrology + prescribed vegetation
    seb = SurfaceEnergyBalance(NF)
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    snow = SingleLayerSnow(NF)
    vegetation = PrescribedVegetation(NF)
    model = LandModel(grid; soil, snow, vegetation, surface_energy_balance = seb)
    integrator = initialize(model)
    state = integrator.state

    @testset "Snow free, bare saturated soil" begin
        # Define a large range of conditions
        SW_range = NF.([50.0, 300, 1000.0])
        LW_range = NF.([100.0, 400.0])
        T_air_range = NF.([-40.0, 0.0, 10.0, 40.0])
        pres_range = NF.([90_000, 101_325, 105_000])
        humid_range = NF.([0.0, 0.5, 1.0])
        wind_range = NF.([0.1, 1.0, 10.0, 50.0])
        for config in Iterators.product(SW_range, LW_range, T_air_range, pres_range, humid_range, wind_range)
            SW, LW, T_air, pres, humid, wind = config
            test_state = deepcopy(state)
            results = test_skin_temperature_solve!(
                test_state, grid, model;
                surface_shortwave_down = SW,
                surface_longwave_down = LW,
                air_pressure = pres,
                air_temperature = T_air,
                relative_humidity = humid,
                ground_temperature = NF(0.95) * T_air - NF(1),
                windspeed = wind
            )
        end
    end

    @testset "Snow free, bare dry soil" begin
        # Define a large range of conditions
        SW_range = NF.([50.0, 300, 1000.0])
        LW_range = NF.([100.0, 400.0])
        T_air_range = NF.([-40.0, 0.0, 10.0, 40.0])
        pres_range = NF.([90_000, 101_325, 105_000])
        humid_range = NF.([0.0, 0.5, 1.0])
        wind_range = NF.([0.1, 1.0, 10.0, 50.0])
        for config in Iterators.product(SW_range, LW_range, T_air_range, pres_range, humid_range, wind_range)
            SW, LW, T_air, pres, humid, wind = config
            test_state = deepcopy(state)
            results = test_skin_temperature_solve!(
                test_state, grid, model;
                surface_shortwave_down = SW,
                surface_longwave_down = LW,
                air_pressure = pres,
                air_temperature = T_air,
                relative_humidity = humid,
                ground_temperature = NF(0.95) * T_air - NF(1),
                windspeed = wind,
                soil_moisture = NF(0)
            )
        end
    end

    @testset "Snow free, vegetated saturated soil" begin
        # Define a large range of conditions
        SW_range = NF.([50.0, 300, 1000.0])
        LW_range = NF.([100.0, 400.0])
        T_air_range = NF.([-40.0, 0.0, 10.0, 40.0])
        pres_range = NF.([90_000, 101_325, 105_000])
        humid_range = NF.([0.0, 0.5, 1.0])
        wind_range = NF.([0.1, 1.0, 10.0, 50.0])
        for config in Iterators.product(SW_range, LW_range, T_air_range, pres_range, humid_range, wind_range)
            SW, LW, T_air, pres, humid, wind = config
            test_state = deepcopy(state)
            results = test_skin_temperature_solve!(
                test_state, grid, model;
                surface_shortwave_down = SW,
                surface_longwave_down = LW,
                air_pressure = pres,
                air_temperature = T_air,
                relative_humidity = humid,
                ground_temperature = NF(0.8) * T_air - NF(1),
                windspeed = wind,
                leaf_area_index = NF(2)
            )
        end
    end

    @testset "Snow cover (partial)" begin
        # Define a large range of conditions
        SW_range = NF.([50.0, 300, 1000.0])
        LW_range = NF.([100.0, 400.0])
        T_air_range = NF.([-40.0, -10.0, 0.0])
        pres_range = NF.([90_000, 101_325, 105_000])
        humid_range = NF.([0.0, 0.5, 1.0])
        wind_range = NF.([0.1, 1.0, 10.0, 50.0])
        for config in Iterators.product(SW_range, LW_range, T_air_range, pres_range, humid_range, wind_range)
            SW, LW, T_air, pres, humid, wind = config
            test_state = deepcopy(state)
            results = test_skin_temperature_solve!(
                test_state, grid, model;
                surface_shortwave_down = SW,
                surface_longwave_down = LW,
                air_pressure = pres,
                air_temperature = T_air,
                relative_humidity = humid,
                ground_temperature = NF(0.9) * T_air - NF(1),
                windspeed = wind,
                snow_water_equivalent = NF(0.001)
            )
        end
    end

    @testset "Snow cover (full)" begin
        # Define a large range of conditions
        SW_range = NF.([50.0, 300, 1000.0])
        LW_range = NF.([100.0, 400.0])
        T_air_range = NF.([-40.0, -10.0, 0.0])
        pres_range = NF.([90_000, 101_325, 105_000])
        humid_range = NF.([0.0, 0.5, 1.0])
        wind_range = NF.([0.1, 1.0, 10.0, 50.0])
        for config in Iterators.product(SW_range, LW_range, T_air_range, pres_range, humid_range, wind_range)
            SW, LW, T_air, pres, humid, wind = config
            test_state = deepcopy(state)
            results = test_skin_temperature_solve!(
                test_state, grid, model;
                surface_shortwave_down = SW,
                surface_longwave_down = LW,
                air_pressure = pres,
                air_temperature = T_air,
                relative_humidity = humid,
                ground_temperature = NF(0.5) * T_air - NF(1),
                windspeed = wind,
                snow_water_equivalent = NF(0.1),
            )
        end
    end
end

@testset "Implicit skin temperature: BulkRichardsonAerodynamics on cold snow" begin
    grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.01, N = 100))
    NF = eltype(grid)
    # (name, stable function, broken): with the quadratic cutoff, the sensible heat flux at fixed wind decreases with the
    # skin temperature for Ri_c/3 < Ri < Ri_c, so that the residual of the snow tile is not monotonic and the default
    # Newton solver (10 iterations, no bracketing) stalls at a local extremum or leaves the root in some of these cases;
    # they are recorded as broken until the solver is safeguarded (see docs/dev/plans/2026-12-14-1-paladyn_aerodynamics.md)
    stable_functions = (
        ("no stable correction", Terrarium.NoStableCorrection(NF), false),
        ("inverse linear", Terrarium.InverseLinearStableFunction(NF), false),
        ("quadratic cutoff", Terrarium.QuadraticCutoffStableFunction(NF), true),
    )
    # pressures of 60–70 kPa are assumed for a high plateau and are not taken from forcing data
    pres_range = NF.([60_000, 65_000, 70_000, 101_325])
    humid_range = NF.([0.5, 1.0])
    snow_water_equivalent = NF(0.5)
    # Solve one case: with the convergence tests of `test_skin_temperature_solve!`, or, if `broken`, without recording
    # tests, returning whether it converged
    function solve_case!(test_state, model, broken; kwargs...)
        if broken
            set_skin_temperature_inputs!(test_state, grid, model; kwargs...)
            return skin_temperature_converged(test_state, grid, model)
        else
            test_skin_temperature_solve!(test_state, grid, model; kwargs...)
            return true
        end
    end
    for (stable_name, stable, broken) in stable_functions
        aerodynamics = Terrarium.BulkRichardsonAerodynamics(NF; stability_function = Terrarium.PiecewiseStabilityFunction(NF; stable))
        atmosphere = Terrarium.PrescribedAtmosphere(NF; aerodynamics)
        seb = SurfaceEnergyBalance(NF)
        soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
        snow = SingleLayerSnow(NF)
        vegetation = PrescribedVegetation(NF)
        model = LandModel(grid; soil, snow, vegetation, atmosphere, surface_energy_balance = seb)
        state = initialize(model).state

        @testset "$stable_name, polar-night inversion on deep snow" begin
            LW_range = NF.([60.0, 67.0, 80.0])
            T_air_range = NF.([-45.0, -52.0, -60.0])
            wind_range = NF.([1.0, 3.0, 5.0, 7.0, 10.0])
            converged = Bool[]
            for (LW, T_air, pres, humid, wind) in Iterators.product(LW_range, T_air_range, pres_range, humid_range, wind_range)
                ok = solve_case!(
                    deepcopy(state), model, broken;
                    surface_shortwave_down = zero(NF),
                    surface_longwave_down = LW,
                    air_pressure = pres,
                    air_temperature = T_air,
                    relative_humidity = humid,
                    ground_temperature = NF(-50),
                    windspeed = wind,
                    snow_water_equivalent,
                )
                push!(converged, ok)
            end
            broken && @test_broken all(converged)
        end

        @testset "$stable_name, skin temperature seed sweep" begin
            # median forcing of the polar-night inversion; the seed spans Ri ≈ -0.09 to 0.8 at the reference height of 10 m
            T_air = NF(-52)
            converged = Bool[]
            for ΔT in NF.(5:-5:-45)
                test_state = deepcopy(state)
                ok = solve_case!(
                    test_state, model, broken;
                    surface_shortwave_down = zero(NF),
                    surface_longwave_down = NF(67),
                    air_pressure = NF(65_000),
                    air_temperature = T_air,
                    relative_humidity = NF(0.5),
                    ground_temperature = NF(-50),
                    windspeed = NF(5),
                    snow_water_equivalent,
                    skin_temperature_seed = T_air + ΔT,
                )
                # repeated solves under fixed forcing do not oscillate between steps
                Ts = [test_state.skin_temperature[1, 1]]
                LEs = [test_state.latent_heat_flux[1, 1]]
                for _ in 1:6
                    Terrarium.update_state!(test_state, model, InputSources(NF))
                    push!(Ts, test_state.skin_temperature[1, 1])
                    push!(LEs, test_state.latent_heat_flux[1, 1])
                end
                ΔTs = diff(Ts)
                ΔLEs = diff(LEs)
                checks = (
                    all(isfinite, Ts),
                    all(isfinite, LEs),
                    abs(ΔTs[end]) < 1.0e-3,
                    !any(i -> ΔTs[i] * ΔTs[i + 1] < 0 && abs(ΔTs[i]) > 1.0e-3, 1:(length(ΔTs) - 1)),
                    abs(ΔLEs[end]) < 1.0e-2,
                    !any(i -> ΔLEs[i] * ΔLEs[i + 1] < 0 && abs(ΔLEs[i]) > 1.0e-2, 1:(length(ΔLEs) - 1)),
                )
                if broken
                    push!(converged, ok && all(checks))
                else
                    for check in checks
                        @test check
                    end
                end
            end
            broken && @test_broken all(converged)
        end

        @testset "$stable_name, unstable windy conditions on deep snow" begin
            SW_range = NF.([0.0, 80.0])
            seed_range = NF.([-10.0, -20.0])
            wind_range = NF.([15.0, 20.0, 30.0])
            for (SW, seed, pres, humid, wind) in Iterators.product(SW_range, seed_range, pres_range, humid_range, wind_range)
                # the unstable side converges with the quadratic cutoff as well, so it is tested for all stable functions
                solve_case!(
                    deepcopy(state), model, false;
                    surface_shortwave_down = SW,
                    surface_longwave_down = NF(110),
                    air_pressure = pres,
                    air_temperature = NF(-22),
                    relative_humidity = humid,
                    ground_temperature = NF(-20),
                    windspeed = wind,
                    snow_water_equivalent,
                    skin_temperature_seed = seed,
                )
            end
        end
    end
end

@testset "Implicit skin temperature: cold, calm, clear night over a rough surface" begin
    # Clear-sky night (no shortwave, low downwelling longwave) with weak wind over a rough, forest-like surface
    # (z₀ₘ = 1 m, an order of magnitude from memory), where the surface cools below the air and the stable branches
    # matter most; bare saturated soil and a deep snowpack
    grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.01, N = 100))
    NF = eltype(grid)
    surface_roughness = Terrarium.ConstantSurfaceRoughness(NF; momentum_roughness_length = 1.0, heat_roughness_length = exp(-2))
    # (name, stable function, broken on snow): with the quadratic cutoff, the snow tile does not converge in some of these
    # cases (non-monotonic residual, see the cold-snow testset); they are recorded as broken until the solver is safeguarded
    stable_functions = (
        ("no stable correction", Terrarium.NoStableCorrection(NF), false),
        ("inverse linear", Terrarium.InverseLinearStableFunction(NF), false),
        ("quadratic cutoff", Terrarium.QuadraticCutoffStableFunction(NF), true),
    )
    LW_range = NF.([150.0, 180.0, 220.0])
    T_air_range = NF.([-30.0, -15.0, 0.0])
    wind_range = NF.([0.5, 1.0, 2.0])
    humid_range = NF.([0.5, 1.0])
    for (stable_name, stable, broken_on_snow) in stable_functions
        aerodynamics = Terrarium.BulkRichardsonAerodynamics(NF; surface_roughness, stability_function = Terrarium.PiecewiseStabilityFunction(NF; stable))
        atmosphere = Terrarium.PrescribedAtmosphere(NF; aerodynamics)
        soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
        model = LandModel(grid; soil, snow = SingleLayerSnow(NF), vegetation = PrescribedVegetation(NF), atmosphere, surface_energy_balance = SurfaceEnergyBalance(NF))
        state = initialize(model).state
        @testset "$stable_name, $surface_name" for (surface_name, snow_water_equivalent) in (("bare saturated soil", zero(NF)), ("deep snow", NF(0.5)))
            broken = broken_on_snow && snow_water_equivalent > 0
            converged = Bool[]
            for (LW, T_air, wind, humid) in Iterators.product(LW_range, T_air_range, wind_range, humid_range)
                test_state = deepcopy(state)
                inputs = (;
                    surface_shortwave_down = zero(NF),
                    surface_longwave_down = LW,
                    air_pressure = NF(101_325),
                    air_temperature = T_air,
                    relative_humidity = humid,
                    ground_temperature = T_air + NF(5),
                    windspeed = wind,
                    snow_water_equivalent,
                )
                if broken
                    set_skin_temperature_inputs!(test_state, grid, model; inputs...)
                    ok = skin_temperature_converged(test_state, grid, model)
                else
                    test_skin_temperature_solve!(test_state, grid, model; inputs...)
                    ok = true
                end
                # repeated solves under fixed forcing do not oscillate between steps
                Ts = [test_state.skin_temperature[1, 1]]
                for _ in 1:6
                    Terrarium.update_state!(test_state, model, InputSources(NF))
                    push!(Ts, test_state.skin_temperature[1, 1])
                end
                ΔTs = diff(Ts)
                checks = (
                    all(isfinite, Ts),
                    abs(ΔTs[end]) < 1.0e-3,
                    !any(i -> ΔTs[i] * ΔTs[i + 1] < 0 && abs(ΔTs[i]) > 1.0e-3, 1:(length(ΔTs) - 1)),
                )
                if broken
                    push!(converged, ok && all(checks))
                else
                    for check in checks
                        @test check
                    end
                end
            end
            broken && @test_broken all(converged)
        end
    end
end

@testset "PALADYNCanopyEvapotranspiration: ground humidity difference blended with the canopy cover" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(N = 10))
    atmosphere = Terrarium.PrescribedAtmosphere(NF; aerodynamics = Terrarium.BulkRichardsonAerodynamics(NF))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    # ground colder than the air, as in the cases where the ground evaporation at the ground temperature runs away
    inputs = (
        surface_shortwave_down = 300.0, surface_longwave_down = 400.0, air_pressure = 101_325,
        air_temperature = 10.0, relative_humidity = 0.7, ground_temperature = 8.5, windspeed = 2.0,
    )
    model_bare = LandModel(grid; soil, atmosphere, vegetation = nothing)
    state_bare = StateVariables(model_bare)
    test_skin_temperature_solve!(state_bare, grid, model_bare; inputs...)
    evtr_bare = Terrarium.get_evapotranspiration(model_bare.surface_hydrology)
    interception_bare = Terrarium.get_canopy_interception(model_bare.surface_hydrology)
    Tₛ = state_bare.skin_temperature[1, 1]
    Qh_bare = Terrarium.compute_surface_humidity_fluxes(1, 1, grid, state_bare, evtr_bare, interception_bare, model_bare.constants, atmosphere)
    for LAI in (0.0, 0.1, 0.5, 2.0, 10.0)
        model = LandModel(grid; soil, atmosphere, vegetation = PrescribedVegetation(NF))
        state = StateVariables(model)
        set!(state.stem_area_index, zero(NF))
        test_skin_temperature_solve!(state, grid, model; inputs..., leaf_area_index = LAI)
        # evaluate both schemes at the same skin temperature
        set!(state.skin_temperature, Tₛ)
        constants = model.constants
        evtr = Terrarium.get_evapotranspiration(model.surface_hydrology)
        interception = Terrarium.get_canopy_interception(model.surface_hydrology)
        Qh_gnd, _, _ = Terrarium.compute_surface_humidity_fluxes(1, 1, grid, state, evtr, interception, constants, atmosphere)
        @test Terrarium.canopy_cover_fraction(1, 1, grid, state, evtr) ≈ 1 - exp(-LAI)
        if LAI == 0
            # without canopy, the ground evaporation is that of bare ground
            @test state.ground_evaporation_resistance_factor[1, 1] == state_bare.ground_evaporation_resistance_factor[1, 1]
            @test Qh_gnd ≈ Qh_bare rtol = 1.0e-12
        end
        # the difference from the ground evaporation at the ground temperature is bounded by exp(-LAI - SAI)
        β = state.ground_evaporation_resistance_factor[1, 1]
        rₐ = Terrarium.aerodynamic_resistance(1, 1, grid, state, constants, atmosphere)
        rₐ_can = Terrarium.aerodynamic_resistance(1, 1, grid, state, atmosphere, evtr)
        g_gnd = β / (rₐ + rₐ_can)
        Δq_s = Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmosphere, constants, Tₛ)
        Δq_g = Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmosphere, constants, state.ground_temperature[1, 1])
        @test abs(Qh_gnd - Δq_g * g_gnd) <= exp(-LAI) * abs(Δq_s - Δq_g) * g_gnd * (1 + 1.0e-12)
    end
end

@testset "Implicit skin temperature: PALADYN ground evaporation in calm saturated air" begin
    # Bare saturated soil under saturated air with the ground colder than the air, at low wind speed: inputs of the stress
    # test (snow free, bare saturated soil) that did not converge with `BulkRichardsonAerodynamics` while the ground
    # evaporation used the humidity difference at the ground temperature regardless of the canopy cover.
    # (shortwave down, longwave down, air temperature, ground temperature, wind speed)
    conditions = (
        (50.0, 400.0, 10.0, 8.5, 0.1),
        (300.0, 400.0, 40.0, 37.0, 1.0),
        (1000.0, 100.0, 40.0, 37.0, 0.1),
        (1000.0, 400.0, 40.0, 37.0, 0.1),
    )
    grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.01, N = 100))
    NF = eltype(grid)
    # reference heights of 10 m (the default) and of the lowest level of SpeedyWeather's Frierson σ coordinates; the
    # linear unstable function is CLIMBER-X's f_u = 2 at 100 m rescaled to the reference height
    @testset "z_ref = $z_ref m" for z_ref in (10.0, 169.13)
        unstable = Terrarium.LinearUnstableFunction(NF; unstable_factor = 200 / z_ref)
        stable = Terrarium.InverseLinearStableFunction(NF; stable_factor = 5.0)
        aerodynamics = Terrarium.BulkRichardsonAerodynamics(NF; stability_function = Terrarium.PiecewiseStabilityFunction(NF; unstable, stable))
        atmosphere = Terrarium.PrescribedAtmosphere(NF; altitude = z_ref, aerodynamics)
        soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
        model = LandModel(grid; soil, snow = SingleLayerSnow(NF), vegetation = PrescribedVegetation(NF), atmosphere)
        state = initialize(model).state
        # without canopy and from a sparse to a dense canopy
        @testset "LAI = $LAI" for LAI in (0.0, 0.1, 0.5, 2.0)
            for (SW, LW, T_air, T_ground, wind) in conditions, pres in (90_000, 101_325, 105_000)
                test_skin_temperature_solve!(
                    deepcopy(state), grid, model;
                    surface_shortwave_down = SW,
                    surface_longwave_down = LW,
                    air_pressure = pres,
                    air_temperature = T_air,
                    relative_humidity = 1.0,
                    ground_temperature = T_ground,
                    windspeed = wind,
                    leaf_area_index = LAI,
                )
            end
        end
    end
end

# # For interactive testing
# grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.01, N = 100))
# NF = eltype(grid)
# # Soil + snow + surface energy/hydrology + prescribed vegetation
# skinT = ImplicitSkinTemperature(NF, solver = Terrarium.RootSolver(NF; max_iterations = 100))
# seb = SurfaceEnergyBalance(NF, skin_temperature = skinT)
# soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
# snow = SingleLayerSnow(NF)
# vegetation = PrescribedVegetation(NF)
# model = LandModel(grid; soil, snow, vegetation, surface_energy_balance = seb)
# integrator = initialize(model)
# state = integrator.state
# SW = NF(300)
# LW = NF(400)
# pres = NF(101_325)
# T_air = NF(0.0)
# humid = NF(0.5)
# wind = NF(10.0)
# nf = NF(0.0)
# test_state = deepcopy(state)
# results = test_skin_temperature_solve!(
#     test_state, grid, model;
#     surface_shortwave_down = SW,
#     surface_longwave_down = LW,
#     air_pressure = pres,
#     air_temperature = T_air,
#     relative_humidity = humid,
#     ground_temperature = nf * T_air,
#     windspeed = wind,
#     snow_water_equivalent = NF(1.0)
# )
# @info "$(results.skin_temperature)"
