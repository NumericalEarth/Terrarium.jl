using Terrarium
using Test

using Enzyme

function build_snow_model(arch, ::Type{NF}) where {NF}
    grid = ColumnGrid(arch, NF, ExponentialSpacing(N = 3))
    model = SnowModel(grid)
    return model
end

# Differentiability of the snow-specific physics. These are function-level adjoint checks: the snow energy
# closure reuses the medium-agnostic `FreeWater` maps (`liquid_water_fraction`, `energy_to_temperature`),
# whose adjoints are already covered in `soil_energy_diff.jl`, so here we exercise the snow-specific
# diagnostics and fluxes.

@testset "Snow meltwater outflow: differentiability" begin
    # storage-limited Darcy outflow M_r = min(K_sat·S*³, (θ_liq − L_c)·W/τ_m); gradients w.r.t. the
    # liquid fraction and the snow water equivalent
    hydraulics = ConstantSnowHydraulics(Float64)
    ## above capillary retention, thick pack (Darcy-limited) -> nonzero gradient w.r.t. θ_liq only
    grad, = Enzyme.autodiff(Reverse, Terrarium.compute_meltwater_outflow, Active, Const(hydraulics), Active(0.5), Active(10.0))
    @test isfinite(grad[2])
    @test grad[2] > 0
    @test iszero(grad[3])
    ## above capillary retention, thin pack (storage-limited) -> nonzero gradients w.r.t. θ_liq and W
    grad, = Enzyme.autodiff(Reverse, Terrarium.compute_meltwater_outflow, Active, Const(hydraulics), Active(0.5), Active(0.005))
    @test grad[2] > 0
    @test grad[3] > 0
    ## below capillary retention -> no outflow, zero gradients
    grad, = Enzyme.autodiff(Reverse, Terrarium.compute_meltwater_outflow, Active, Const(hydraulics), Active(0.01), Active(0.005))
    @test iszero(grad[2])
    @test iszero(grad[3])
end

@testset "Snow cover fraction: differentiability" begin
    # f_snow = W/(W + W_ref); gradient w.r.t. SWE is positive for W > 0 and zero for clamped W < 0
    cover = FractionalSnowCover(Float64)
    grad, = Enzyme.autodiff(Reverse, Terrarium.compute_snow_cover_fraction, Active, Const(cover), Active(0.05))
    @test isfinite(grad[2])
    @test grad[2] > 0
    grad, = Enzyme.autodiff(Reverse, Terrarium.compute_snow_cover_fraction, Active, Const(cover), Active(-1.0))
    @test iszero(grad[2])   # clamped: ∂f/∂W = 0 for W < 0
end

@testset "Snow depth: differentiability" begin
    # d_snow = W·ρ_w/ρ_snow; gradient w.r.t. SWE is ρ_w/ρ_snow for W > 0
    snow = SingleLayerSnow(Float64)
    ρ_snow = Terrarium.snow_density(snow)
    ρ_w = 1000.0
    grad, = Enzyme.autodiff(Reverse, Terrarium.compute_snow_depth, Active, Const(snow), Active(0.1), Const(ρ_snow), Const(ρ_w))
    @test grad[2] ≈ ρ_w / ρ_snow
end

@testset "Snow thermal conductivity: differentiability" begin
    # κ = a·(ρ_snow/ρ_w)^b; gradient w.r.t. bulk density is finite and positive
    cond = PowerLawSnowThermalConductivity(Float64)
    material = PhysicalConstants(Float64).material
    grad, = Enzyme.autodiff(Reverse, Terrarium.compute_thermal_conductivity, Active, Const(cond), Const(material), Active(250.0))
    @test isfinite(grad[3])
    @test grad[3] > 0
end

@testset "Snow basal heat flux: differentiability" begin
    # Q_base = (T_soil − T_snow) / (Δz_soil/(2κ_soil) + d_snow/(2κ_snow)), computed by
    # compute_snow_basal_heat_flux(i, j, grid, fields, snow, soil, constants) from soil/snow state
    # (κ_soil from soil_composition, κ_snow from the snow density closure). This now depends on the soil
    # component's state, so differentiate the field-based kernel function directly via Duplicated(state,
    # dstate), mirroring the closure! pattern in soil_hydrology_diff.jl, rather than a standalone scalar
    # closure (which no longer exists — the real function reads composition-dependent conductivities).
    grid = ColumnGrid(CPU(), Float64, ExponentialSpacing(N = 5))
    soil = SoilEnergyWaterCarbon(Float64; hydrology = SoilHydrology(Float64, NoFlow()))
    snow = SingleLayerSnow(Float64)
    land = LandModel(grid; soil, snow, vegetation = nothing)
    integrator = initialize(
        land;
        initializers = (
            temperature = (x, z) -> -10.0 - 0.01 * z,
            saturation_water_ice = (x, z) -> 0.8,
            snow_water_equivalent = 0.05,
            snow_temperature = -5.0,
        )
    )
    state = integrator.state
    Terrarium.closure!(state, land)
    compute_auxiliary!(state, land)

    dstate = make_zero(state)
    Enzyme.autodiff(
        set_runtime_activity(Reverse),
        Terrarium.compute_snow_basal_heat_flux,
        Active,
        Const(1), Const(1), Const(grid),
        Duplicated(state, dstate),
        Const(snow), Const(soil), Const(land.constants)
    )
    dQ_dTsoil = only(Array(interior(dstate.ground_temperature)))
    dQ_dTsnow = only(Array(interior(dstate.snow_temperature)))
    @test isfinite(dQ_dTsoil)
    @test isfinite(dQ_dTsnow)
    # Q_base is linear in both temperatures with equal and opposite slopes: 1/(R_soil+R_snow)
    @test dQ_dTsoil > 0
    @test dQ_dTsoil ≈ -dQ_dTsnow
end

@testset "Snow model: timestep!" begin
    model = build_snow_model(CPU(), Float64)
    integrator = initialize(
        model;
        initializers = (
            snow_water_equivalent = 0.3,
            snow_temperature = -5.0,
            snow_surface_heat_flux = 50.0,
            snow_basal_heat_flux = 0.0,
        )
    )
    state = integrator.state
    # perturb into the phase-change band (partial liquid fraction) so the Darcy meltwater outflow
    # nonlinearity is active, then resync the closure so `snow_temperature`/`snow_liquid_fraction` are consistent
    set!(state.snow_energy, state.snow_energy[1, 1, 1] / 4)
    Terrarium.closure!(state, model)
    @test 0 < state.snow_liquid_fraction[1, 1, 1] < 1

    dintegrator = make_zero(integrator)
    dintegrator.state.snow_energy .= 1.0
    dintegrator.state.snow_water_equivalent .= 1.0
    Δt = get_timestepper(integrator.model).Δt
    @time Enzyme.autodiff(set_runtime_activity(Reverse), timestep!, Const, Duplicated(integrator, dintegrator), Const(Δt))
    @test all(isfinite.(dintegrator.state.snow_water_equivalent))
    @test all(isfinite.(dintegrator.state.snow_energy))
    @test all(isfinite.(dintegrator.state.snow_liquid_fraction))
end

# Single-column `LandModel` with snow and a tiled surface energy balance under constant forcing, with the
# auxiliaries (albedo, evapotranspiration conductances, snow properties) diagnosed for the current state.
function tiled_seb_state(forcing)
    grid = ColumnGrid(CPU(), Float64, ExponentialSpacing(N = 5))
    soil = SoilEnergyWaterCarbon(Float64; hydrology = SoilHydrology(Float64, NoFlow()))
    land = LandModel(grid; soil, snow = SingleLayerSnow(Float64), vegetation = nothing)
    initializers = (
        temperature = (x, z) -> 1.0,
        saturation_water_ice = (x, z) -> 0.5,
        snow_water_equivalent = 0.1,
        snow_temperature = -2.0,
    )
    integrator = initialize(land; initializers)
    state = integrator.state
    set!(state.air_temperature, forcing.air_temperature)
    set!(state.specific_humidity, forcing.specific_humidity)
    set!(state.windspeed, 3.0)
    set!(state.surface_shortwave_down, forcing.surface_shortwave_down)
    set!(state.surface_longwave_down, forcing.surface_longwave_down)
    Terrarium.closure!(state, land)
    compute_auxiliary!(state, land)
    return land, state
end

# Snow-top heat flux f·Q_topˢⁿ of the tiled surface energy balance at the (single) grid cell of `land`, evaluated
# with the kernel functions of the snow-covered tile solve and the aggregation (see `solve_surface_energy_balance!`)
# rather than through the kernel launches: solve the tile skin temperature from the value stored in `state`, limit it
# to the melting point, recompute the sublimation and the tile fluxes, and form the demand of the tile.
function snow_top_heat_flux!(state, land)
    grid = get_grid(land)
    seb = land.surface_energy_balance
    constants = land.constants
    atmos = land.atmosphere
    hydrology = land.surface_hydrology
    snow = land.snow
    tile = SnowCovered()
    out = merge(Terrarium.auxiliary_fields(state, tile, seb), (; sublimation = state.snow.sublimation))
    fields = get_fields(state, tile, seb, atmos, hydrology, snow)
    Terrarium.solve_skin_temperature!(out, 1, 1, grid, fields, tile, seb.skin_temperature, seb, constants, atmos, hydrology, snow)
    Terrarium.compute_tile_sublimation!(out, 1, 1, grid, fields, constants, atmos, hydrology)
    Terrarium.compute_surface_energy_fluxes!(out, 1, 1, grid, fields, tile, seb, constants, atmos, hydrology, snow)
    Q_top = Terrarium.compute_ground_heat_flux_demand(1, 1, grid, fields, seb.ground_heat_flux, seb)
    f = Terrarium.snow_cover_fraction(1, 1, grid, fields, snow)
    return f * Q_top
end

# Central finite difference of the snow-top heat flux w.r.t. the surface field `name`, each evaluation solved
# from a copy of the same initial `state`
function snow_top_heat_flux_central_difference(state, land, name; h = 1.0e-4)
    perturbed(δ) = begin
        state_δ = deepcopy(state)
        field = getproperty(state_δ, name)
        set!(field, field[1, 1, end] + δ)
        snow_top_heat_flux!(state_δ, land)
    end
    return (perturbed(h) - perturbed(-h)) / (2h)
end

@testset "Tiled surface energy balance: differentiability across the melting-point limit" begin
    # Warm forcing: the snow tile solve is limited to the melting point (Tₛˢⁿ = 0 °C), so f·Q_topˢⁿ is the
    # demand at 0 °C, whose shortwave sensitivity is −f·(1 − α_snow). Cold forcing: the limit is inactive and the
    # sensitivity passes through the implicit snow tile solve. Both cases are far from the kink at 0 °C.
    warm = (air_temperature = 15.0, specific_humidity = 0.008, surface_shortwave_down = 250.0, surface_longwave_down = 320.0)
    cold = (air_temperature = -10.0, specific_humidity = 0.001, surface_shortwave_down = 100.0, surface_longwave_down = 230.0)
    for (forcing, limited) in ((warm, true), (cold, false))
        land, state = tiled_seb_state(forcing)
        # converge the tile skin temperatures with the full tiled solve, which seeds the solves below; the kernel
        # functions evaluated at the grid cell reproduce its snow-top heat flux
        grid = get_grid(land)
        Terrarium.solve_surface_energy_balance!(state, grid, land.surface_energy_balance, land.constants, land.atmosphere, land.surface_hydrology, land.snow)
        @test snow_top_heat_flux!(deepcopy(state), land) ≈ state.snow_surface_heat_flux[1, 1, end] rtol = 1.0e-10
        Ts_snow = state.snow.skin_temperature[1, 1, end]
        @test limited ? Ts_snow == 0 : Ts_snow < -1
        f = state.snow_cover_fraction[1, 1, end]
        @test 0 < f < 1

        # Seed the snow-covered tile at 0 °C, away from its root under cold forcing, so that the Newton iterations
        # carry the response of the skin temperature: seeded at its own root, the solve takes no iteration and the
        # derivative of the executed program is that at a fixed skin temperature
        set!(state.snow.skin_temperature, 0.0)
        state₀ = deepcopy(state)
        dstate = make_zero(state)
        Enzyme.autodiff(
            set_runtime_activity(Reverse),
            snow_top_heat_flux!,
            Active,
            Duplicated(state, dstate),
            Const(land)
        )
        dQ_dTair = dstate.air_temperature[1, 1, end]
        dQ_dSW = dstate.surface_shortwave_down[1, 1, end]
        @test isfinite(dQ_dTair)
        @test isfinite(dQ_dSW)
        # warmer air and more sunshine deliver more energy to the snowpack (Q_top is positive upward)
        @test dQ_dTair < 0
        @test dQ_dSW < 0
        @test dQ_dTair ≈ snow_top_heat_flux_central_difference(state₀, land, :air_temperature) rtol = 1.0e-4
        @test dQ_dSW ≈ snow_top_heat_flux_central_difference(state₀, land, :surface_shortwave_down) rtol = 1.0e-4
        if limited
            α_snow = land.snow.albedo.snow_albedo
            @test dQ_dSW ≈ -f * (1 - α_snow) rtol = 1.0e-8
        end
    end
end
