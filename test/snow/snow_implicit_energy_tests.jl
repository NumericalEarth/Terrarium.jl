using Terrarium
using Test

using Oceananigans.TimeSteppers: update_state!

# Implicit snow heat conduction of a `LandModel` under IMEX (see `implicit_operator` of `SingleLayerSnow` for
# `snow_energy` and docs/dev/plans/2026-12-24-1-implicit_snow_energy.md).

# Cold, clear-sky forcing without precipitation
const cold_forcing = (
    air_temperature = -25.0,
    specific_humidity = 0.0005,
    windspeed = 3.0,
    surface_shortwave_down = 0.0,
    surface_longwave_down = 180.0,
)

# `LandModel` on a single column with `NoFlow` soil hydrology (no heat advection by water), a pack of snow water
# equivalent `W₀` (m) at `T_snow₀` (°C) over soil at `T_soil₀` (°C), and the cold forcing above
function snow_column(
        ::Type{NF} = Float64; W₀ = 0.05, T_snow₀ = -10.0, T_soil₀ = -2.0, iterations = 2, Δt = 3600.0, snowfall = 0.0,
        timestepper = IMEX(ForwardEuler(NF; Δt), BackwardEuler(NF; solver = Picard(NF; iterations)))
    ) where {NF}
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 30))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, NoFlow()))
    land = LandModel(grid; soil, vegetation = nothing, timestepper)
    initializers = (
        temperature = (x, z) -> T_soil₀,
        saturation_water_ice = (x, z) -> 0.5,
        snow_water_equivalent = W₀,
        snow_temperature = T_snow₀,
    )
    integrator = initialize(land; initializers)
    state = integrator.state
    for (name, value) in pairs(cold_forcing)
        set!(getproperty(state, name), value)
    end
    set!(state.rainfall, 0)
    set!(state.snowfall, snowfall)
    return land, integrator
end

top_value(field) = Array(interior(field))[1, 1, end]

# Explicit stages `Ū⁺` and `W⁺` of the snow variables from the tendencies of the current state
function snow_explicit_stages(state, Δt)
    stage(name) = (u = similar(getproperty(state, name)); set!(u, getproperty(state, name)); u .+= Δt .* getproperty(state.tendencies, name); u)
    return (snow_energy = stage(:snow_energy), snow_water_equivalent = stage(:snow_water_equivalent))
end

# Linear basal flux coefficients (Λ, A, d_eff) of the implicit step at the current state
function conduction_coefficients(land, state, explicit_water)
    grid = land.grid
    fields = Terrarium.snow_conduction_fields(state, land.snow, land.soil)
    return Terrarium.compute_implicit_snow_heat_conduction_coefficients(
        1, 1, grid, fields, explicit_water, land.snow, land.soil, land.constants
    )
end

# Snow temperature T(Ū) of the closure on the frozen branch, with the depth `d_eff` of the explicit stage
function frozen_branch_temperature(land, state, Ū, d_eff)
    snow = land.snow
    constants = land.constants
    ρ_snow = Terrarium.compute_snow_density(1, 1, land.grid, state, snow.density)
    C_i = Terrarium.compute_snow_volumetric_heat_capacity(snow, constants, ρ_snow, zero(Ū))
    L_f = constants.thermodynamics.latent_heat_fusion
    return min((Ū / d_eff + ρ_snow * L_f) / C_i, zero(Ū))
end

# One implicit step of the snow energy through the hooks of the `LandModel`, from explicit stages `stages`
function snow_energy_step!(land, state, stages, Δt; final = true)
    operator = Terrarium.implicit_operator(land.snow, state, land.grid, Val(:snow_energy))
    rhs = similar(state.snow_energy)
    iteration = Terrarium.Iteration(:snow_energy; target = :snow_temperature, final)
    Terrarium.linearize!(operator, rhs, state, land, stages, Δt, iteration)
    Terrarium.solve!(state.snow_temperature, operator, rhs, Δt)
    Terrarium.implicit_update!(state, land, operator, stages, Δt, iteration)
    return nothing
end

@testset "Implicit snow heat conduction: exact backward Euler step" begin
    Δt = 3 * 3600.0
    # frozen pack over colder soil, and a thin, partially melted pack over warm soil (melting-point branch)
    for (W₀, T_snow₀, T_soil₀) in ((0.05, -10.0, -2.0), (0.002, 0.0, 5.0))
        land, integrator = snow_column(; W₀, T_snow₀, T_soil₀, Δt)
        state = integrator.state
        update_state!(integrator)
        stages = snow_explicit_stages(state, Δt)
        Λ, A, d_eff = conduction_coefficients(land, state, stages.snow_water_equivalent)
        @test Λ > 0
        snow_energy_step!(land, state, stages, Δt; final = false)
        Ū = top_value(state.snow_energy)
        Ū⁺ = top_value(stages.snow_energy)
        T = top_value(state.snow_temperature)
        # the update solves G(Ū) = Ū − Ū⁺ − Δt (A − Λ T(Ū)) = 0 to round-off, with T = T(Ū) ≤ 0
        @test T <= 0
        @test T ≈ frozen_branch_temperature(land, state, Ū, d_eff) atol = 1.0e-10
        @test Ū - Ū⁺ - Δt * (A - Λ * T) ≈ 0 atol = 1.0e-9 * abs(Ū⁺)
    end
    # at the kink: an explicit stage whose solution is exactly at the melting point
    land, integrator = snow_column(; Δt)
    state = integrator.state
    update_state!(integrator)
    stages = snow_explicit_stages(state, Δt)
    Λ, A, d_eff = conduction_coefficients(land, state, stages.snow_water_equivalent)
    ρ_snow = Terrarium.compute_snow_density(1, 1, land.grid, state, land.snow.density)
    L_f = land.constants.thermodynamics.latent_heat_fusion
    set!(stages.snow_energy, -d_eff * ρ_snow * L_f - Δt * A)
    snow_energy_step!(land, state, stages, Δt; final = false)
    @test top_value(state.snow_temperature) ≈ 0 atol = 1.0e-10
    @test top_value(state.snow_energy) ≈ -d_eff * ρ_snow * L_f
end

@testset "Implicit snow heat conduction: soil correction of the basal flux" begin
    Δt = 3600.0
    land, integrator = snow_column(; Δt)
    state = integrator.state
    update_state!(integrator)
    stages = snow_explicit_stages(state, Δt)
    fK_base, _, _ = conduction_coefficients(land, state, stages.snow_water_equivalent)
    Q_base_old = top_value(state.snow_basal_heat_flux)
    Q_top_old = top_value(state.snow_surface_heat_flux)
    soil_flux_old = top_value(state.soil_heat_flux)
    T_soil = top_value(state.ground_temperature)
    U_top_old = top_value(state.internal_energy)
    snow_energy_step!(land, state, stages, Δt; final = true)
    T = top_value(state.snow_temperature)
    Q_base_new = fK_base * (T_soil - T)
    ground_grid = ground_domain(land.grid)
    Δz_soil = Terrarium.Δzᵃᵃᶜ(1, 1, ground_grid.Nz, ground_grid)
    @test top_value(state.snow_basal_heat_flux) ≈ Q_base_new
    @test top_value(state.soil_heat_flux) ≈ soil_flux_old + Q_base_new - Q_base_old
    @test top_value(state.internal_energy) ≈ U_top_old - Δt * (Q_base_new - Q_base_old) / Δz_soil
    # the snow-top flux of the surface energy balance is explicit: unchanged by the step, and part of the
    # explicit stage, so that the implicit step adds the applied basal flux only
    @test top_value(state.snow_surface_heat_flux) == Q_top_old
    @test top_value(state.snow_energy) - top_value(stages.snow_energy) ≈ Δt * top_value(state.snow_basal_heat_flux)
    # the non-final iterations leave the soil untouched
    land, integrator = snow_column(; Δt)
    state = integrator.state
    update_state!(integrator)
    stages = snow_explicit_stages(state, Δt)
    U_top_old = top_value(state.internal_energy)
    Q_base_old = top_value(state.snow_basal_heat_flux)
    Q_top_old = top_value(state.snow_surface_heat_flux)
    snow_energy_step!(land, state, stages, Δt; final = false)
    @test top_value(state.internal_energy) == U_top_old
    @test top_value(state.snow_basal_heat_flux) == Q_base_old
    @test top_value(state.snow_surface_heat_flux) == Q_top_old
end

@testset "Implicit snow heat conduction: independent of the number of Picard iterations" begin
    energies = map((1, 2, 5)) do iterations
        _, integrator = snow_column(; iterations)
        timestep!(integrator, 3600.0)
        top_value(integrator.state.snow_energy)
    end
    @test energies[1] == energies[2] == energies[3]
end

@testset "Implicit snow heat conduction: fresh snowfall on a frozen pack is not drained" begin
    Δt = 3600.0
    snowfall = 5.0e-3 / Δt # 5 mm SWE in one step
    land, integrator = snow_column(; W₀ = 0.01, snowfall, Δt)
    state = integrator.state
    update_state!(integrator)
    W⁺ = top_value(state.snow_water_equivalent) + Δt * top_value(state.tendencies.snow_water_equivalent)
    timestep!(integrator, Δt)
    @test top_value(state.meltwater_flux) == 0
    @test top_value(state.snow_water_equivalent) ≈ W⁺
    @test top_value(state.snow_liquid_fraction) == 0
    @test top_value(state.snow_temperature) < 0
end

@testset "Implicit snow heat conduction: thin pack stays bounded" begin
    for Δt in (3600.0, 3 * 3600.0, 86400.0)
        # a pack well below the conduction floor (half the uppermost soil cell), for 5 days
        land, integrator = snow_column(; W₀ = 1.0e-4, T_snow₀ = -5.0, T_soil₀ = -2.0, Δt)
        state = integrator.state
        T_air = cold_forcing.air_temperature
        temperatures = map(1:round(Int, 5 * 86400 / Δt)) do _
            timestep!(integrator, Δt)
            top_value(state.snow_temperature)
        end
        # with the explicit snow-top flux, the snow may cool below the skin temperature of tⁿ within a step, but
        # not below the air temperature (the skin of a cold pack radiates below it only by the longwave deficit)
        @test all(T -> T_air - 10 <= T <= 0, temperatures)
    end
end

@testset "Implicit snow heat conduction: energy conservation of the snow–soil column" begin
    # cold pack, and a thin pack at the melting point over warm soil
    for (W₀, T_snow₀, T_soil₀) in ((0.05, -10.0, -2.0), (0.002, 0.0, 5.0)), Δt in (3600.0, 3 * 3600.0)
        land, integrator = snow_column(; W₀, T_snow₀, T_soil₀, Δt)
        state = integrator.state
        ground_grid = ground_domain(land.grid)
        Δz = [Terrarium.Δzᵃᵃᶜ(1, 1, k, ground_grid) for k in 1:ground_grid.Nz]
        column_energy() = top_value(state.snow_energy) + sum(Array(interior(state.internal_energy))[1, 1, :] .* Δz)
        update_state!(integrator)
        # fluxes of the step at tⁿ: snow-free ground heat flux, snow-top flux of the surface energy balance
        # (explicit), and sublimation
        f = top_value(state.snow_cover_fraction)
        G = top_value(state.ground_heat_flux)
        Q_topⁿ = top_value(state.snow_surface_heat_flux)
        ρ_w = land.constants.material.density_water
        L_f = land.constants.thermodynamics.latent_heat_fusion
        Q_subl = ρ_w * L_f * top_value(state.sublimation)
        E₀ = column_energy()
        timestep!(integrator, Δt)
        # the column (no bottom heat flux, no water flow) changes by the fluxes of the surface energy balance and
        # the sublimation correction only, so that the skin energy balance holds with the stored fluxes
        @test top_value(state.snow_surface_heat_flux) == Q_topⁿ
        @test column_energy() - E₀ ≈ Δt * (Q_subl - (1 - f) * G - Q_topⁿ) rtol = 1.0e-8 atol = 1.0e-8 * abs(E₀)
    end
end

@testset "Implicit snow heat conduction: agreement with the explicit scheme at small steps" begin
    Δt_ref = 60.0
    nsteps = round(Int, 86400 / Δt_ref)
    _, implicit = snow_column(; W₀ = 0.02, Δt = Δt_ref)
    _, explicit = snow_column(; W₀ = 0.02, Δt = Δt_ref, timestepper = ForwardEuler(Float64; Δt = Δt_ref))
    for _ in 1:nsteps
        timestep!(implicit, Δt_ref)
        timestep!(explicit, Δt_ref)
    end
    T_ref = top_value(explicit.state.snow_temperature)
    @test top_value(implicit.state.snow_temperature) ≈ T_ref atol = 0.05
    # the error of the implicit step relative to the explicit reference decreases with the step size
    errors = map((3 * 3600.0, 3600.0, 900.0)) do Δt
        _, integrator = snow_column(; W₀ = 0.02, Δt)
        for _ in 1:round(Int, 86400 / Δt)
            timestep!(integrator, Δt)
        end
        abs(top_value(integrator.state.snow_temperature) - T_ref)
    end
    @test issorted(errors; rev = true)
end

@testset "Implicit snow heat conduction: Float32 kernel functions are type stable" begin
    land, integrator = snow_column(Float32; W₀ = 0.05f0, T_snow₀ = -10.0f0, T_soil₀ = -2.0f0, Δt = 3600.0f0)
    state = integrator.state
    update_state!(integrator)
    stages = snow_explicit_stages(state, 3600.0f0)
    fields = Terrarium.snow_conduction_fields(state, land.snow, land.soil)
    args = (land.snow, land.soil, land.constants)
    coefficients = @inferred Terrarium.compute_implicit_snow_heat_conduction_coefficients(1, 1, land.grid, fields, stages.snow_water_equivalent, args...)
    @test eltype(coefficients) == Float32
    out = (; diagonal = similar(state.snow_energy), rhs = similar(state.snow_energy))
    @inferred Terrarium.compute_implicit_snow_energy_coefficients!(out, 1, 1, land.grid, fields, stages.snow_energy, stages.snow_water_equivalent, args..., 3600.0f0)
    @test isfinite(top_value(out.diagonal)) && isfinite(top_value(out.rhs))
    @test (@allocated Terrarium.compute_implicit_snow_energy_coefficients!(out, 1, 1, land.grid, fields, stages.snow_energy, stages.snow_water_equivalent, args..., 3600.0f0)) == 0
end
