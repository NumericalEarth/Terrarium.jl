using Terrarium
using Test

using Enzyme
using Statistics

using Terrarium: BulkRichardsonAerodynamics, ConstantSurfaceRoughness, PrescribedAerodynamicResistance
using Terrarium: PiecewiseStabilityFunction, SquareRootUnstableFunction, LinearUnstableFunction
using Terrarium: NoStableCorrection, InverseLinearStableFunction, QuadraticCutoffStableFunction
using Terrarium: LouisUnstableFunction, LouisStableFunction

# Drag coefficient of `BulkRichardsonAerodynamics` as a function of scalar parameters, evaluated at the
# skin temperature in `state`
function bulk_drag_coefficient(b, fᵤ, fₛ, z₀ₘ, z₀ₕ, state, grid, atmosphere, constants, stable_type)
    NF = typeof(b)
    roughness = ConstantSurfaceRoughness(NF; momentum_roughness_length = z₀ₘ, heat_roughness_length = z₀ₕ)
    unstable = SquareRootUnstableFunction(NF; unstable_coefficient = b)
    stable = stable_function(stable_type, fₛ)
    stability_function = PiecewiseStabilityFunction(NF; unstable, stable)
    aerodynamics = BulkRichardsonAerodynamics(NF; surface_roughness = roughness, stability_function)
    return Terrarium.drag_coefficient(1, 1, grid, state, aerodynamics, constants, atmosphere)
end

# Drag coefficient of `BulkRichardsonAerodynamics` with the Louis et al. (1982) functions on both sides, as a
# function of their coefficients, the roughness length for momentum, and the floor on the exchange coefficient
function louis_drag_coefficient(b, c, d, z₀ₘ, Cₕ_min, state, grid, atmosphere, constants)
    NF = typeof(b)
    roughness = ConstantSurfaceRoughness(NF; momentum_roughness_length = z₀ₘ, heat_roughness_length = z₀ₘ / 10)
    unstable = LouisUnstableFunction(NF; b, c)
    stable = LouisStableFunction(NF; b, d)
    stability_function = PiecewiseStabilityFunction(NF; unstable, stable)
    aerodynamics = BulkRichardsonAerodynamics(NF; surface_roughness = roughness, stability_function, minimum_exchange_coefficient = Cₕ_min)
    return Terrarium.drag_coefficient(1, 1, grid, state, aerodynamics, constants, atmosphere)
end

stable_function(::Val{:none}, f) = NoStableCorrection(typeof(f))
stable_function(::Val{:inverse_linear}, f) = InverseLinearStableFunction(typeof(f); stable_factor = f)
stable_function(::Val{:quadratic_cutoff}, f) = QuadraticCutoffStableFunction(typeof(f); critical_richardson_number = f)

function bulk_drag_state(NF; air_temperature, skin_temperature, windspeed, saturated = false)
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(N = 10))
    atmosphere = PrescribedAtmosphere(NF)
    model = SurfaceEnergyModel(grid, atmosphere = atmosphere)
    state = StateVariables(model)
    set!(state.air_temperature, NF(air_temperature))
    set!(state.skin_temperature, NF(skin_temperature))
    set!(state.windspeed, NF(windspeed))
    if saturated
        # air at saturation, so that the virtual temperatures of the air and the saturated skin agree at equal
        # temperatures (`Ri` then vanishes up to rounding)
        q = state.specific_humidity[1, 1]
        for _ in 1:5
            q += Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmosphere, model.constants, NF(air_temperature))
            set!(state.specific_humidity, q)
        end
    end
    return grid, atmosphere, model.constants, state
end

@testset "Aerodynamics: adjoints of the bulk drag coefficient" begin
    NF = Float64
    # neutral (equal temperatures under saturated air, so that the virtual temperatures agree), stable, and unstable
    # conditions; the guarded square roots at exactly `Ri = 0` are tested below
    cases = (
        "neutral" => (5.0, 5.0),
        "stable" => (10.0, 0.0),
        "unstable" => (0.0, 10.0),
    )
    for (stable_type, fₛ) in ((:none, 5.0), (:inverse_linear, 5.0), (:quadratic_cutoff, 10.0)), (name, (Tₐ, Tₛ)) in cases
        @testset "$stable_type, $name" begin
            grid, atmosphere, constants, state = bulk_drag_state(
                NF; air_temperature = Tₐ, skin_temperature = Tₛ, windspeed = 2.0, saturated = name == "neutral",
            )
            dstate = make_zero(state)
            args = (b = 24.5, fᵤ = 2.0, fₛ = fₛ, z₀ₘ = 0.01, z₀ₕ = 0.001)
            derivs = Enzyme.autodiff(
                set_runtime_activity(Reverse),
                bulk_drag_coefficient,
                Active,
                Active(args.b), Active(args.fᵤ), Active(args.fₛ), Active(args.z₀ₘ), Active(args.z₀ₕ),
                Duplicated(state, dstate),
                Const(grid), Const(atmosphere), Const(constants), Const(Val(stable_type)),
            )[1]
            @test all(isfinite, derivs[[1, 4, 5]])
            dTₛ = dstate.skin_temperature[1, 1]
            @test isfinite(dTₛ)
            # the unstable enhancement increases with the roughness-dependent neutral coefficient
            @test derivs[4] != 0
            if name == "neutral"
                # the derivative with respect to the unstable coefficient vanishes at Ri = 0 (up to the rounding of Ri)
                @test abs(derivs[1]) < 1.0e-9
            elseif name == "unstable"
                @test derivs[1] > 0
            end
            # the sensitivity to the skin temperature is nonpositive for the stable side
            if name != "unstable"
                @test dTₛ >= 0
            end
        end
    end
end

@testset "Aerodynamics: adjoints of the Louis stability functions" begin
    NF = Float64
    # neutral (equal temperatures under saturated air), stable, and unstable conditions
    cases = (
        "neutral" => (5.0, 5.0),
        "stable" => (10.0, 0.0),
        "unstable" => (0.0, 10.0),
    )
    for (name, (Tₐ, Tₛ)) in cases
        @testset "$name" begin
            grid, atmosphere, constants, state = bulk_drag_state(
                NF; air_temperature = Tₐ, skin_temperature = Tₛ, windspeed = 2.0, saturated = name == "neutral",
            )
            dstate = make_zero(state)
            derivs = Enzyme.autodiff(
                set_runtime_activity(Reverse),
                louis_drag_coefficient,
                Active,
                Active(5.0), Active(5.0), Active(5.0), Active(0.01), Active(1.0e-5),
                Duplicated(state, dstate),
                Const(grid), Const(atmosphere), Const(constants),
            )[1]
            @test all(isfinite, derivs[1:5])
            @test isfinite(dstate.skin_temperature[1, 1])
            # the exchange coefficient is above the floor, so it does not depend on it
            @test derivs[5] == 0
            if name == "neutral"
                # the stability factor is one at Ri = 0, independent of its coefficients (up to the rounding of Ri)
                @test abs(derivs[1]) < 1.0e-9
                @test abs(derivs[2]) < 1.0e-9
                @test abs(derivs[3]) < 1.0e-9
            elseif name == "unstable"
                # a larger b enhances the exchange; d acts only on the stable side
                @test derivs[1] > 0
                @test derivs[3] == 0
            else
                # a larger b or d reduces the exchange; c acts only on the unstable side
                @test derivs[1] < 0
                @test derivs[3] < 0
                @test derivs[2] == 0
            end
        end
    end
end

@testset "Aerodynamics: adjoints of the unstable functions at exactly Ri = 0" begin
    # the square roots are guarded so that the adjoints are finite at `x = 0` (otherwise `∞ ⋅ 0` gives NaN)
    Cₕₙ, z, z₀ₘ, κ = 2.6e-3, 10.0, 0.01, 0.4
    sqrt_unstable = SquareRootUnstableFunction(Float64)
    louis_unstable = LouisUnstableFunction(Float64)
    dF_sqrt = Enzyme.autodiff(Reverse, x -> Terrarium.unstable_factor(sqrt_unstable, x, Cₕₙ), Active, Active(0.0))[1][1]
    dF_louis = Enzyme.autodiff(Reverse, x -> Terrarium.unstable_factor(louis_unstable, x, Cₕₙ, z, z₀ₘ, κ), Active, Active(0.0))[1][1]
    @test isfinite(dF_sqrt)
    @test isfinite(dF_louis)
    # Louis: Fᵤ = 1 - 3b x / (1 + C √(-x)) has the slope -3b at x = 0
    @test dF_louis ≈ -3 * louis_unstable.b
end

@testset "Aerodynamics: adjoints beyond the stable cutoff" begin
    # Ri > Ri_c: the exchange coefficient is zero; NaN adjoints here would be the numerical evidence
    # for a floor on the exchange coefficient
    NF = Float64
    grid, atmosphere, constants, state = bulk_drag_state(NF; air_temperature = 10.0, skin_temperature = 0.0, windspeed = 0.5)
    dstate = make_zero(state)
    derivs = Enzyme.autodiff(
        set_runtime_activity(Reverse),
        bulk_drag_coefficient,
        Active,
        Active(24.5), Active(2.0), Active(10.0), Active(0.01), Active(0.001),
        Duplicated(state, dstate),
        Const(grid), Const(atmosphere), Const(constants), Const(Val(:quadratic_cutoff)),
    )[1]
    @test all(isfinite, derivs[1:5])
    @test isfinite(dstate.skin_temperature[1, 1])
    # the exchange coefficient is at its floor, so it does not depend on the stability function or the roughness
    @test all(iszero, derivs[1:5])
end

# Land column with a prescribed resistance: gradient of the mean soil temperature after a step
function build_aerodynamics_land_model(arch, ::Type{NF}, aerodynamics) where {NF}
    grid = ColumnGrid(arch, NF, ExponentialSpacing(Δz_max = 1.0, N = 10))
    soil = SoilEnergyWaterCarbon(eltype(grid); hydrology = SoilHydrology(eltype(grid), NoFlow()))
    atmosphere = PrescribedAtmosphere(NF; aerodynamics)
    return LandModel(grid; soil, atmosphere, vegetation = nothing, snow = nothing)
end

function mean_soil_temperature_after_step!(integrator, Δt)
    timestep!(integrator, Δt)
    return mean(interior(integrator.state.temperature))
end

@testset "Aerodynamics: land model adjoint w.r.t. the prescribed resistance" begin
    NF = Float64
    model = build_aerodynamics_land_model(CPU(), NF, PrescribedAerodynamicResistance(NF))
    initializers = (
        temperature = (x, z) -> 5.0 - 0.02 * z,
        saturation_water_ice = (x, z) -> 0.5,
    )
    integrator = initialize(model; initializers)
    state = integrator.state
    set!(state.aerodynamic_resistance, 150.0)
    set!(state.air_temperature, 15.0)
    set!(state.surface_shortwave_down, 300.0)
    set!(state.surface_longwave_down, 300.0)
    set!(state.windspeed, 3.0)
    dintegrator = make_zero(integrator)
    Enzyme.autodiff(
        set_runtime_activity(Reverse),
        mean_soil_temperature_after_step!,
        Active,
        Duplicated(integrator, dintegrator),
        Const(600.0),
    )
    dr = Array(interior(dintegrator.state.aerodynamic_resistance))
    @test all(isfinite, dr)
    @test any(!iszero, dr)
end

@testset "Aerodynamics: land model adjoint with BulkRichardsonAerodynamics" begin
    NF = Float64
    model = build_aerodynamics_land_model(CPU(), NF, BulkRichardsonAerodynamics(NF; surface_roughness = Terrarium.PrescribedSurfaceRoughness(NF)))
    initializers = (
        temperature = (x, z) -> 5.0 - 0.02 * z,
        saturation_water_ice = (x, z) -> 0.5,
    )
    integrator = initialize(model; initializers)
    state = integrator.state
    set!(state.air_temperature, 15.0)
    set!(state.surface_shortwave_down, 300.0)
    set!(state.surface_longwave_down, 300.0)
    set!(state.windspeed, 3.0)
    dintegrator = make_zero(integrator)
    Enzyme.autodiff(
        set_runtime_activity(Reverse),
        mean_soil_temperature_after_step!,
        Active,
        Duplicated(integrator, dintegrator),
        Const(600.0),
    )
    for name in (:momentum_roughness_length, :heat_roughness_length)
        d = Array(interior(getproperty(dintegrator.state, name)))
        @test all(isfinite, d)
        @test any(!iszero, d)
    end
    @test all(isfinite, interior(dintegrator.state.internal_energy))
end
