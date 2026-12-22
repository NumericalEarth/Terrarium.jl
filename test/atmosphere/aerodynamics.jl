using Terrarium
using Test

using Terrarium: BulkRichardsonAerodynamics, PrescribedAerodynamicResistance, ConstantAerodynamics
using Terrarium: ConstantSurfaceRoughness, PrescribedSurfaceRoughness
using Terrarium: PiecewiseStabilityFunction, SquareRootUnstableFunction, LinearUnstableFunction
using Terrarium: NoStableCorrection, InverseLinearStableFunction, QuadraticCutoffStableFunction

"""
Build a single-column surface energy model with the given `aerodynamics` and set the atmospheric inputs.
Returns the state and the objects needed to call the kernel functions.
"""
function build_aerodynamics_test_state(
        ::Type{NF}, aerodynamics;
        air_temperature = NF(5),
        skin_temperature = NF(5),
        windspeed = NF(3),
        kwargs...
    ) where {NF}
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(N = 10))
    atmosphere = PrescribedAtmosphere(NF; aerodynamics, kwargs...)
    turbulent_fluxes = DiagnosedTurbulentFluxes(NF)
    seb = SurfaceEnergyBalance(NF; turbulent_fluxes)
    model = SurfaceEnergyModel(grid, surface_energy_balance = seb, atmosphere = atmosphere)
    state = StateVariables(model)
    set!(state.air_temperature, air_temperature)
    set!(state.skin_temperature, skin_temperature)
    set!(state.windspeed, windspeed)
    return (; grid, model, state, atmosphere, seb, constants = model.constants)
end

drag_coefficient_at(setup) = Terrarium.drag_coefficient(1, 1, setup.grid, setup.state, setup.atmosphere.aerodynamics, setup.constants, setup.atmosphere)
resistance_at(setup) = Terrarium.aerodynamic_resistance(1, 1, setup.grid, setup.state, setup.constants, setup.atmosphere)
richardson_at(setup) = Terrarium.compute_bulk_richardson_number(1, 1, setup.grid, setup.state, setup.atmosphere.aerodynamics, setup.constants, setup.atmosphere)
# bulk Richardson number g zₘ (θ_va − θ_vs) / (θ_va Vₐ²) with the virtual temperatures T (1 + ε q) written out by hand,
# for a saturated surface at the skin temperature `Tₛ` (°C)
function virtual_richardson(grid, fields, atmosphere, constants, Tₛ)
    c = constants.thermodynamics
    g = constants.universal.gravitational_acceleration
    ε = c.gas_constant_water_vapor / c.gas_constant_dry_air - 1
    (; zₘ) = Terrarium.compute_roughness_lengths(1, 1, grid, fields, atmosphere.aerodynamics.surface_roughness, atmosphere.altitude)
    Tₐ = Terrarium.air_temperature(1, 1, grid, fields, atmosphere)
    qₐ = Terrarium.specific_humidity(1, 1, grid, fields, atmosphere)
    qₛ = qₐ + Terrarium.compute_specific_humidity_difference(1, 1, grid, fields, atmosphere, constants, Tₛ)
    θ_va = Terrarium.celsius_to_kelvin(c, Tₐ) * (1 + ε * qₐ)
    θ_vs = Terrarium.celsius_to_kelvin(c, Tₛ) * (1 + ε * qₛ)
    Vₐ = Terrarium.windspeed(1, 1, grid, fields, atmosphere)
    return g * zₘ * (θ_va - θ_vs) / (θ_va * Vₐ^2)
end

sensible_heat_flux_at(setup) = Terrarium.compute_sensible_heat_flux(
    1, 1, setup.grid, setup.state, setup.seb.turbulent_fluxes, setup.seb.skin_temperature, setup.constants, setup.atmosphere,
)

@testset "ConstantAerodynamics: dispatch" begin
    setup = build_aerodynamics_test_state(Float64, ConstantAerodynamics(Cₕ = 2.0e-3); windspeed = 4.0)
    @test drag_coefficient_at(setup) == 2.0e-3
    @test resistance_at(setup) ≈ 1 / (2.0e-3 * 4.0)
    @test Terrarium.reference_height(setup.atmosphere) == setup.atmosphere.altitude
end

@testset "PrescribedAerodynamicResistance" begin
    NF = Float64
    aerodynamics = PrescribedAerodynamicResistance(NF)
    setup = build_aerodynamics_test_state(NF, aerodynamics; windspeed = 4.0)
    (; grid, state, atmosphere, constants, seb) = setup
    @test hasproperty(state.inputs, :aerodynamic_resistance)
    @test :aerodynamic_resistance ∈ map(Terrarium.varname, Terrarium.variables(atmosphere))

    @testset "returns the input" begin
        set!(state.aerodynamic_resistance, 200.0)
        @test resistance_at(setup) == 200.0
        # the implied drag coefficient times the wind speed is the conductance
        @test drag_coefficient_at(setup) * 4.0 ≈ 1 / 200.0
        # the skin temperature has no influence
        set!(state.skin_temperature, -20.0)
        @test resistance_at(setup) == 200.0
    end

    @testset "used by all consumers of the resistance" begin
        set!(state.aerodynamic_resistance, 200.0)
        set!(state.skin_temperature, 10.0)
        @test Terrarium.compute_sublimation_conductance(1, 1, grid, state, constants, atmosphere) ≈ 1 / 200.0
        tur = seb.turbulent_fluxes
        skinT = seb.skin_temperature
        ρₐ = Terrarium.air_density(1, 1, grid, state, atmosphere, constants)
        cₐ = Terrarium.specific_heat_capacity_moist_air(constants.thermodynamics, state.specific_humidity[1, 1])
        Tₐ = state.air_temperature[1, 1]
        @test sensible_heat_flux_at(setup) ≈ ρₐ * cₐ * (10.0 - Tₐ) / 200.0
        Tₛ = state.skin_temperature[1, 1]
        Δq = Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmosphere, constants, Tₛ)
        L_lv = constants.thermodynamics.latent_heat_vaporization
        @test Terrarium.compute_latent_heat_flux(1, 1, grid, state, tur, skinT, constants, atmosphere) ≈ L_lv * ρₐ * Δq / 200.0
    end

    @testset "matches ConstantAerodynamics" begin
        # with the default input and the default wind speed input, without setting anything
        default_setup = build_aerodynamics_test_state(NF, aerodynamics; windspeed = 0.1)
        constant_setup = build_aerodynamics_test_state(NF, ConstantAerodynamics(NF); windspeed = 0.1)
        @test resistance_at(default_setup) ≈ resistance_at(constant_setup)
        @test sensible_heat_flux_at(default_setup) ≈ sensible_heat_flux_at(constant_setup)
        # with the resistance set from a ConstantAerodynamics configuration at another wind speed
        constant_setup = build_aerodynamics_test_state(NF, ConstantAerodynamics(NF); windspeed = 6.0, skin_temperature = 12.0)
        prescribed_setup = build_aerodynamics_test_state(NF, aerodynamics; windspeed = 6.0, skin_temperature = 12.0)
        set!(prescribed_setup.state.aerodynamic_resistance, resistance_at(constant_setup))
        @test resistance_at(prescribed_setup) ≈ resistance_at(constant_setup)
        @test sensible_heat_flux_at(prescribed_setup) ≈ sensible_heat_flux_at(constant_setup)
    end
end

@testset "BulkRichardsonAerodynamics: defaults and variables" begin
    NF = Float64
    aerodynamics = BulkRichardsonAerodynamics(NF)
    @test aerodynamics.surface_roughness isa ConstantSurfaceRoughness
    @test aerodynamics.stability_function isa PiecewiseStabilityFunction
    @test aerodynamics.stability_function.unstable isa SquareRootUnstableFunction
    @test aerodynamics.stability_function.stable isa NoStableCorrection
    @test isempty(Terrarium.variables(aerodynamics))
    prescribed = BulkRichardsonAerodynamics(NF; surface_roughness = PrescribedSurfaceRoughness(NF))
    @test map(Terrarium.varname, Terrarium.variables(prescribed)) == (:momentum_roughness_length, :heat_roughness_length)
    # the inverse-linear form defaults to f_s = 1
    # default f_s = 11.5 of BATS
    @test InverseLinearStableFunction(NF).stable_factor == 11.5
    @test InverseLinearStableFunction(NF; stable_factor = 2).stable_factor == 2
    # the new types are isbits so that they can be passed to GPU kernels
    for aero in (
            aerodynamics,
            BulkRichardsonAerodynamics(
                NF;
                stability_function = PiecewiseStabilityFunction(NF; unstable = LinearUnstableFunction(NF), stable = QuadraticCutoffStableFunction(NF)),
            ),
            prescribed,
            PrescribedAerodynamicResistance(NF),
        )
        @test isbitstype(typeof(aero))
    end
end

@testset "BulkRichardsonAerodynamics: neutral limit and Richardson number" begin
    for NF in (Float32, Float64)
        aerodynamics = BulkRichardsonAerodynamics(NF)
        setup = build_aerodynamics_test_state(NF, aerodynamics; air_temperature = NF(5), skin_temperature = NF(5), windspeed = NF(3))
        (; grid, state, atmosphere, constants) = setup
        z_ref = atmosphere.altitude
        Cₕₙ = Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, aerodynamics.surface_roughness, constants, z_ref)
        # at equal skin and air temperatures under unsaturated air, the saturated surface is lighter: Ri < 0
        @test richardson_at(setup) < 0
        @test richardson_at(setup) ≈ virtual_richardson(grid, state, atmosphere, constants, NF(5)) rtol = 100 * eps(NF)
        # under saturated air the virtual temperatures are equal: neutral, Cₕ = Cₕₙ
        q_sat = state.specific_humidity[1, 1]
        for _ in 1:5
            q_sat += Terrarium.compute_specific_humidity_difference(1, 1, grid, state, atmosphere, constants, NF(5))
            set!(state.specific_humidity, q_sat)
        end
        @test abs(richardson_at(setup)) < sqrt(eps(NF))
        # the square root of the default unstable function amplifies the residual |Ri| (infinite slope at Ri = 0)
        @test drag_coefficient_at(setup) ≈ Cₕₙ rtol = 1.0e-4
        @test resistance_at(setup) ≈ 1 / (Cₕₙ * 3) rtol = 1.0e-4
        # stable and unstable sides against the closed form with virtual temperatures
        set!(state.specific_humidity, NF(1.0e-3))
        set!(state.skin_temperature, NF(-5))
        @test richardson_at(setup) ≈ virtual_richardson(grid, state, atmosphere, constants, NF(-5)) rtol = 100 * eps(NF)
        @test richardson_at(setup) > 0
        set!(state.skin_temperature, NF(15))
        @test richardson_at(setup) ≈ virtual_richardson(grid, state, atmosphere, constants, NF(15)) rtol = 100 * eps(NF)
        @test richardson_at(setup) < 0
        @test eltype(drag_coefficient_at(setup)) == NF
    end
end

@testset "Stability functions" begin
    NF = Float64
    sqrt_unstable = SquareRootUnstableFunction(NF)
    lin_unstable = LinearUnstableFunction(NF)
    nostable = NoStableCorrection(NF)
    inv_stable = InverseLinearStableFunction(NF; stable_factor = 3)
    quad_stable = QuadraticCutoffStableFunction(NF)
    louis_unstable = LouisUnstableFunction(NF)
    louis_stable = LouisStableFunction(NF)
    Cₕₙ = 3.0e-3
    # reference height, roughness length for momentum, and von Kármán constant of the Louis unstable form
    z, z₀ₘ, κ = 10.0, 0.01, 0.4

    @testset "neutral and stable side" begin
        for unstable in (sqrt_unstable, lin_unstable, louis_unstable)
            @test Terrarium.unstable_factor(unstable, 0.0, Cₕₙ, z, z₀ₘ, κ) == 1
        end
        for stable in (nostable, inv_stable, quad_stable, louis_stable)
            @test Terrarium.stable_factor(stable, 0.0) == 1
        end
        # no stable correction: factor of one for any Ri > 0
        @test all(==(1), Terrarium.stable_factor.(Ref(nostable), 0.0:0.5:50.0))
    end

    @testset "example values" begin
        # regularized square root, Fᵤ = 1 + b (√(Cₕₙ |Ri| + ε²) - ε)
        ε = sqrt_unstable.regularization
        @test ε == 1.0e-4
        @test Terrarium.unstable_factor(sqrt_unstable, -1.0, Cₕₙ) ≈ 1 + 24.5 * (sqrt(Cₕₙ + ε^2) - ε) atol = 1.0e-12
        # at most about 0.2 % below the unregularized form of PALADYN Eq. (28)
        for Ri in (-1.0e-3, -1.0e-2, -1.0e-1, -1.0)
            F_reg = Terrarium.unstable_factor(sqrt_unstable, Ri, Cₕₙ)
            F_paladyn = 1 + 24.5 * sqrt(-Cₕₙ * Ri)
            @test F_paladyn * (1 - 3.0e-3) < F_reg < F_paladyn
        end
        # finite slope b Cₕₙ / (2ε) at Ri = 0 (one-sided finite difference)
        h = 1.0e-12
        slope = (Terrarium.unstable_factor(sqrt_unstable, -h, Cₕₙ) - 1) / h
        @test slope ≈ 24.5 * Cₕₙ / (2ε) rtol = 1.0e-3
        @test_throws ArgumentError SquareRootUnstableFunction(Float64; regularization = 0.0)
        @test Terrarium.unstable_factor(sqrt_unstable, -1.0, Cₕₙ) ≈ 2.3 atol = 0.1
        @test Terrarium.unstable_factor(lin_unstable, -1.0, Cₕₙ) ≈ 21
        @test Terrarium.unstable_factor(sqrt_unstable, -10.0, Cₕₙ) ≈ 5.2 atol = 0.1
        @test Terrarium.unstable_factor(lin_unstable, -10.0, Cₕₙ) ≈ 201
        # the default f_u = 20 at z_ref = 10 m reproduces CLIMBER-X's f_u = 2 at 100 m (same product f_u z_ref)
        @test lin_unstable.unstable_factor * 10 == 2 * 100
        @test Terrarium.stable_factor(inv_stable, 2.0) ≈ 1 / 7
        # default Ri_c = 1 of Frierson et al. (2006)
        @test quad_stable.critical_richardson_number == 1
        @test Terrarium.stable_factor(quad_stable, 0.5) ≈ 0.25
        @test Terrarium.stable_factor(quad_stable, 1.0) == 0
        @test Terrarium.stable_factor(quad_stable, 2.5) == 0
        # Louis et al. (1982), Eqs. (111) and (113) of Beljaars (1992) with b = c = d = 5, evaluated by hand:
        # C = 3bc κ² √(1 + z/z₀ₘ) / ln(1 + z/z₀ₘ)² = 7.9542 for z = 10 m, z₀ₘ = 0.01 m, κ = 0.4
        @test Terrarium.unstable_factor(louis_unstable, -1.0, Cₕₙ, z, z₀ₘ, κ) ≈ 2.675183916331304 rtol = 1.0e-12
        @test Terrarium.stable_factor(louis_stable, 1.0) ≈ 0.02649543820737411 rtol = 1.0e-12
        # the long tail never vanishes, unlike the quadratic cutoff
        @test Terrarium.stable_factor(louis_stable, 1.0e3) > 0
    end

    @testset "monotonic in Ri over both signs" begin
        Ri_range = -20.0:0.25:30.0
        for unstable in (sqrt_unstable, lin_unstable, louis_unstable), stable in (nostable, inv_stable, quad_stable, louis_stable)
            F = map(Ri_range) do Ri
                Fᵤ = Terrarium.unstable_factor(unstable, min(Ri, 0.0), Cₕₙ, z, z₀ₘ, κ)
                Fₛ = Terrarium.stable_factor(stable, max(Ri, 0.0))
                Fᵤ * Fₛ
            end
            stability_function = PiecewiseStabilityFunction(Float64; unstable, stable)
            @test map(Ri -> Terrarium.stability_factor(stability_function, Ri, Cₕₙ, z, z₀ₘ, κ), Ri_range) == F
            @test all(isfinite, F)
            @test all(diff(F) .<= 0)
            @test all(>=(0), F)
        end
    end
end

@testset "BulkRichardsonAerodynamics: finiteness and positivity" begin
    for NF in (Float32, Float64), unstable in (SquareRootUnstableFunction(NF), LinearUnstableFunction(NF), LouisUnstableFunction(NF))
        for stable in (NoStableCorrection(NF), InverseLinearStableFunction(NF; stable_factor = NF(5)), QuadraticCutoffStableFunction(NF), LouisStableFunction(NF))
            aerodynamics = BulkRichardsonAerodynamics(NF; stability_function = PiecewiseStabilityFunction(NF; unstable, stable))
            for ΔT in (NF(-60), NF(60))
                setup = build_aerodynamics_test_state(
                    NF, aerodynamics;
                    air_temperature = NF(0), skin_temperature = ΔT, windspeed = NF(0), # wind at the floor
                )
                Ri = richardson_at(setup)
                Cₕ = drag_coefficient_at(setup)
                rₐ = resistance_at(setup)
                @test isfinite(Ri)
                @test isfinite(Cₕ) && Cₕ >= aerodynamics.minimum_exchange_coefficient
                # the floor on the exchange coefficient keeps the resistance finite, also beyond the quadratic cutoff
                @test isfinite(rₐ) && rₐ > 0
            end
        end
    end
end

@testset "InverseLinearStableFunction: saturation of the sensible heat flux" begin
    NF = Float64
    fₛ = 3.0
    # without the floor on the exchange coefficient, which the largest temperature differences would reach
    aerodynamics = BulkRichardsonAerodynamics(
        NF;
        stability_function = PiecewiseStabilityFunction(NF; stable = InverseLinearStableFunction(NF; stable_factor = fₛ)),
        minimum_exchange_coefficient = 0,
    )
    Vₐ = 2.0
    Tₐ = 5.0
    ΔTs = [1.0, 5.0, 20.0, 100.0, 1.0e3, 1.0e4, 1.0e5]
    Hs = map(ΔTs) do ΔT
        setup = build_aerodynamics_test_state(NF, aerodynamics; air_temperature = Tₐ, skin_temperature = Tₐ - ΔT, windspeed = Vₐ)
        sensible_heat_flux_at(setup)
    end
    # the flux is directed downward (negative) and its magnitude increases monotonically with Tₐ - Tₛ
    @test all(<(0), Hs)
    @test all(diff(abs.(Hs)) .> 0)
    # saturation value: |H| → ρₐ cₐ Cₕₙ θ_va Vₐ³ / (fₛ g z_ref)
    setup = build_aerodynamics_test_state(NF, aerodynamics; air_temperature = Tₐ, skin_temperature = Tₐ, windspeed = Vₐ)
    (; grid, state, atmosphere, constants) = setup
    ρₐ = Terrarium.air_density(1, 1, grid, state, atmosphere, constants)
    cₐ = Terrarium.specific_heat_capacity_moist_air(constants.thermodynamics, state.specific_humidity[1, 1])
    # the neutral coefficient itself: at equal temperatures under unsaturated air, Ri < 0 and Cₕ > Cₕₙ
    Cₕₙ = Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, aerodynamics.surface_roughness, constants, atmosphere.altitude)
    # with the virtual temperature of the air θ_va = Tₐᴷ (1 + ε qₐ) in the denominator of Ri
    c = constants.thermodynamics
    ε = c.gas_constant_water_vapor / c.gas_constant_dry_air - 1
    θ_va = Terrarium.celsius_to_kelvin(c, Tₐ) * (1 + ε * state.specific_humidity[1, 1])
    g = constants.universal.gravitational_acceleration
    H_sat = ρₐ * cₐ * Cₕₙ * θ_va * Vₐ^3 / (fₛ * g * atmosphere.altitude)
    @test abs(Hs[end]) ≈ H_sat rtol = 1.0e-3
    @test abs(Hs[end]) < H_sat
end

@testset "QuadraticCutoffStableFunction: beyond the cutoff" begin
    NF = Float64
    stability_function = PiecewiseStabilityFunction(NF; stable = QuadraticCutoffStableFunction(NF))
    kwargs = (air_temperature = 10.0, skin_temperature = 0.0, windspeed = 0.5)
    # with the default floor, the exchange coefficient drops to its minimum and the flux stays finite and downward
    aerodynamics = BulkRichardsonAerodynamics(NF; stability_function)
    setup = build_aerodynamics_test_state(NF, aerodynamics; kwargs...)
    @test richardson_at(setup) > stability_function.stable.critical_richardson_number
    @test drag_coefficient_at(setup) == aerodynamics.minimum_exchange_coefficient == 1.0e-5
    @test isfinite(resistance_at(setup))
    @test sensible_heat_flux_at(setup) < 0
    (; grid, state, atmosphere, constants, seb) = setup
    LE = Terrarium.compute_latent_heat_flux(1, 1, grid, state, seb.turbulent_fluxes, seb.skin_temperature, constants, atmosphere)
    @test isfinite(LE)
    # without the floor, the surface decouples
    setup = build_aerodynamics_test_state(NF, BulkRichardsonAerodynamics(NF; stability_function, minimum_exchange_coefficient = 0); kwargs...)
    @test drag_coefficient_at(setup) == 0
    @test isinf(resistance_at(setup))
    @test sensible_heat_flux_at(setup) == 0
end

@testset "BulkRichardsonAerodynamics: floor on the exchange coefficient" begin
    NF = Float64
    # the floor does not change the exchange coefficient where it is above it
    kwargs = (air_temperature = 0.0, skin_temperature = 5.0, windspeed = 3.0)
    Cₕ = drag_coefficient_at(build_aerodynamics_test_state(NF, BulkRichardsonAerodynamics(NF); kwargs...))
    Cₕ_nofloor = drag_coefficient_at(build_aerodynamics_test_state(NF, BulkRichardsonAerodynamics(NF; minimum_exchange_coefficient = 0); kwargs...))
    @test Cₕ == Cₕ_nofloor
    @test Cₕ > 1.0e-5
    # a larger floor bounds a strongly stable exchange coefficient from below
    stability_function = PiecewiseStabilityFunction(NF; stable = LouisStableFunction(NF))
    stable_kwargs = (air_temperature = 10.0, skin_temperature = 0.0, windspeed = 0.5)
    Cₕ_louis = drag_coefficient_at(build_aerodynamics_test_state(NF, BulkRichardsonAerodynamics(NF; stability_function, minimum_exchange_coefficient = 0); stable_kwargs...))
    @test 0 < Cₕ_louis < 1.0e-4
    @test drag_coefficient_at(build_aerodynamics_test_state(NF, BulkRichardsonAerodynamics(NF; stability_function, minimum_exchange_coefficient = 1.0e-4); stable_kwargs...)) == 1.0e-4
end

@testset "LouisUnstableFunction: free-convection limit" begin
    NF = Float64
    # under strong instability, Cₕ V approaches a value independent of the wind speed V for the Louis form, but
    # grows as 1/V for the linear form
    exchange(unstable, V) = V * drag_coefficient_at(
        build_aerodynamics_test_state(
            NF, BulkRichardsonAerodynamics(NF; stability_function = PiecewiseStabilityFunction(NF; unstable));
            air_temperature = 0.0, skin_temperature = 10.0, windspeed = V,
        )
    )
    louis = LouisUnstableFunction(NF)
    linear = LinearUnstableFunction(NF)
    @test exchange(louis, 0.2) / exchange(louis, 0.4) ≈ 1 rtol = 0.1
    @test exchange(linear, 0.2) / exchange(linear, 0.4) ≈ 2 rtol = 0.1
end

@testset "BulkRichardsonAerodynamics: stable stratification reduces the flux" begin
    NF = Float64
    kwargs = (air_temperature = 10.0, skin_temperature = 0.0, windspeed = 1.0)
    H_default = sensible_heat_flux_at(build_aerodynamics_test_state(NF, BulkRichardsonAerodynamics(NF); kwargs...))
    H_inv = sensible_heat_flux_at(
        build_aerodynamics_test_state(NF, BulkRichardsonAerodynamics(NF; stability_function = PiecewiseStabilityFunction(NF; stable = InverseLinearStableFunction(NF; stable_factor = 5.0))); kwargs...)
    )
    H_quad = sensible_heat_flux_at(build_aerodynamics_test_state(NF, BulkRichardsonAerodynamics(NF; stability_function = PiecewiseStabilityFunction(NF; stable = QuadraticCutoffStableFunction(NF))); kwargs...))
    @test H_default < 0
    @test abs(H_inv) < abs(H_default)
    @test abs(H_quad) < abs(H_default)
end

@testset "BulkRichardsonAerodynamics: surface tiles" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 20))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    snow = SingleLayerSnow(NF)
    aerodynamics = BulkRichardsonAerodynamics(NF)
    atmosphere = PrescribedAtmosphere(NF; aerodynamics)
    model = LandModel(grid; soil, snow, atmosphere, vegetation = nothing)
    initializers = (
        temperature = (x, z) -> 1.0 - 0.02 * z,
        saturation_water_ice = (x, z) -> 0.5,
        snow_water_equivalent = 0.05,
        snow_temperature = -3.0,
    )
    integrator = initialize(model; initializers)
    state = integrator.state
    set!(state.surface_shortwave_down, 300.0)
    set!(state.surface_longwave_down, 250.0)
    set!(state.air_temperature, 2.0)
    set!(state.windspeed, 3.0)
    timestep!(integrator, 600.0)
    compute_auxiliary!(state, model)
    compute_boundary_conditions!(state, model)

    seb = model.surface_energy_balance
    constants = model.constants
    f = state.snow_cover_fraction[1, 1, 1]
    @test 0 < f < 1
    fields_sf = get_fields(state, SnowFree(), seb, atmosphere, model.surface_hydrology, snow)
    fields_sn = get_fields(state, SnowCovered(), seb, atmosphere, model.surface_hydrology, snow)
    Tₛ_sf = state.snow_free.skin_temperature[1, 1]
    Tₛ_sn = state.snow.skin_temperature[1, 1]
    @test Tₛ_sf != Tₛ_sn

    # each tile evaluates the stability at its own skin temperature
    Ri_sf = Terrarium.compute_bulk_richardson_number(1, 1, grid, fields_sf, aerodynamics, constants, atmosphere)
    Ri_sn = Terrarium.compute_bulk_richardson_number(1, 1, grid, fields_sn, aerodynamics, constants, atmosphere)
    @test Ri_sf ≈ virtual_richardson(grid, fields_sf, atmosphere, constants, Tₛ_sf)
    @test Ri_sn ≈ virtual_richardson(grid, fields_sn, atmosphere, constants, Tₛ_sn)
    @test Ri_sf != Ri_sn

    # energy closure of the aggregation is unchanged: the grid-cell fluxes are the area-weighted tile means
    @test state.sensible_heat_flux[1, 1] ≈ (1 - f) * state.snow_free.sensible_heat_flux[1, 1] + f * state.snow.sensible_heat_flux[1, 1]
    @test state.latent_heat_flux[1, 1] ≈ (1 - f) * state.snow_free.latent_heat_flux[1, 1] + f * state.snow.latent_heat_flux[1, 1]
    @test all(isfinite, (Tₛ_sf, Tₛ_sn, Ri_sf, Ri_sn))
end

@testset "LandModel with PrescribedAerodynamicResistance" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 20))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, RichardsEq()))
    snow = SingleLayerSnow(NF)
    atmosphere = PrescribedAtmosphere(NF; aerodynamics = PrescribedAerodynamicResistance(NF))
    model = LandModel(grid; soil, snow, atmosphere, vegetation = nothing)
    initializers = (
        temperature = (x, z) -> 1.0 - 0.02 * z,
        saturation_water_ice = (x, z) -> 0.5,
        snow_water_equivalent = 0.05,
        snow_temperature = -3.0,
    )
    integrator = initialize(model; initializers)
    state = integrator.state
    set!(state.aerodynamic_resistance, 150.0)
    set!(state.surface_shortwave_down, 300.0)
    set!(state.surface_longwave_down, 250.0)
    set!(state.air_temperature, 2.0)
    set!(state.windspeed, 3.0)
    timestep!(integrator, 600.0)
    compute_auxiliary!(state, model)
    # the sublimation conductance of the snow tile and the ground evaporation conductance use the prescribed resistance
    constants = model.constants
    evtr = Terrarium.get_evapotranspiration(model.surface_hydrology)
    g_subl = Terrarium.compute_sublimation_conductance(1, 1, grid, state, constants, atmosphere)
    g_gnd = Terrarium.compute_evapotranspiration_conductances(1, 1, grid, state, evtr, constants, atmosphere)
    β = state.ground_evaporation_resistance_factor[1, 1]
    @test g_subl ≈ 1 / 150.0
    @test 0 < β <= 1
    @test g_gnd ≈ β / 150.0
    @test isfinite(state.sensible_heat_flux[1, 1])
end
