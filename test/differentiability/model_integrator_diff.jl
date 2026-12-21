using Terrarium
using Test

using Enzyme
using Statistics

# Reverse-mode gradient with respect to the full parameter vector of a model, where the model is
# rebuilt from the parameter vector inside the differentiated function and the integrator is then
# re-initialized with `initialize!` before stepping. This is the pattern used by the parameter
# sensitivity section of `examples/autodiff/differentiating_terrarium.jl`, and it exercises
# `initialize!(::ModelIntegrator)` (including `reset_inputs!`) on the differentiated path.
#
# The test runs in `Float32` on purpose: a type-unstable traversal of the variable tuple in
# `reset_inputs!` makes Enzyme silently drop the derivative of a `Float32` input default (the
# `Float64` case happens to survive), so the adjoint of the initializer's `T₀`, which enters the state
# only as the default of the `initial_surface_temperature` input, is checked against a finite difference.

function build_parameter_gradient_integrator()
    NF = Float32
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(N = 10))
    initializer = SoilInitializer(NF; energy = QuasiThermalSteadyState(NF; T₀ = NF(-1.0)))
    soil = SoilEnergyWaterCarbon(eltype(grid); hydrology = SoilHydrology(eltype(grid), NoFlow()))
    model = SoilModel(grid; soil, timestepper = ForwardEuler(eltype(grid)), initializer)
    bcs = PrescribedSurfaceTemperature(:T_ub, NF(1.0))
    return initialize(model, boundary_conditions = bcs)
end

function mean_temperature_reconstructed(θ, integrator, steps)
    perturbed_model = Terrarium.ParameterEditing.reconstruct(integrator.model, θ)
    perturbed = ModelIntegrator(
        integrator.clock,
        perturbed_model,
        integrator.inputs,
        integrator.state,
        integrator.initializers,
    )
    Terrarium.initialize!(perturbed)
    run!(perturbed; steps)
    return mean(interior(perturbed.state.temperature))
end

function central_difference_parameter(θ, i, integrator, steps; relative_step = 1.0f-2)
    h = relative_step * abs(θ[i])
    θ₊ = copy(θ)
    θ₊[i] += h
    θ₋ = copy(θ)
    θ₋[i] -= h
    return (mean_temperature_reconstructed(θ₊, integrator, steps) - mean_temperature_reconstructed(θ₋, integrator, steps)) / (2h)
end

@testset "Model integrator: initialize! and run! adjoint w.r.t. model parameters" begin
    steps = 5
    integrator = build_parameter_gradient_integrator()
    θ = vec(Terrarium.parameters(integrator.model))
    dθ = make_zero(θ)
    dintegrator = make_zero(integrator)
    Enzyme.autodiff(
        set_runtime_activity(Reverse),
        mean_temperature_reconstructed,
        Active,
        Duplicated(θ, dθ),
        Duplicated(integrator, dintegrator),
        Const(steps),
    )
    @test all(isfinite, dθ)
    labels = Terrarium.ParameterEditing.labels(θ)
    # the quartz thermal conductivity enters the kernels directly
    i_quartz = findfirst(endswith("conductivities.quartz"), labels)
    @test !isnothing(i_quartz)
    @test !iszero(dθ[i_quartz])
    @test dθ[i_quartz] ≈ central_difference_parameter(θ, i_quartz, integrator, steps) rtol = 1.0e-2
    # the initial surface temperature enters the state only as an input default via `reset_inputs!`
    i_T₀ = findfirst(endswith("energy.T₀"), labels)
    @test !isnothing(i_T₀)
    @test !iszero(dθ[i_T₀])
    @test dθ[i_T₀] ≈ central_difference_parameter(θ, i_T₀, integrator, steps) rtol = 1.0e-2
end
