using Terrarium
using Test

using Enzyme, FiniteDifferences
using FreezeCurves
using Statistics


function build_soil_energy_model(arch, ::Type{NF}) where {NF}
    grid = ColumnGrid(arch, Float64, ExponentialSpacing(N = 10))
    # initial conditions
    initializer = SoilInitializer(eltype(grid))
    soil = SoilEnergyWaterCarbon(eltype(grid); hydrology = SoilHydrology(eltype(grid), NoFlow()))
    model = SoilModel(grid; soil, initializer)
    return model
end

function mean_soil_temperature_step!(integrator, Δt)

    timestep!(integrator, Δt)
    return mean(interior(integrator.state.temperature))
end

@testset "Soil energy: FreeWater freeze-thaw" begin
    # test liquid_water_fraction
    U = -1.0e7
    sat = 1.0
    por = 0.5
    Lθ = 3.34e8 * sat * por
    lwc_grad, = Enzyme.autodiff(Reverse, Terrarium.liquid_water_fraction, Active, Const(FreeWater()), Active(U), Const(Lθ))
    @test lwc_grad[2] ≈ 1 / Lθ
    ## check case where Lθ is zero
    Lθ = 0.0
    lwc_grad, = Enzyme.autodiff(Reverse, Terrarium.liquid_water_fraction, Active, Const(FreeWater()), Active(U), Const(Lθ))
    @test iszero(lwc_grad[2])

    # test energy_to_temperature
    ## case 1: frozen
    sat = 1.0
    por = 0.5
    Lθ = 3.34e8 * sat * por
    U = Lθ - 1.0e7
    C = 2.0e5
    inv_energy_grad, = Enzyme.autodiff(Reverse, Terrarium.energy_to_temperature, Active, Const(FreeWater()), Active(U), Const(Lθ), Const(C))
    @test inv_energy_grad[2] ≈ 1 / C
    ## case 2: phase change
    sat = 1.0
    por = 0.5
    Lθ = 3.34e8 * sat * por
    U = -Lθ / 2
    C = 2.0e5
    inv_energy_grad, = Enzyme.autodiff(Reverse, Terrarium.energy_to_temperature, Active, Const(FreeWater()), Active(U), Const(Lθ), Const(C))
    @test iszero(inv_energy_grad[2])
    ## case 3: thawed
    sat = 1.0
    por = 0.5
    Lθ = 3.34e8 * sat * por
    U = Lθ / 2
    C = 2.0e5
    inv_energy_grad, = Enzyme.autodiff(Reverse, Terrarium.energy_to_temperature, Active, Const(FreeWater()), Active(U), Const(Lθ), Const(C))
    @test inv_energy_grad[2] ≈ 1 / C
end

@testset "Soil energy model: timestep!" begin
    model = build_soil_energy_model(CPU(), Float64)
    integrator = initialize(model)
    dintegrator = make_zero(integrator)
    Δt = get_timestepper(integrator.model).Δt
    @time Enzyme.autodiff(set_runtime_activity(Reverse), mean_soil_temperature_step!, Active, Duplicated(integrator, dintegrator), Const(Δt))
    @test all(isfinite.(dintegrator.state.temperature))
end

# Mean soil temperature after one step taken from the internal energy held by `integrator`. The closure is
# applied first so that the temperature at tⁿ is a function of the (perturbed) internal energy.
function mean_soil_temperature_closure_step!(integrator, Δt)
    Terrarium.closure!(integrator.state, integrator.model)
    timestep!(integrator, Δt)
    return mean(interior(integrator.state.temperature))
end

@testset "Soil energy model: value boundary conditions under IMEX (iterations = $iterations)" for iterations in (1, 2)
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(N = 10))
    soil = SoilEnergyWaterCarbon(NF; hydrology = SoilHydrology(NF, NoFlow()))
    timestepper = IMEX(ForwardEuler(NF), BackwardEuler(NF; solver = Picard(NF; iterations)))
    model = SoilModel(grid; soil, initializer = SoilInitializer(NF), timestepper)
    # surface and bottom temperatures enter the boundary rows of the implicit heat operator; the column stays
    # thawed, so that the finite differences do not cross the phase change
    boundary_conditions = Terrarium.merge_boundary_conditions(PrescribedSurfaceTemperature(:T_ub, NF(1)), PrescribedBottomTemperature(:T_lb, NF(4)))
    initializers = (temperature = (x, z) -> NF(3) + NF(0.1) * z,)
    integrator = initialize(model; boundary_conditions, initializers)
    @test integrator.state.timestepper_cache.implicit.operator.operators.internal_energy.boundary isa Terrarium.ImplicitBoundaryFlux
    dintegrator = make_zero(integrator)
    Δt = NF(3600)
    @time Enzyme.autodiff(set_runtime_activity(Reverse), mean_soil_temperature_closure_step!, Active, Duplicated(integrator, dintegrator), Const(Δt))
    ∂U = interior(dintegrator.state.internal_energy)
    @test all(isfinite, ∂U)
    @test any(!iszero, ∂U)
    # central finite-difference check of the sensitivity to the initial internal energy of the boundary cells,
    # whose rows carry the value-condition fluxes
    Nz = size(∂U, 3)
    ε = NF(1.0e2)
    function perturbed_step(k, δ)
        integrator = initialize(model; boundary_conditions, initializers)
        interior(integrator.state.internal_energy)[1, 1, k] += δ
        return mean_soil_temperature_closure_step!(integrator, Δt)
    end
    for k in (1, Nz)
        ∂U_fd = (perturbed_step(k, ε) - perturbed_step(k, -ε)) / (2ε)
        @info "Soil energy sensitivity with value boundary conditions (iterations = $iterations, k = $k)" ∂U[1, 1, k] ∂U_fd
        @test ∂U[1, 1, k] ≈ ∂U_fd rtol = 1.0e-4
    end
end
