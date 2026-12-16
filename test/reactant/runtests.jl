# CPU-vs-Reactant correctness tests for Terrarium.
#
# Run from the repo root with the dedicated environment (Reactant is NOT a dependency of the
# main test suite):
#
#     julia --project=test/reactant test/reactant/runtests.jl

# Reactant raising requires @inbounds elision: with --check-bounds=yes (as e.g. Pkg.test
# forces by default) every kernel retains its bounds-check throw paths, which lower to
# llvm.intr.trap in the GPU pipeline and cannot be raised to StableHLO — every compile
# would fail with an opaque MLIR error. Fail fast with a readable message instead.
# (Checked before any `using` so we do not first recompile the whole stack.)
if Base.JLOptions().check_bounds == 1  # 0 = auto (default), 1 = yes, 2 = no
    error(
        "The Reactant correctness tests cannot run with forced bounds checking " *
            "(--check-bounds=yes): bounds checks make every kernel un-raisable under " *
            "Reactant. Run directly with default flags: " *
            "julia --project=test/reactant test/reactant/runtests.jl"
    )
end

using Terrarium
using Reactant
using CUDA   # required by Reactant's KernelAbstractions integration, even on CPU
using Test

# Tolerances: XLA reorders floating-point ops, so exact equality is not expected
const DEFAULT_NF = Float32
const NSTEPS = 100
const RTOL = 1.0e-3
const ATOL = 1.0e-6

include("correctness.jl")
include("setup.jl")

@testset "Terrarium CPU vs Reactant" begin
    test_model(:soil_heat_column)
    test_model(:soil_heat_column_stretched)   # array-valued (ExponentialSpacing) vertical coordinates
    test_model(:soil_heat_column_input_bc)    # surface temperature read from a time-varying input via a `Variable` boundary condition
    test_model(:soil_heat_column_implicit)    # IMEX with implicit (tridiagonal) heat conduction and a flux top boundary
    test_model(:soil_heat_column_implicit_freezing)  # …crossing the freezing point (regularized FreeWater apparent heat capacity)
    test_model(:soil_richards_column_implicit)  # IMEX with implicit Richards flow and heat conduction, infiltration and heat advection
    test_model(:soil_heat_global)
    test_model(:soil_heat_global_initializer) # model initializer with input variables and a LatitudinalClimatology
    test_model(:snow_column)                  # standalone single-layer snow (closure + tendencies)
    test_model(:land_soil_snow)
    test_model(:vegetation_column)            # standalone PrescribedVegetation, constant LAI
    test_model(:vegetation_column_lai_cycle)  # …with a cyclical FieldTimeSeries LAI input interpolated in the traced loop
    test_model(:land_default)                 # default LandModel: soil + snow + vegetation (NewtonSolver skin temperature)
    test_model(:land_prescribed_aerodynamic_resistance)  # …with the aerodynamic resistance as an input field
    test_model(:land_bulk_richardson_aerodynamics)       # …with stability-dependent exchange coefficient (BulkRichardsonAerodynamics)
end

# A compiled run updates the Reactant clock's `ConcreteRNumber` time in place; `initialize!` must
# still restore the start time rather than the time the clock has advanced to.
@testset "Reactant: initialize! restores the initial clock time" begin
    NF = DEFAULT_NF
    cfg = build_model(Val(:soil_heat_column), ReactantState(), NF)
    clock = Terrarium.default_clock(cfg.model)
    clock.time = 3600.0
    integrator = Terrarium.initialize(
        cfg.model;
        clock,
        boundary_conditions = cfg.boundary_conditions,
        initializers = cfg.initializers
    )
    @test Reactant.to_number(integrator.clock.time) == 3600
    run!(integrator; steps = 3, Δt = cfg.Δt)
    @test Reactant.to_number(integrator.clock.time) == 3600 + 3 * cfg.Δt
    Terrarium.initialize!(integrator)
    @test Reactant.to_number(integrator.clock.time) == 3600
    @test Reactant.to_number(integrator.clock.iteration) == 0
end

include("autodiff.jl")
