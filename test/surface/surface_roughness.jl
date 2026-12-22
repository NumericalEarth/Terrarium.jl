using Terrarium
using Test

using Terrarium: BulkRichardsonAerodynamics, ConstantSurfaceRoughness, PrescribedSurfaceRoughness

@testset "Surface roughness" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(N = 10))
    constants = PhysicalConstants(NF)
    κ = constants.universal.von_karman_constant
    constant = ConstantSurfaceRoughness(NF; momentum_roughness_length = 0.05, heat_roughness_length = 0.005)
    @test ConstantSurfaceRoughness(NF).momentum_roughness_length == 0.01
    @test ConstantSurfaceRoughness(NF).heat_roughness_length ≈ 0.01 * exp(-2)

    prescribed = PrescribedSurfaceRoughness(NF)
    prescribed_aero = BulkRichardsonAerodynamics(NF; surface_roughness = prescribed)
    atmosphere = PrescribedAtmosphere(NF; aerodynamics = prescribed_aero)
    model = SurfaceEnergyModel(grid, atmosphere = atmosphere)
    state = StateVariables(model)
    @test state.momentum_roughness_length[1, 1, 1] == 0.01
    set!(state.momentum_roughness_length, 0.05)
    set!(state.heat_roughness_length, 0.005)

    @test Terrarium.momentum_roughness_length(1, 1, grid, state, prescribed) == 0.05
    @test Terrarium.heat_roughness_length(1, 1, grid, state, prescribed) == 0.005
    @test Terrarium.momentum_roughness_length(1, 1, grid, state, constant) == 0.05
    @test Terrarium.heat_roughness_length(1, 1, grid, state, constant) == 0.005

    z = 10.0
    C_expected = κ^2 / (log(z / 0.05) * log(z / 0.005))
    @test Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, constant, constants, z) ≈ C_expected
    @test Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, prescribed, constants, z) ≈ C_expected

    @testset "nonpositive prescribed roughness lengths" begin
        # zeros (e.g. in masked cells) and negative values are replaced by the minimum roughness length
        @test PrescribedSurfaceRoughness(NF).minimum_roughness_length == 1.0e-5
        set!(state.momentum_roughness_length, 0.0)
        set!(state.heat_roughness_length, -1.0)
        @test Terrarium.momentum_roughness_length(1, 1, grid, state, prescribed) == 1.0e-5
        @test Terrarium.heat_roughness_length(1, 1, grid, state, prescribed) == 1.0e-5
        C_min = Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, prescribed, constants, z)
        @test C_min ≈ κ^2 / log(z / 1.0e-5)^2
    end

    @testset "displacement height" begin
        set!(state.momentum_roughness_length, 0.05)
        set!(state.heat_roughness_length, 0.005)
        # defaults: no displacement height
        @test ConstantSurfaceRoughness(NF).displacement_height == 0
        @test Terrarium.displacement_height(1, 1, grid, state, prescribed) == 0
        lengths = Terrarium.compute_roughness_lengths(1, 1, grid, state, prescribed, z)
        @test lengths == (; z₀ₘ = 0.05, z₀ₕ = 0.005, d = 0.0, zₘ = z, zₕ = z)
        # the displacement height is not a calibration parameter of the constant roughness
        # (only the two roughness lengths are parameters)
        @test length(vec(Terrarium.parameters(ConstantSurfaceRoughness(NF)))) == 2
        # the effective heights z - d replace the reference height in the neutral coefficient
        d = 6.0
        displaced = ConstantSurfaceRoughness(NF; momentum_roughness_length = 0.05, heat_roughness_length = 0.005, displacement_height = d)
        lengths = Terrarium.compute_roughness_lengths(1, 1, grid, state, displaced, z)
        @test (lengths.d, lengths.zₘ, lengths.zₕ) == (d, z - d, z - d)
        C_displaced = κ^2 / (log((z - d) / 0.05) * log((z - d) / 0.005))
        @test Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, displaced, constants, z) ≈ C_displaced
        prescribed_displaced = PrescribedSurfaceRoughness(NF; displacement_height = d)
        @test Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, prescribed_displaced, constants, z) ≈ C_displaced
        # the displacement height is a plain field, not an input of the prescribed roughness
        @test !hasproperty(state, :displacement_height)
        # a displacement height close to the reference height is capped at ten roughness lengths
        lengths = Terrarium.compute_roughness_lengths(1, 1, grid, state, PrescribedSurfaceRoughness(NF; displacement_height = z), z)
        @test (lengths.zₘ, lengths.zₕ) == (10 * 0.05, 10 * 0.005)
        @test Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, PrescribedSurfaceRoughness(NF; displacement_height = z), constants, z) ≈ κ^2 / log(10)^2
    end

    @testset "cap at ten roughness lengths" begin
        # for a reference height below the roughness length, the heights are 10 z₀ and the logarithms equal ln(10)
        C_capped = Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, constant, constants, 0.001)
        @test C_capped ≈ κ^2 / log(10)^2
        @test isfinite(C_capped) && C_capped > 0
        C_equal = Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, constant, constants, 0.05)
        @test C_equal ≈ κ^2 / log(10)^2
    end
end
