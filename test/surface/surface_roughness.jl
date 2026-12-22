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

    @testset "cap at ten roughness lengths" begin
        # for a reference height below the roughness length, the heights are 10 z₀ and the logarithms equal ln(10)
        C_capped = Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, constant, constants, 0.001)
        @test C_capped ≈ κ^2 / log(10)^2
        @test isfinite(C_capped) && C_capped > 0
        C_equal = Terrarium.compute_neutral_exchange_coefficient(1, 1, grid, state, constant, constants, 0.05)
        @test C_equal ≈ κ^2 / log(10)^2
    end
end
