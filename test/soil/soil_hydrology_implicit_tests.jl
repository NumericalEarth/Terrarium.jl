# Implicit Richards equation (modified Picard iteration). The tests and their helpers are wrapped in a
# module so that the helpers do not clash with those of other test files included into the same scope.
module SoilHydrologyImplicitRichardsTests

using Terrarium
using Test

using Oceananigans.BoundaryConditions: GradientBoundaryCondition, ValueBoundaryCondition, IMEXFluxBoundaryCondition, fill_halo_regions!
using Terrarium: merge_boundary_conditions, update_state!, cell_diffusion_timescale, reset_tendencies!,
    get_hydrology, get_stratigraphy, get_biogeochemistry, get_energy_balance, get_swrc, default_timestepping, implicit_operator, Δzᵃᵃᶜ

const POROSITY = 0.4

# Richards-equation soil with a van Genuchten retention curve and a homogeneous mineral porosity
function richards_soil(NF; saturated_conductivity = 1.0e-5, swrc = VanGenuchten(α = 2.0, n = 2.0), face_conductivity = WeightedAverageConductivity())
    hydraulic_properties = ConstantSoilHydraulics(NF; swrc, saturated_conductivity, unsat_hydraulic_cond = UnsatKVanGenuchten(NF))
    hydrology = SoilHydrology(NF, RichardsEq(; face_conductivity); hydraulic_properties)
    strat = HomogeneousSoilStratigraphy(NF; porosity = ConstantSoilPorosity(NF; mineral_porosity = POROSITY))
    biogeochem = ConstantSoilCarbonDensity(NF; ρ_soc = 0.0)
    return SoilEnergyWaterCarbon(NF; hydrology, strat, biogeochem)
end

implicit_timestepper(NF; iterations = 2, explicit = ForwardEuler) =
    IMEX(explicit(NF), BackwardEuler(NF; solver = Picard(NF; iterations)))

# Soil column with a constant infiltration flux `infiltration` (m/s, positive downward) at the top and,
# by default, an impermeable bottom.
function build_water_column(
        grid, timestepper; saturation, temperature = 5.0, infiltration = 0.0,
        extra_boundary_conditions = (;), soil_kwargs = (;)
    )
    NF = eltype(grid)
    model = SoilModel(grid; soil = richards_soil(NF; soil_kwargs...), timestepper)
    # flux boundary condition on saturation (positive upward), normalized by the porosity
    boundary_conditions = merge_boundary_conditions(InfiltrationFlux(NF(-infiltration / POROSITY)), extra_boundary_conditions)
    return initialize(model; boundary_conditions, initializers = (; temperature, saturation_water_ice = saturation))
end

cell_thicknesses(grid) = [Δzᵃᵃᶜ(1, 1, k, ground_domain(grid)) for k in 1:ground_domain(grid).Nz]

function porosities(integrator)
    (; state, model) = integrator
    strat, bgc = get_stratigraphy(model.soil), get_biogeochemistry(model.soil)
    fields = get_fields(state, strat, bgc)
    grid = get_grid(model)
    return [Terrarium.porosity(1, 1, k, grid, fields, strat, bgc) for k in 1:ground_domain(grid).Nz]
end

saturation_profile(integrator) = copy(interior(integrator.state.saturation_water_ice)[1, 1, :])

# column-integrated water and ice content ∑ φ s Δz (m)
column_water(integrator) = sum(porosities(integrator) .* saturation_profile(integrator) .* cell_thicknesses(get_grid(integrator.model)))

# first moment depth (m, positive) of the water added to the column relative to the profile `s⁰`
function infiltrated_water_depth(integrator, s⁰)
    grid = get_grid(integrator.model)
    Δz = cell_thicknesses(grid)
    z = collect(znodes(ground_domain(grid), Center()))
    Δθ = porosities(integrator) .* (saturation_profile(integrator) .- s⁰) .* Δz
    return -sum(z .* Δθ) / sum(Δθ)
end

function run_for!(integrator, Δt, duration)
    nsteps = round(Int, duration / Δt)
    @assert nsteps * Δt ≈ duration
    for _ in 1:nsteps
        timestep!(integrator, Δt)
    end
    return integrator
end

dividing_dt(duration, Δt_max) = duration / ceil(duration / Δt_max)

@testset "Implicit Richards: explicit tendencies, timescale, and boundary conditions" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, UniformSpacing(Δz = 0.1, N = 10))
    integrator = build_water_column(grid, implicit_timestepper(NF); saturation = 0.6)
    # without boundary fluxes and sources, the explicit tendency of an implicitly routed saturation is zero
    update_state!(integrator.state, integrator.model, integrator.inputs; compute_tendencies = true)
    @test all(iszero, interior(integrator.state.tendencies.saturation_water_ice))
    # ... while the explicit tendency holds the interior Darcy flux divergence
    explicit = build_water_column(grid, ForwardEuler(NF); saturation = 0.6)
    update_state!(explicit.state, explicit.model, explicit.inputs; compute_tendencies = true)
    @test any(!iszero, interior(explicit.state.tendencies.saturation_water_ice))
    # cell diffusion timescale: implicit Richards imposes no restriction
    @test isfinite(cell_diffusion_timescale(explicit))
    @test cell_diffusion_timescale(integrator) == Inf
    # value boundary conditions on the pressure head are integrated implicitly, with implicit boundary fluxes;
    # gradient conditions need none
    model = SoilModel(grid; soil = richards_soil(NF), timestepper = implicit_timestepper(NF))
    water_operator(integrator) = integrator.state.timestepper_cache.implicit.operator.operators.saturation_water_ice
    value_bc = (pressure_head = (bottom = ValueBoundaryCondition(NF(-1)),),)
    value_integrator = initialize(model; boundary_conditions = value_bc, initializers = (saturation_water_ice = 0.6,))
    @test water_operator(value_integrator).boundary isa Terrarium.ImplicitBoundaryFlux
    # only the water operator carries the implicit boundary fluxes; the heat operator has none
    @test isnothing(value_integrator.state.timestepper_cache.implicit.operator.operators.internal_energy.boundary)
    gradient_bc = (pressure_head = (bottom = GradientBoundaryCondition(NF(1)),),)
    gradient_integrator = initialize(model; boundary_conditions = gradient_bc, initializers = (saturation_water_ice = 0.6,))
    @test isnothing(water_operator(gradient_integrator).boundary)
    # the same value condition is integrated explicitly by an explicit timestepper
    @test initialize(SoilModel(grid; soil = richards_soil(NF), timestepper = ForwardEuler(NF)); boundary_conditions = value_bc, initializers = (saturation_water_ice = 0.6,)) isa ModelIntegrator
    # a value condition on the pressure head and an IMEX flux condition on the saturation at the same face are rejected
    both_bc = merge_boundary_conditions(value_bc, (saturation_water_ice = (bottom = IMEXFluxBoundaryCondition(NF(0), NF(-1.0e-6)),),))
    @test_throws ArgumentError initialize(model; boundary_conditions = both_bc, initializers = (saturation_water_ice = 0.6,))
    # the minimum moisture capacity of the implicit solve is a property of the hydraulic properties
    @test Terrarium.minimum_moisture_capacity(ConstantSoilHydraulics(NF)) == 1.0e-5
    @test Terrarium.minimum_moisture_capacity(SoilHydraulicsSURFEX(NF; minimum_moisture_capacity = 1.0e-4)) == 1.0e-4
end

@testset "Implicit Richards: explicit water outflow timescale" begin
    NF = Float64
    Δz = 0.05
    grid = ColumnGrid(CPU(), NF, UniformSpacing(; Δz, N = 20))
    # draining sandy column: gravity drainage (unit head gradient) at the bottom, infiltration at the top
    drainage = (pressure_head = (bottom = GradientBoundaryCondition(NF(1)),),)
    soil_kwargs = (saturated_conductivity = 1.0e-4, swrc = VanGenuchten(α = 3.5, n = 3.0))
    infiltration = 5.0e-6
    s = 0.6
    s_res = Terrarium.residual_saturation(ConstantSoilHydraulics(NF))
    function outflow_timescale(integrator)
        (; state, model) = integrator
        update_state!(state, model, integrator.inputs; compute_tendencies = true)
        class = timestepping(state, Val(:saturation_water_ice))
        return Terrarium.water_outflow_timescale(state, get_grid(model), get_hydrology(model.soil), model.soil, model.constants, nothing, class)
    end
    # implicit: only the drainage through the bottom face, q = -K, is explicit
    implicit = build_water_column(grid, implicit_timestepper(NF); saturation = s, infiltration, extra_boundary_conditions = drainage, soil_kwargs)
    τ = outflow_timescale(implicit)
    K = interior(implicit.state.hydraulic_conductivity)[1, 1, :]
    @test isfinite(τ)
    @test τ ≈ POROSITY * (s - s_res) * Δz / min(K[1], K[2])
    # implicit heat advection imposes no limit, so the outflow limit is the advective timescale of the model
    @test Terrarium.cell_advection_timescale(implicit) ≈ τ
    # explicit: the interior gravity fluxes balance, and the top cell loses K - infiltration
    explicit = build_water_column(grid, ForwardEuler(NF); saturation = s, infiltration, extra_boundary_conditions = drainage, soil_kwargs)
    @test outflow_timescale(explicit) ≈ POROSITY * (s - s_res) * Δz / (min(K[end - 1], K[end]) - infiltration)
    # no explicit outflow without drainage
    closed = build_water_column(grid, implicit_timestepper(NF); saturation = s, infiltration, soil_kwargs)
    @test outflow_timescale(closed) == Inf
    @test Terrarium.cell_advection_timescale(closed) == Inf
end

@testset "Implicit Richards: linear consistency with dense backward Euler" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_min = 0.05, Δz_max = 0.3, N = 12))
    Nz = 12
    saturation = 0.6
    integrator = build_water_column(grid, implicit_timestepper(NF; iterations = 1); saturation)
    (; state, model) = integrator
    soil = model.soil
    hydrology, strat, bgc = get_hydrology(soil), get_stratigraphy(soil), get_biogeochemistry(soil)
    Δt = 50 * cell_diffusion_timescale(build_water_column(grid, ForwardEuler(NF); saturation))
    # hydraulic conductivity at tⁿ (the liquid water fraction is set by the energy closure after the
    # hydrology is initialized, so the conductivity is only consistent after `compute_auxiliary!`)
    compute_auxiliary!(state, model)
    s⁰ = saturation_profile(integrator)
    Ψ⁰ = copy(interior(state.pressure_head)[1, 1, :])
    # explicit saturation tendency G(Ψ) of the Darcy flux at fixed hydraulic conductivity, which is linear in Ψ
    function explicit_tendency(Ψ)
        interior(state.pressure_head)[1, 1, :] .= Ψ
        reset_tendencies!(state)
        compute_boundary_conditions!(state, grid, hydrology, strat, bgc)
        compute_tendencies!(state, grid, hydrology, soil, model.constants, nothing, Explicit())
        return copy(interior(state.tendencies.saturation_water_ice)[1, 1, :])
    end
    G⁰ = explicit_tendency(Ψ⁰)
    ε = 1.0e-4
    L = zeros(NF, Nz, Nz)
    for j in 1:Nz
        Ψ = copy(Ψ⁰)
        Ψ[j] += ε
        L[:, j] .= (explicit_tendency(Ψ) .- G⁰) ./ ε
    end
    @test maximum(abs, G⁰ .- L * Ψ⁰) < 1.0e-6 * maximum(abs, G⁰)
    interior(state.pressure_head)[1, 1, :] .= Ψ⁰
    # specific moisture capacity C = ∂θ/∂ψ by central differences of the retention curve
    swrc = get_swrc(hydrology)
    ψm = inv(swrc)(saturation * POROSITY; θsat = POROSITY)
    δ = 1.0e-6
    C = (swrc(ψm + δ; θsat = POROSITY) - swrc(ψm - δ; θsat = POROSITY)) / (2δ)
    # linearly implicit backward Euler (C - Δt φ L) Ψ¹ = C Ψ⁰, then s¹ = s⁰ + Δt L Ψ¹
    A = -Δt * POROSITY .* L
    for k in 1:Nz
        A[k, k] += C
    end
    Ψ_dense = A \ (C .* Ψ⁰)
    s_dense = s⁰ .+ Δt .* (L * Ψ_dense)
    timestep!(integrator, Δt)
    s_implicit = saturation_profile(integrator)
    relative_error = maximum(abs, s_implicit .- s_dense) / maximum(abs, s_dense .- s⁰)
    @info "Implicit Richards linear consistency" Δt maximum(abs, s_dense .- s⁰) relative_error
    @test relative_error < 1.0e-8
    # column water is conserved (no boundary fluxes)
    @test sum(POROSITY .* (s_implicit .- s⁰) .* cell_thicknesses(grid)) ≈ 0 atol = 1.0e-14
end

@testset "Implicit Richards: mass conservation with infiltration (SoilModel)" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_min = 0.02, Δz_max = 0.3, N = 20))
    Δt = 3600.0
    infiltration = 2.0e-6
    for iterations in (2, 3), explicit in (ForwardEuler, Heun)
        integrator = build_water_column(grid, implicit_timestepper(NF; iterations, explicit); saturation = (x, z) -> 0.4 - 0.1 * z, infiltration)
        conserved = true
        for _ in 1:48
            W⁰ = column_water(integrator)
            timestep!(integrator, Δt)
            conserved &= isapprox(column_water(integrator) - W⁰, Δt * infiltration; rtol = 1.0e-9)
        end
        s = saturation_profile(integrator)
        @test conserved
        @test all(isfinite, s)
        @test all(0 .<= s .<= 1)
        # the infiltrating water has wetted the surface
        @test s[end] > 0.6
    end
end

@testset "Implicit Richards: mass conservation with surface saturation (LandModel)" begin
    NF = Float64
    Δt = 3600.0
    for iterations in (2, 3)
        grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_min = 0.05, Δz_max = 0.5, N = 20))
        land = LandModel(grid; soil = richards_soil(NF), vegetation = nothing, timestepper = implicit_timestepper(NF; iterations))
        initializers = (
            temperature = (x, z) -> 10.0 - 0.02 * z,
            saturation_water_ice = (x, z) -> min(1.0, 0.97 - 0.02 * z),
            rainfall = 2.0e-5,
            air_temperature = 15.0,
        )
        integrator = initialize(land; initializers)
        (; state) = integrator
        @test timestepping(state, Val(:saturation_water_ice)) === Implicit()
        @test timestepping(state, Val(:internal_energy)) === Implicit()
        Δz = cell_thicknesses(grid)
        φ = porosities(integrator)
        conserved = true
        routed = 0.0
        for _ in 1:24
            W⁰ = column_water(integrator)
            S⁰ = interior(state.surface_excess_water)[1, 1, 1]
            timestep!(integrator, Δt)
            # explicit tendencies at tⁿ: soil boundary fluxes and sinks, and the drainage of the excess pool
            G_soil = sum(φ .* interior(state.tendencies.saturation_water_ice)[1, 1, :] .* Δz)
            G_pool = interior(state.tendencies.surface_excess_water)[1, 1, 1]
            ΔW = column_water(integrator) - W⁰
            ΔS = interior(state.surface_excess_water)[1, 1, 1] - S⁰
            conserved &= isapprox(ΔW + ΔS, Δt * (G_soil + G_pool); rtol = 1.0e-9, atol = 1.0e-12)
            routed += ΔS - Δt * G_pool
        end
        @info "Implicit Richards LandModel surface excess (M = $iterations)" routed
        @test conserved
        # excess water reaching the saturated surface was routed into the surface pool
        @test routed > 0
        s = saturation_profile(integrator)
        @test all(isfinite, s)
        @test all(0 .<= s .<= 1)
        @test all(isfinite, interior(state.temperature))
    end
end

@testset "Implicit Richards: infiltration into a dry column (Celia et al., 1990) ($(nameof(typeof(face_conductivity))))" for face_conductivity in (
        WeightedAverageConductivity(),
        UpwindConductivity(),
    )
    NF = Float64
    grid = ColumnGrid(CPU(), NF, UniformSpacing(Δz = 0.02, N = 50))
    duration = 86400.0
    soil_kwargs = (; face_conductivity)
    kwargs = (saturation = 0.3, infiltration = 3.0e-6, soil_kwargs)
    s⁰ = fill(0.3, 50)
    τ_wet = cell_diffusion_timescale(build_water_column(grid, ForwardEuler(NF); saturation = 0.9, soil_kwargs))
    τ_dry = cell_diffusion_timescale(build_water_column(grid, ForwardEuler(NF); kwargs...))
    # Well-resolved implicit reference. An explicit reference is not usable here: the infiltration nearly saturates
    # the column, and close to saturation the stable explicit step vanishes, so that an explicit reference oscillates
    # from cell to cell.
    reference = build_water_column(grid, implicit_timestepper(NF; iterations = 3); kwargs...)
    run_for!(reference, 60.0, duration)
    d_reference = infiltrated_water_depth(reference, s⁰)
    s_reference = saturation_profile(reference)
    Δt = 3600.0
    for iterations in (2, 3)
        integrator = run_for!(build_water_column(grid, implicit_timestepper(NF; iterations); kwargs...), Δt, duration)
        d = infiltrated_water_depth(integrator, s⁰)
        relative_error = abs(d - d_reference) / d_reference
        saturation_error = maximum(abs, saturation_profile(integrator) .- s_reference)
        @info "Implicit Richards infiltration (M = $iterations)" Δt τ_dry τ_wet Δt / τ_wet d d_reference relative_error saturation_error
        @test Δt > 50 * τ_wet
        @test relative_error < 0.01
        @test saturation_error < 0.05
    end
end

@testset "Implicit Richards: stability near saturation" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, UniformSpacing(Δz = 0.02, N = 50))
    # gravity drainage at the bottom (unit gradient of the total head)
    drainage = (pressure_head = (bottom = GradientBoundaryCondition(NF(1)),),)
    kwargs = (saturation = 0.98, infiltration = 5.0e-6, extra_boundary_conditions = drainage)
    τ = cell_diffusion_timescale(build_water_column(grid, ForwardEuler(NF); kwargs...))
    Δt = 1800.0
    integrator = build_water_column(grid, implicit_timestepper(NF); kwargs...)
    bounded = true
    for _ in 1:200
        timestep!(integrator, Δt)
        s = saturation_profile(integrator)
        bounded &= all(isfinite, s) && all(0 .<= s .<= 1)
    end
    @info "Implicit Richards near saturation" τ Δt / τ extrema(saturation_profile(integrator))
    @test Δt > 100 * τ
    @test bounded
    @test all(isfinite, interior(integrator.state.pressure_head))
end

@testset "Implicit Richards: dry vadose zone above a water table ($NF)" for NF in (Float32, Float64)
    # Regression test for the lower bound of the matric potential: with the sandy loam default, a saturation of
    # 0.03 corresponds to a matric potential of about -6 × 10⁶ m, and without the bound the first implicit step
    # moves meters of water into the dry cell above the water table, after which the column diverges
    # (see Phase 5 of docs/dev/plans/archive/2026-11-15-1-infiltration_capacity.md)
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(; N = 30))
    hydraulic_properties = SoilHydraulicsSURFEX(NF)
    hydrology = SoilHydrology(NF, RichardsEq(); hydraulic_properties)
    soil = SoilEnergyWaterCarbon(NF; hydrology)
    vadose_zone_saturation = NF(0.03)
    initializer = SoilInitializer(NF; hydrology = SaturationWaterTable(NF; vadose_zone_saturation, water_table_depth = NF(5)))
    model = SoilModel(grid; soil, timestepper = implicit_timestepper(NF), initializer)
    integrator = initialize(model)
    (; state) = integrator
    # the matric potential of the dry cells is held at the bound
    ψm_min = Terrarium.minimum_matric_potential(hydraulic_properties)
    z_top = znodes(ground_domain(grid), Center())[end]
    @test interior(state.pressure_head)[1, 1, end] ≈ ψm_min + z_top
    water(state) = Terrarium.diagnose_total_ground_water(state, model)[1, 1, 1]
    W₀ = water(state)
    T_min, T_max = extrema(interior(state.temperature))
    for _ in 1:192
        timestep!(integrator, NF(450))
    end
    s = saturation_profile(integrator)
    T = interior(state.temperature)
    @test all(isfinite, s)
    @test all(0 .<= s .<= 1)
    @test water(state) ≈ W₀ rtol = (NF == Float32 ? 1.0e-5 : 1.0e-10)
    @test T_min - 1.0e-3 <= minimum(T) && maximum(T) <= T_max + 1.0e-3
end

@testset "Implicit Richards: frozen saturated column" begin
    NF = Float64
    grid = ColumnGrid(CPU(), NF, UniformSpacing(Δz = 0.05, N = 20))
    # frozen (zero hydraulic conductivity) and saturated (zero moisture capacity) below, thawed above
    integrator = build_water_column(
        grid, implicit_timestepper(NF);
        saturation = (x, z) -> z < -0.5 ? 1.0 : 0.7, temperature = (x, z) -> z < -0.5 ? -2.0 : 2.0, infiltration = 2.0e-7
    )
    conserved = true
    for _ in 1:48
        W⁰ = column_water(integrator)
        timestep!(integrator, 3600.0)
        conserved &= isapprox(column_water(integrator) - W⁰, 3600.0 * 2.0e-7; rtol = 1.0e-9)
    end
    s = saturation_profile(integrator)
    @test conserved
    @test all(isfinite, s)
    @test all(0 .<= s .<= 1)
end

@testset "Implicit Richards: SoilModel and LandModel with both variables implicit" begin
    NF = Float64
    Δt = 1800.0
    configurations = (
        bare = (
            snow = nothing,
            initializers = (temperature = (x, z) -> 5.0 - 0.02 * z, saturation_water_ice = (x, z) -> min(1.0, 0.7 - 0.05 * z), rainfall = 1.0e-6, air_temperature = 10.0),
        ),
        snow = (
            snow = SingleLayerSnow(NF),
            initializers = (
                temperature = (x, z) -> -1.0 - 0.02 * z,
                saturation_water_ice = (x, z) -> min(1.0, 0.7 - 0.05 * z),
                snow_water_equivalent = 0.2,
                snow_temperature = -5.0,
                air_temperature = -2.0,
            ),
        ),
    )
    for (name, config) in pairs(configurations)
        grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_max = 1.0, N = 30))
        land = LandModel(grid; soil = richards_soil(NF), snow = config.snow, vegetation = nothing, timestepper = implicit_timestepper(NF))
        integrator = initialize(land; initializers = config.initializers)
        (; state) = integrator
        Δz = cell_thicknesses(grid)
        φ = porosities(integrator)
        Cw = get_energy_balance(land.soil).thermal_properties.heat_capacities.water
        energy_conserved = true
        water_conserved = true
        for _ in 1:24
            W⁰ = column_water(integrator)
            S⁰ = interior(state.surface_excess_water)[1, 1, 1]
            E⁰ = sum(interior(state.internal_energy)[1, 1, :] .* Δz)
            T_top = interior(state.temperature)[1, 1, end]
            timestep!(integrator, Δt)
            # the implicit interior fluxes cancel, so the column changes by Δt times the explicit tendencies at tⁿ,
            # minus the excess water routed to the surface pool and its heat, at the temperature of the top cell at tⁿ
            G_energy = sum(interior(state.tendencies.internal_energy)[1, 1, :] .* Δz)
            G_soil = sum(φ .* interior(state.tendencies.saturation_water_ice)[1, 1, :] .* Δz)
            G_pool = interior(state.tendencies.surface_excess_water)[1, 1, 1]
            routed = interior(state.surface_excess_water)[1, 1, 1] - S⁰ - Δt * G_pool
            ΔE = sum(interior(state.internal_energy)[1, 1, :] .* Δz) - E⁰
            ΔW = column_water(integrator) - W⁰ + interior(state.surface_excess_water)[1, 1, 1] - S⁰
            energy_conserved &= isapprox(ΔE, Δt * G_energy - Cw * T_top * routed; rtol = 1.0e-9, atol = 1.0e-6 * Δt)
            water_conserved &= isapprox(ΔW, Δt * (G_soil + G_pool); rtol = 1.0e-9, atol = 1.0e-12)
        end
        @test energy_conserved
        @test water_conserved
        @test all(isfinite, interior(state.internal_energy))
        @test all(isfinite, interior(state.temperature))
        @test all(0 .<= interior(state.saturation_water_ice) .<= 1)
        if !isnothing(config.snow)
            @test all(isfinite, interior(state.snow_energy))
            @test all(isfinite, interior(state.snow_water_equivalent))
        end
    end
    # standalone SoilModel with both variables implicit
    grid = ColumnGrid(CPU(), NF, ExponentialSpacing(Δz_min = 0.02, Δz_max = 0.5, N = 20))
    model = SoilModel(grid; soil = richards_soil(NF), timestepper = implicit_timestepper(NF))
    boundary_conditions = merge_boundary_conditions(InfiltrationFlux(NF(-1.0e-6 / POROSITY)), SoilHeatFlux(NF(-10)))
    integrator = initialize(model; boundary_conditions, initializers = (temperature = 1.0, saturation_water_ice = 0.6))
    @test timestepping(integrator.state, Val(:internal_energy)) === Implicit()
    @test timestepping(integrator.state, Val(:saturation_water_ice)) === Implicit()
    for _ in 1:48
        timestep!(integrator, Δt)
    end
    @test all(isfinite, interior(integrator.state.temperature))
    @test all(0 .<= interior(integrator.state.saturation_water_ice) .<= 1)
end

# Value conditions on the total head `Ψ` (matric, hydrostatic, and elevation head relative to the surface): a water
# table at the elevation `z_wt = -1.5` m, half a meter below the 1 m column (`Ψ = z_wt` at the bottom face), a wet
# surface with a matric potential of -0.3 m (`Ψ = -0.3` at the top face), and a ponded surface (`Ψ = 0` at the top
# face), which saturates the top cell
const TOTAL_HEAD_CASES = (
    water_table = (bc = (pressure_head = (bottom = ValueBoundaryCondition(-1.5),),), saturation = 0.5, side = :bottom, saturates = false),
    wet_surface = (bc = (pressure_head = (top = ValueBoundaryCondition(-0.3),),), saturation = 0.4, side = :top, saturates = false),
    ponded = (bc = (pressure_head = (top = ValueBoundaryCondition(0.0),),), saturation = 0.4, side = :top, saturates = true),
)

# The explicit reference is only usable away from saturation (see the infiltration test above), so the ponded case
# is compared with the explicit reference only through its conservation and boundedness below.
@testset "Implicit Richards: explicit reproduction with a prescribed total head ($name)" for (name, case) in pairs(Base.structdiff(TOTAL_HEAD_CASES, (; ponded = nothing)))
    NF = Float64
    grid = ColumnGrid(CPU(), NF, UniformSpacing(Δz = 0.05, N = 20))
    duration = 6 * 3600.0
    kwargs = (saturation = case.saturation, extra_boundary_conditions = case.bc, soil_kwargs = (saturated_conductivity = 2.0e-6,))
    # explicit reference at a tenth of the diffusive limit of the wettest state in the run
    τ = cell_diffusion_timescale(build_water_column(grid, ForwardEuler(NF); kwargs..., saturation = 0.95))
    Δt_reference = dividing_dt(duration, τ / 10)
    reference = run_for!(build_water_column(grid, ForwardEuler(NF); kwargs...), Δt_reference, duration)
    s_reference = saturation_profile(reference)
    # the boundary flux has moved water into the column
    @test column_water(reference) > POROSITY * case.saturation * 1.0 + 1.0e-3
    # at the reference step, IMEX and forward Euler agree to first order
    implicit_small = run_for!(build_water_column(grid, implicit_timestepper(NF); kwargs...), Δt_reference, duration)
    small_difference = maximum(abs, saturation_profile(implicit_small) .- s_reference)
    # at large steps, IMEX converges to the explicit reference at first order
    errors = map((1800.0, 900.0)) do Δt
        integrator = run_for!(build_water_column(grid, implicit_timestepper(NF); kwargs...), Δt, duration)
        maximum(abs, saturation_profile(integrator) .- s_reference)
    end
    @info "Implicit Richards with a prescribed total head ($name)" τ Δt_reference small_difference errors
    @test small_difference < 0.01
    @test errors[1] < 0.1
    @test 1.4 < errors[1] / errors[2] < 2.6
end

@testset "Implicit Richards: mass conservation with a prescribed total head ($name)" for (name, case) in pairs(TOTAL_HEAD_CASES)
    NF = Float64
    grid = ColumnGrid(CPU(), NF, UniformSpacing(Δz = 0.05, N = 20))
    ground_grid = ground_domain(grid)
    Nz = 20
    Δt = 3600.0
    side = case.side == :top ? Terrarium.BoundaryConditions.Top() : Terrarium.BoundaryConditions.Bottom()
    face = case.side == :top ? Nz + 1 : 1
    for iterations in (1, 2), explicit in (ForwardEuler, Heun)
        integrator = build_water_column(
            grid, implicit_timestepper(NF; iterations, explicit);
            saturation = case.saturation, extra_boundary_conditions = case.bc, soil_kwargs = (saturated_conductivity = 2.0e-6,)
        )
        (; state) = integrator
        implicit_cache = state.timestepper_cache.implicit
        operator = implicit_cache.operator.operators.saturation_water_ice
        workspace = implicit_cache.workspaces.saturation_water_ice
        conserved = true
        recorded = true
        inflow = 0.0
        for _ in 1:24
            W⁰ = column_water(integrator)
            timestep!(integrator, Δt)
            # pressure head of the final linear solve, from the coefficients and right-hand side of the final iteration
            Ψ_solved = Field{Center, Center, Center}(ground_grid)
            Terrarium.solve!(Ψ_solved, operator, workspace.rhs, Δt)
            # realized Darcy flux (m/s, positive upward) through the value-condition face, into the column
            F = Terrarium.compute_implicit_boundary_flux(1, 1, ground_grid, operator.boundary, side, Ψ_solved)
            F_in = case.side == :top ? -F : F
            inflow += Δt * F_in
            ΔW = column_water(integrator) - W⁰
            # with a ponded surface, the closure discards the water that the step moves into the saturated top cell
            # beyond saturation (a standalone soil has no surface water pool), so the column gains at most the inflow
            conserved &= case.saturates ? ΔW <= Δt * F_in * (1 + 1.0e-9) + 1.0e-14 : isapprox(ΔW, Δt * F_in; rtol = 1.0e-9, atol = 1.0e-14)
            # the heat step advects heat with the realized flux, which is recorded in `water_flux`
            recorded &= interior(state.water_flux)[1, 1, face] ≈ F
        end
        @test conserved
        @test recorded
        @test inflow > 0
        s = saturation_profile(integrator)
        @test all(isfinite, s)
        @test all(0 .<= s .<= 1)
    end
end

@testset "Implicit Richards: explicit tendency and outflow timescale skip value conditions" begin
    NF = Float64
    Δz = 0.05
    grid = ColumnGrid(CPU(), NF, UniformSpacing(; Δz, N = 20))
    # a water table far below a wet column drains it through the bottom face
    drainage_head = (pressure_head = (bottom = ValueBoundaryCondition(NF(-3)),),)
    kwargs = (saturation = 0.8, extra_boundary_conditions = drainage_head)
    implicit = build_water_column(grid, implicit_timestepper(NF); kwargs...)
    (; state, model) = implicit
    update_state!(state, model, implicit.inputs; compute_tendencies = true)
    # the flux through the value-condition face is carried by the implicit operator, not the explicit tendency
    @test all(iszero, interior(state.tendencies.saturation_water_ice))
    class = timestepping(state, Val(:saturation_water_ice))
    @test Terrarium.water_outflow_timescale(state, get_grid(model), get_hydrology(model.soil), model.soil, model.constants, nothing, class) == Inf
    # under explicit time stepping, the value-condition flux drains the bottom cell explicitly
    explicit = build_water_column(grid, ForwardEuler(NF); kwargs...)
    update_state!(explicit.state, explicit.model, explicit.inputs; compute_tendencies = true)
    @test interior(explicit.state.tendencies.saturation_water_ice)[1, 1, 1] < 0
    # kernel function: no explicit Darcy flux through a value-condition face; for any other condition, the flux
    # implied by the halo (here filled by the value condition at the bottom)
    hydrology, strat, bgc = get_hydrology(model.soil), get_stratigraphy(model.soil), get_biogeochemistry(model.soil)
    fields = get_fields(state, hydrology, strat, bgc)
    value_bcs = (bottom = ValueBoundaryCondition(NF(-3)), top = ValueBoundaryCondition(NF(0)))
    gradient_bcs = (bottom = GradientBoundaryCondition(NF(1)), top = GradientBoundaryCondition(NF(1)))
    for k in (1, 20)
        @test Terrarium.compute_boundary_darcy_flux_divergence(1, 1, k, get_grid(model), fields, value_bcs) == 0
    end
    # downward drainage through the bottom face: a positive divergence of the Darcy flux in the bottom cell
    @test Terrarium.compute_boundary_darcy_flux_divergence(1, 1, 1, get_grid(model), fields, gradient_bcs) > 0
end

end # module SoilHydrologyImplicitRichardsTests
