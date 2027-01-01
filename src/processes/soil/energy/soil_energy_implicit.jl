"""
    $TYPEDSIGNATURES

Return the implicit operator of the soil internal energy: a [`TridiagonalOperator`](@ref) on
`ground_domain(grid)` for heat conduction in temperature, with a face velocity for upwind advection of
heat by the water flux if the `hydrology` lets the water flow (`SoilHydrology` with `RichardsEq`).
Validates on the host that the freeze curve is `FreeWater` (the only one with an implemented regularized
apparent heat capacity) and the boundary conditions ([`implicit_boundary_flux_required`](@ref)).
Flux boundary conditions on `internal_energy` and gradient boundary conditions on `temperature` enter the
explicit tendency; the latter prescribe the diffusive flux `-κ ∂T/∂z` through the boundary face, via
[`compute_boundary_energy_tendency`](@ref). Value boundary conditions on `temperature` (e.g.
[`PrescribedSurfaceTemperature`](@ref)) and Oceananigans IMEX flux conditions on `internal_energy` are
integrated implicitly through the boundary rows of the operator: the operator then carries an
[`ImplicitBoundaryFlux`](@ref), and a value condition contributes the flux `λ_b (T_b - T_bc)` out of the
column with the conductance `λ_b = 2 κ_b / Δz_b` of the boundary cell (thermal conductivity `κ_b` of the
cell at the current iterate, thickness `Δz_b`) and the prescribed temperature `T_bc` at `tⁿ`.

The operator is the backward Euler step of `∂U/∂t = ∂z(κ ∂z T) - ∂z(C_w T j_w) + G_exp` in temperature,
with first-order upwind advection by the vertical water flux `j_w` (`T_up` the temperature of the upwind cell
of a face) and a conservative update of the energy (see the soil energy docs for the derivation). With the
[`Picard`](@ref) solver, for iterations `m = 0, …, M-1`, starting from `U⁰ = Uⁿ` (plus any heat moved by the
closure of the water step) and `T⁰ ← closure(U⁰)`:

1. [`linearize!`](@ref): `Tᵐ ← closure(Uᵐ)`, lagged `κᵐ` (faces), regularized apparent heat capacity `C_appᵐ`
   (centers), advective face velocity `C_w j_w` (faces), boundary coefficients `λ_bᵐ` and values `T_bc`, and
   `rhs = C_appᵐ Tᵐ - Uᵐ + U⁺ + Δt λ_bᵐ T_bc / Δz_b` (boundary rows only) with `U⁺ = U⁰ + Δt G_exp`;
2. [`solve!`](@ref): `C_appᵐ Tᵐ⁺¹ - Δt ∂z(κᵐ ∂z Tᵐ⁺¹) + Δt ∂z(C_w j_w T_upᵐ⁺¹) + Δt λ_bᵐ Tᵐ⁺¹ / Δz_b = rhs`;
3. [`implicit_update!`](@ref): `Uᵐ⁺¹ = U⁺ + Δt [∂z(κᵐ ∂z Tᵐ⁺¹) - ∂z(C_w j_w T_upᵐ⁺¹)]` through the interior
   faces, plus `-Δt λ_bᵐ (T_bᵐ⁺¹ - T_bc) / Δz_b` in the boundary cells;
4. [`implicit_closure!`](@ref): `Tᵐ⁺¹` and the liquid water fraction `← closure(Uᵐ⁺¹)`.

The solver calls the hooks through the `SoilModel`/`LandModel` forwarding methods and the
`SoilEnergyWaterCarbon` methods in `soil_coupled.jl`.
"""
function implicit_operator(energy::SoilThermodynamics, hydrology::AbstractSoilHydrology, state, grid)
    energy.thermal_properties.freezecurve isa FreeWater || throw(
        ArgumentError(
            "implicit soil heat conduction currently supports only the `FreeWater` freeze curve, got $(nameof(typeof(energy.thermal_properties.freezecurve)))"
        )
    )
    boundary = implicit_boundary_flux_required(
        :temperature, state.temperature.boundary_conditions, :internal_energy, state.internal_energy.boundary_conditions
    )
    return TridiagonalOperator(ground_domain(grid); advection = has_water_flow(hydrology), boundary)
end

# Whether the soil water flows, so that it advects heat.
has_water_flow(::AbstractSoilHydrology) = false
has_water_flow(::SoilHydrology{NF, <:RichardsEq}) where {NF} = true

"""
    $TYPEDSIGNATURES

Linearize the implicit heat operator of the soil internal energy at the current iterate (linearly
implicit backward Euler in temperature, conservative update of the internal energy). On entry,
`explicit_energy` holds `U⁺ = U⁰ + Δt G_exp`, where `G_exp` contains the flux boundary conditions (e.g.
[`SoilHeatFlux`](@ref) and [`GeothermalHeatFlux`](@ref)), the diffusive fluxes implied by gradient
boundary conditions on `temperature`, the advective heat fluxes through the boundary faces, and the
heat carried by water crossing the boundaries ([`compute_boundary_advected_heat!`](@ref)), but not the
fluxes through the interior faces. This hook

1. re-evaluates the energy closure, so that temperature and liquid water fraction are consistent with
   the internal energy and the current saturation (changed by the water step since `tⁿ`),
2. evaluates the face conductivity `κ` ([`compute_implicit_conductivity!`](@ref)), the regularized
   apparent heat capacity `C_app` ([`compute_implicit_capacity!`](@ref)), and, with water flow, the
   advective face velocity `C_w j_w` from the `water_flux` of the step
   ([`compute_implicit_advective_velocity!`](@ref)), storing them in the `face_conductivity`,
   `diagonal_coefficient`, and `face_velocity` of `operator`,
3. with an [`ImplicitBoundaryFlux`](@ref) in `operator.boundary`, evaluates the boundary coefficients and
   values from the boundary conditions on `temperature` and `internal_energy`
   ([`compute_implicit_heat_boundary_coefficients!`](@ref)),
4. and assembles the right-hand side `C_app Tᵐ - Uᵐ + U⁺` of
   `C_app Tᵐ⁺¹ - Δt ∂z(κ ∂z Tᵐ⁺¹) + Δt ∂z(C_w j_w T_upᵐ⁺¹) = C_app Tᵐ - Uᵐ + U⁺`, plus the inhomogeneity of
   the implicit boundary fluxes in the boundary rows ([`compute_implicit_energy_rhs`](@ref)).

[`implicit_update!`](@ref) then updates the internal energy conservatively: for any number of
iterations, the change of column-integrated energy is exactly `Δt` times the net boundary flux in
`G_exp` plus the realized implicit boundary fluxes ([`compute_implicit_boundary_flux`](@ref)).
"""
function linearize!(
        operator::TridiagonalOperator,
        rhs,
        state,
        grid,
        energy::SoilThermodynamics,
        soil::AbstractSoil,
        constants::PhysicalConstants,
        explicit_energy,
        Δt
    )
    hydrology = get_hydrology(soil)
    strat = get_stratigraphy(soil)
    bgc = get_biogeochemistry(soil)
    fc = freezecurve(energy.thermal_properties, hydrology)
    # temperature and liquid water fraction at the current iterate
    closure!(state, grid, energy.closure, energy, soil, constants)
    coefficients = (; operator.diagonal_coefficient, operator.face_conductivity, operator.face_velocity)
    # internal energy, temperature, liquid water fraction, water flux, soil composition
    fields = get_fields(state, energy, hydrology, strat, bgc)
    # lagged coefficients at the latest iterate
    launch!(
        grid, XYZ, compute_implicit_heat_coefficients_kernel!,
        coefficients, fields, energy, fc, hydrology, strat, bgc, constants
    )
    # coefficients and values of the implicit boundary fluxes, if any
    compute_implicit_heat_boundary_coefficients!(operator.boundary, state, grid, fields, energy, hydrology, strat, bgc)
    # right-hand side C_app Tᵐ - Uᵐ + U⁺ (+ boundary inhomogeneity)
    launch!(grid, XYZ, compute_implicit_energy_rhs_kernel!, rhs, fields, operator.diagonal_coefficient, explicit_energy, operator.boundary, Δt)
    return nothing
end

"""
    compute_implicit_heat_boundary_coefficients!(boundary, state, grid, fields, energy, hydrology, strat, bgc)

Fill the coefficients and values of the [`ImplicitBoundaryFlux`](@ref) `boundary` of the implicit heat
operator from the boundary conditions on `temperature` (evaluated with `state.inputs`, as in the halo
fill) and on `internal_energy` (evaluated with `state.inputs`, as in `compute_z_bcs!`), with the
conductance `2 κ_b / Δz_b` of the boundary cell
([`compute_implicit_heat_boundary_coefficients_xy!`](@ref)). A no-op for `boundary = nothing`.
"""
compute_implicit_heat_boundary_coefficients!(::Nothing, state, grid, args...) = nothing

function compute_implicit_heat_boundary_coefficients!(
        boundary::ImplicitBoundaryFlux, state, grid, fields,
        energy::SoilThermodynamics,
        hydrology::AbstractSoilHydrology,
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry
    )
    temperature_bcs = boundary_conditions_bottom_top(state.temperature)
    energy_bcs = boundary_conditions_bottom_top(state.internal_energy)
    launch!(
        grid, XY, compute_implicit_heat_boundary_coefficients_kernel!,
        boundary, state.clock, fields, state.internal_energy, temperature_bcs, energy_bcs, state.inputs, energy, hydrology, strat, bgc
    )
    return nothing
end

"""
    $TYPEDSIGNATURES

Conservative update of the soil internal energy,
`Uᵐ⁺¹ = U⁺ + Δt [∂z(κ ∂z Tᵐ⁺¹) - ∂z(C_w j_w T_upᵐ⁺¹)]`, from the implicit diffusive and
advective fluxes through the interior faces and the implicit boundary fluxes
([`compute_implicit_energy_update`](@ref)), with `U⁺ = explicit_energy`, the lagged face conductivity `κ`
and face velocity `C_w j_w` of `operator`, and its `boundary`.
"""
function implicit_update!(
        state, grid,
        energy::SoilThermodynamics,
        soil::AbstractSoil,
        operator::TridiagonalOperator,
        explicit_energy, Δt
    )
    launch!(
        grid, XYZ, compute_implicit_energy_update_kernel!,
        state.internal_energy, operator.face_conductivity, operator.face_velocity, operator.boundary, state.temperature, explicit_energy, Δt
    )
    return nothing
end

# Kernel functions

"""
    $TYPEDSIGNATURES

Store the lagged thermal conductivity at face `i, j, k` in `face_conductivity`, computed by
[`compute_face_thermal_conductivity`](@ref) as in the explicit [`diffusive_heat_flux`](@ref).
"""
@propagate_inbounds function compute_implicit_conductivity!(
        face_conductivity, i, j, k, grid, fields,
        energy::SoilThermodynamics,
        hydrology::AbstractSoilHydrology,
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry
    )
    ground_grid = ground_domain(grid)
    face_conductivity[i, j, k] = compute_face_thermal_conductivity(i, j, k, ground_grid, fields, energy, hydrology, strat, bgc)
    return nothing
end

"""
    $TYPEDSIGNATURES

Store the regularized apparent heat capacity `C_app` (J/m³/K) at cell `i, j, k` in
`diagonal_coefficient`, for the `FreeWater` freeze curve,

    C_app = C + C_pc    if 0 < F < 1 (phase change),
    C_app = C           otherwise,

where `C` is the bulk heat capacity, `F` the liquid water fraction of the current iterate, and
`C_pc = 1.5 × 10⁸` J/m³/K a fixed regularization of the latent heat term (a Dirac delta at 0 °C for
`FreeWater`). `C_pc` only damps the temperature change of phase-change cells between iterates and does
not enter the conservative energy update. It is not applied to fully frozen or thawed cells, where it
would slow the lagged temperature of cells that keep cooling (warming) and overestimate their
conductive fluxes.
"""
@propagate_inbounds function compute_implicit_capacity!(
        diagonal_coefficient, i, j, k, grid, fields,
        energy::SoilThermodynamics,
        ::FreeWater,
        hydrology::AbstractSoilHydrology,
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry,
        constants::PhysicalConstants
    )
    soil = soil_composition(i, j, k, grid, fields, strat, hydrology, bgc)
    C = compute_heat_capacity(energy.thermal_properties, soil)
    # fixed apparent capacity (J/m³/K) of the regularized latent heat term in phase-change cells
    C_pc = oftype(C, 15 * 10^7)
    liq = soil.liquid
    phase_change = (liq > zero(liq)) & (liq < one(liq))
    diagonal_coefficient[i, j, k] = C + ifelse(phase_change, C_pc, zero(C))
    return nothing
end

"""
    compute_implicit_advective_velocity!(face_velocity, i, j, k, grid, fields, energy, hydrology)

Store the advective face velocity `C_w j_w` (W/m²/K) of the implicit heat operator at face `i, j, k` in
`face_velocity`, and at the top boundary face for `k = Nz`, with `j_w` the water flux (m/s) of the step
through the face ([`compute_advective_water_flux`](@ref)) and `C_w` the volumetric heat capacity of
liquid water, as in the explicit [`advective_heat_flux`](@ref). Through the boundary faces, the
operator uses only the outflow (see [`TridiagonalOperator`](@ref)). A no-op without advection
(`face_velocity = nothing`).
"""
@propagate_inbounds function compute_implicit_advective_velocity!(
        face_velocity, i, j, k, grid, fields,
        energy::SoilThermodynamics,
        hydrology::SoilHydrology{NF, <:RichardsEq}
    ) where {NF}
    Nz = size(ground_domain(grid), 3)
    Cw = energy.thermal_properties.heat_capacities.water
    face_velocity[i, j, k] = Cw * compute_advective_water_flux(i, j, k, grid, fields)
    # the top face Nz + 1 is written by cell Nz; other cells rewrite their lower face
    k_top = ifelse(k == Nz, Nz + 1, k)
    face_velocity[i, j, k_top] = Cw * compute_advective_water_flux(i, j, k_top, grid, fields)
    return nothing
end

@inline compute_implicit_advective_velocity!(::Nothing, i, j, k, grid, fields, energy::SoilThermodynamics, hydrology::AbstractSoilHydrology) = nothing

"""
    $TYPEDSIGNATURES

Store the lagged apparent heat capacity ([`compute_implicit_capacity!`](@ref)), face conductivity
([`compute_implicit_conductivity!`](@ref)), and, with water flow, advective face velocity
([`compute_implicit_advective_velocity!`](@ref)) at `i, j, k` in `out.diagonal_coefficient`,
`out.face_conductivity`, and `out.face_velocity`.
"""
@propagate_inbounds function compute_implicit_heat_coefficients!(
        out, i, j, k, grid, fields,
        energy::SoilThermodynamics,
        fc::FreeWater,
        hydrology::AbstractSoilHydrology,
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry,
        constants::PhysicalConstants
    )
    compute_implicit_capacity!(out.diagonal_coefficient, i, j, k, grid, fields, energy, fc, hydrology, strat, bgc, constants)
    compute_implicit_conductivity!(out.face_conductivity, i, j, k, grid, fields, energy, hydrology, strat, bgc)
    compute_implicit_advective_velocity!(out.face_velocity, i, j, k, grid, fields, energy, hydrology)
    return nothing
end

"""
    $TYPEDSIGNATURES

Store the coefficients and values of the implicit boundary fluxes of the heat operator for column `i, j`
in `boundary` ([`compute_implicit_boundary_coefficient!`](@ref)), with the conductance
`λ_b = 2 κ_b / Δz_b` between the boundary cell and the boundary face, where `κ_b` is the thermal
conductivity of the boundary cell (`k = 1` or `k = Nz`) at the current iterate
([`compute_thermal_conductivity`](@ref)) and `Δz_b` its thickness. As in the explicit
[`diffusive_heat_flux`](@ref) ([`compute_face_thermal_conductivity`](@ref)), the conductivity is not
interpolated with the halo cell, whose composition is not defined. `temperature_bcs` and `energy_bcs` are the `(bottom, top)` boundary
conditions on `temperature` and `internal_energy`, both evaluated with `inputs`.
"""
@propagate_inbounds function compute_implicit_heat_boundary_coefficients_xy!(
        boundary, i, j, grid, clock, fields, internal_energy, temperature_bcs, energy_bcs, inputs,
        energy::SoilThermodynamics,
        hydrology::AbstractSoilHydrology,
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry
    )
    ground_grid = ground_domain(grid)
    Nz = size(ground_grid, 3)
    κ_bottom = compute_thermal_conductivity(i, j, 1, grid, fields, energy, hydrology, strat, bgc)
    κ_top = compute_thermal_conductivity(i, j, Nz, grid, fields, energy, hydrology, strat, bgc)
    conductance_bottom = 2 * κ_bottom / Δzᵃᵃᶜ(i, j, 1, ground_grid)
    conductance_top = 2 * κ_top / Δzᵃᵃᶜ(i, j, Nz, ground_grid)
    compute_implicit_boundary_coefficient!(
        boundary, i, j, ground_grid, clock, BoundaryConditions.Bottom(),
        temperature_bcs.bottom, energy_bcs.bottom, internal_energy, inputs, inputs, conductance_bottom
    )
    compute_implicit_boundary_coefficient!(
        boundary, i, j, ground_grid, clock, BoundaryConditions.Top(),
        temperature_bcs.top, energy_bcs.top, internal_energy, inputs, inputs, conductance_top
    )
    return nothing
end

"""
    $TYPEDSIGNATURES

Right-hand side `C_app Tᵐ - Uᵐ + U⁺` of the linearized system at iterate `m` of the implicit solver, with
`C_app = diagonal_coefficient` and `U⁺ = explicit_energy`, plus the inhomogeneity of the implicit
boundary fluxes of `boundary` in the boundary rows ([`compute_implicit_linear_rhs`](@ref)).
"""
@propagate_inbounds function compute_implicit_energy_rhs(i, j, k, grid, fields, diagonal_coefficient, explicit_energy, boundary, Δt)
    ∂U∂T = diagonal_coefficient[i, j, k]
    T = fields.temperature[i, j, k]
    U = fields.internal_energy[i, j, k]
    U⁺ = explicit_energy[i, j, k]
    boundary_rhs = compute_implicit_linear_rhs(i, j, k, ground_domain(grid), boundary, Δt)
    rhs = ∂U∂T * T - U + U⁺ + boundary_rhs
    return rhs
end

"""
    $TYPEDSIGNATURES

Conservative energy update `U = U⁺ + Δt (Q_diff + Q_adv + Q_bnd)` at `i, j, k` from the implicit heating
rates (W/m³) of conduction, `Q_diff = ∂z(κ ∂z T)` through the interior faces
([`compute_implicit_diffusion_tendency`](@ref)), of advection, `Q_adv = -∂z(C_w j_w T_up)` through
the interior faces and the boundary outflow ([`compute_implicit_advection_tendency`](@ref)), and of the
implicit boundary fluxes of `boundary`, `Q_bnd` ([`compute_implicit_linear_tendency`](@ref)), with
`U⁺ = explicit_energy`, `κ = face_conductivity`, and `C_w j_w = face_velocity` (`nothing` without water
flow).
"""
@propagate_inbounds function compute_implicit_energy_update(i, j, k, grid, face_conductivity, face_velocity, boundary, temperature, explicit_energy, Δt)
    ground_grid = ground_domain(grid)
    Q_diff = compute_implicit_diffusion_tendency(i, j, k, ground_grid, face_conductivity, temperature)
    Q_adv = compute_implicit_advection_tendency(i, j, k, ground_grid, face_velocity, temperature)
    Q_bnd = compute_implicit_linear_tendency(i, j, k, ground_grid, boundary, temperature)
    U⁺ = explicit_energy[i, j, k]
    U = U⁺ + Δt * (Q_diff + Q_adv + Q_bnd)
    return U
end

# Kernels

@kernel inbounds = true function compute_implicit_heat_coefficients_kernel!(out, grid, fields, args...)
    i, j, k = @index(Global, NTuple)
    compute_implicit_heat_coefficients!(out, i, j, k, grid, fields, args...)
end

@kernel inbounds = true function compute_implicit_heat_boundary_coefficients_kernel!(boundary, grid, args...)
    i, j = @index(Global, NTuple)
    compute_implicit_heat_boundary_coefficients_xy!(boundary, i, j, grid, args...)
end

@kernel inbounds = true function compute_implicit_energy_rhs_kernel!(rhs, grid, fields, diagonal_coefficient, explicit_energy, boundary, Δt)
    i, j, k = @index(Global, NTuple)
    rhs[i, j, k] = compute_implicit_energy_rhs(i, j, k, grid, fields, diagonal_coefficient, explicit_energy, boundary, Δt)
end

@kernel inbounds = true function compute_implicit_energy_update_kernel!(internal_energy, grid, face_conductivity, face_velocity, boundary, temperature, explicit_energy, Δt)
    i, j, k = @index(Global, NTuple)
    internal_energy[i, j, k] = compute_implicit_energy_update(i, j, k, grid, face_conductivity, face_velocity, boundary, temperature, explicit_energy, Δt)
end
