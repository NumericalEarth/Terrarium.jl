"""
    $TYPEDSIGNATURES

Fallback for hydrology processes without an implicit operator; throws an `ArgumentError`.
"""
function implicit_operator(hydrology::AbstractSoilHydrology, state, grid)
    throw(
        ArgumentError(
            "implicit soil water flow requires a `SoilHydrology` with `RichardsEq` vertical flow, got $(nameof(typeof(hydrology)))"
        )
    )
end

"""
    $TYPEDSIGNATURES

Allocate the [`TridiagonalOperator`](@ref) of `saturation_water_ice` on `ground_domain(grid)`. Throws
an `ArgumentError` unless the closure is the [`SoilSaturationPressureClosure`](@ref) and the boundary
conditions are supported ([`implicit_boundary_flux_required`](@ref)).

Value boundary conditions on `pressure_head` prescribe the *total* hydraulic head `Ψ` (matric,
hydrostatic, and elevation head) at the boundary face, e.g. `Ψ = 0` at the top for a ponded surface or
`Ψ = z_wt` at the bottom for a water table at the elevation `z_wt`. They are integrated implicitly
through the boundary rows of the operator ([`ImplicitBoundaryFlux`](@ref)), with the flux
`λ_b (Ψ_b - Ψ_bc)` out of the column and the conductance `λ_b = 2 K_b / Δz_b`, where `K_b` is the
hydraulic conductivity of the boundary cell at the current iterate (the boundary-face value of
`hydraulic_conductivity`) and `Ψ_bc` the prescribed head at `tⁿ`. Oceananigans IMEX flux conditions on
`saturation_water_ice` are linearized in `Ψ_b` in the same way.

The operator is the backward Euler step of the Richards equation in the total pressure head `Ψ`, after the
mass-conservative modified Picard iteration of [CeliaEtAl1990](@cite): with porosity `φ`, saturation `ξ`,
and `ξ⁺ = ξⁿ + Δt G_exp` from the explicit stage, the water content is linearized about the iterate `m`,
`φ ξᵐ⁺¹ ≈ φ ξᵐ + Cᵐ (Ψᵐ⁺¹ - Ψᵐ)` with the specific moisture capacity `Cᵐ` and the hydraulic conductivity `Kᵐ`
lagged, giving the tridiagonal system `Cᵐ Ψᵐ⁺¹ - Δt ∂z(Kᵐ ∂z Ψᵐ⁺¹) = Cᵐ Ψᵐ - φ (ξᵐ - ξ⁺)` (see the soil
hydrology docs for the derivation). Each [`Picard`](@ref) iteration `m = 0, …, M-1`, starting from `ξ⁰ = ξⁿ`,
calls the hooks:

1. [`linearize!`](@ref): hydraulic conductivity, lagged `Kᵐ` (faces) and `Cᵐ` (centers, bounded below by
   [`minimum_moisture_capacity`](@ref) so that frozen saturated cells stay regular), the boundary
   coefficients and values, and the right-hand side;
2. [`solve!`](@ref): the system above for `Ψᵐ⁺¹`, with the boundary rows of value conditions;
3. [`implicit_update!`](@ref): `ξᵐ⁺¹ = ξ⁺ + Δt ∂z(Kᵐ ∂z Ψᵐ⁺¹) / φ` through the interior faces, plus the
   realized implicit boundary fluxes, which conserves water exactly, and `water_flux ← -Kᵐ ∂z Ψᵐ⁺¹`
   (and the realized flux at a face with a value condition), the flux with which the heat step advects heat;
4. [`implicit_closure!`](@ref): redistribution of over- and undersaturation, water table, `Ψᵐ⁺¹`, and
   hydraulic conductivity. Since every iteration restarts from `ξ⁺`, only the final one routes surface
   excess water to the runoff pool and moves the heat of redistributed water.

The solver calls the hooks through the `SoilModel`/`LandModel` forwarding methods and the
`SoilEnergyWaterCarbon` methods in `soil_coupled.jl`.

# References

* [CeliaEtAl1990](@cite) Celia, Bouloutas, and Zarba, Water Resources Research 26, 1483–1496 (1990)
"""
function implicit_operator(hydrology::SoilHydrology{NF, <:RichardsEq}, state, grid) where {NF}
    get_closure(hydrology) isa SoilSaturationPressureClosure || throw(
        ArgumentError(
            "implicit soil water flow requires the `SoilSaturationPressureClosure`, got $(nameof(typeof(get_closure(hydrology))))"
        )
    )
    boundary = implicit_boundary_flux_required(
        :pressure_head, state.pressure_head.boundary_conditions, :saturation_water_ice, state.saturation_water_ice.boundary_conditions
    )
    return TridiagonalOperator(ground_domain(grid); boundary)
end

"""
    $TYPEDSIGNATURES

Update the hydraulic conductivity ([`compute_hydraulics!`](@ref)), fill the lagged capacity and face
conductivity of `operator` ([`compute_implicit_water_flow_coefficients!`](@ref)) and, with an
[`ImplicitBoundaryFlux`](@ref), its boundary coefficients and values
([`compute_implicit_water_flow_boundary_coefficients!`](@ref)), and assemble the right-hand side
`C Ψᵐ - φ (ξᵐ - ξ⁺)` plus the inhomogeneity of the boundary fluxes in `rhs`
([`compute_implicit_water_flow_rhs`](@ref)), with `ξ⁺ = explicit_saturation`. [CeliaEtAl1990](@cite)
recommend at least two iterations.

# References

* [CeliaEtAl1990](@cite) Celia et al., Water Resources Research 26, 1483–1496 (1990)
"""
function linearize!(
        operator::TridiagonalOperator, rhs, state, grid,
        hydrology::SoilHydrology{NF, <:RichardsEq},
        soil::AbstractSoil,
        constants::PhysicalConstants,
        explicit_saturation, Δt
    ) where {NF}
    strat = get_stratigraphy(soil)
    bgc = get_biogeochemistry(soil)
    (; diagonal_coefficient, face_conductivity) = operator
    coefficients = (; diagonal_coefficient, face_conductivity)
    compute_hydraulics!(state, grid, hydrology, soil)
    fields = get_fields(state, hydrology, strat, bgc)
    launch!(grid, XYZ, compute_implicit_water_flow_coefficients_kernel!, coefficients, fields, hydrology, strat, bgc)
    compute_implicit_water_flow_boundary_coefficients!(operator.boundary, state, grid, fields, hydrology)
    launch!(grid, XYZ, compute_implicit_water_flow_rhs_kernel!, rhs, fields, diagonal_coefficient, explicit_saturation, operator.boundary, strat, bgc, Δt)
    return nothing
end

"""
    compute_implicit_water_flow_boundary_coefficients!(boundary, state, grid, fields, hydrology)

Fill the coefficients and values of the [`ImplicitBoundaryFlux`](@ref) `boundary` of the implicit
Richards operator from the boundary conditions on `pressure_head` (evaluated with `state.inputs`, as in
the halo fill) and on `saturation_water_ice` (evaluated with the fields of `compute_z_bcs!`), with the
conductance `2 K_b / Δz_b` of the boundary cell
([`compute_implicit_water_flow_boundary_coefficients_xy!`](@ref)). A no-op for `boundary = nothing`.
"""
compute_implicit_water_flow_boundary_coefficients!(::Nothing, state, grid, args...) = nothing

function compute_implicit_water_flow_boundary_coefficients!(
        boundary::ImplicitBoundaryFlux, state, grid, fields,
        hydrology::SoilHydrology{NF, <:RichardsEq}
    ) where {NF}
    pressure_head_bcs = boundary_conditions_bottom_top(state.pressure_head)
    saturation_bcs = boundary_conditions_bottom_top(state.saturation_water_ice)
    # the fields of the saturation boundary conditions, as in `compute_boundary_conditions!`
    infiltration_field = hasproperty(state, :infiltration) ? (; infiltration = state.infiltration) : (;)
    saturation_fields = merge(fields, infiltration_field)
    launch!(
        grid, XY, compute_implicit_water_flow_boundary_coefficients_kernel!,
        boundary, state.clock, fields, state.saturation_water_ice, pressure_head_bcs, saturation_bcs, state.inputs, saturation_fields
    )
    return nothing
end

"""
    $TYPEDSIGNATURES

Update `saturation_water_ice` conservatively from the solved pressure head
([`compute_implicit_saturation_update`](@ref)) and store the interior Darcy fluxes, and the realized
Darcy flux through boundary faces with a value condition on `pressure_head`, in `water_flux`
([`compute_implicit_water_flux`](@ref)).
"""
function implicit_update!(
        state, grid,
        hydrology::SoilHydrology{NF, <:RichardsEq},
        soil::AbstractSoil,
        operator::TridiagonalOperator,
        explicit_saturation, Δt
    ) where {NF}
    strat = get_stratigraphy(soil)
    bgc = get_biogeochemistry(soil)
    fields = get_fields(state, hydrology, strat, bgc)
    launch!(
        grid, XYZ, compute_implicit_saturation_update_kernel!,
        state.saturation_water_ice, fields, operator.face_conductivity, operator.boundary, explicit_saturation, strat, bgc, Δt
    )
    pressure_head_bcs = boundary_conditions_bottom_top(state.pressure_head)
    launch!(
        grid, XYZ, compute_implicit_water_flux_kernel!,
        state.water_flux, operator.face_conductivity, state.pressure_head, operator.boundary, pressure_head_bcs
    )
    return nothing
end

"""
    $TYPEDSIGNATURES

Apply the regular saturation–pressure [`closure!`](@ref) after the final iteration of the implicit step,
which routes the surface excess to `runoff` and moves the heat of the redistributed water, then update
the hydraulic conductivity.
"""
function implicit_closure!(
        state, grid,
        hydrology::SoilHydrology{NF, <:RichardsEq},
        soil::AbstractSoil,
        constants::PhysicalConstants,
        runoff::Optional{AbstractSurfaceRunoff},
        ::Iteration{name, target, true}
    ) where {NF, name, target}
    closure!(state, grid, get_closure(hydrology), hydrology, soil, runoff)
    compute_hydraulics!(state, grid, hydrology, soil)
    return nothing
end

"""
    $TYPEDSIGNATURES

Apply the saturation–pressure closure without its once-per-step effects after an intermediate iteration
of the implicit step ([`compute_saturation_closure!`](@ref) without runoff routing or heat transfer), since
every iteration restarts from the explicit stage, then update the hydraulic conductivity.
"""
function implicit_closure!(
        state, grid,
        hydrology::SoilHydrology{NF, <:RichardsEq},
        soil::AbstractSoil,
        constants::PhysicalConstants,
        runoff::Optional{AbstractSurfaceRunoff},
        ::Iteration{name, target, false}
    ) where {NF, name, target}
    compute_saturation_closure!(state, grid, get_closure(hydrology), hydrology, soil, nothing, nothing)
    compute_hydraulics!(state, grid, hydrology, soil)
    return nothing
end

# Kernel functions

"""
    $TYPEDSIGNATURES

Store the hydraulic conductivity (m/s) of the current iterate at face `i, j, k` in `face_conductivity`,
as in the explicit [`darcy_flux`](@ref).
"""
@propagate_inbounds function compute_implicit_conductivity!(
        face_conductivity, i, j, k, grid, fields,
        hydrology::SoilHydrology{NF, <:RichardsEq}
    ) where {NF}
    face_conductivity[i, j, k] = fields.hydraulic_conductivity[i, j, k]
    return nothing
end

"""
    $TYPEDSIGNATURES

Store the specific moisture capacity `C = ∂θ/∂ψ` (1/m) of the current iterate at cell `i, j, k` in
`diagonal_coefficient` ([`compute_specific_moisture_capacity`](@ref)), bounded below by
[`minimum_moisture_capacity`](@ref).
"""
@propagate_inbounds function compute_implicit_capacity!(
        diagonal_coefficient, i, j, k, grid, fields,
        hydrology::SoilHydrology{NF, <:RichardsEq},
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry
    ) where {NF}
    C = compute_specific_moisture_capacity(i, j, k, grid, fields, hydrology, strat, bgc)
    C_min = minimum_moisture_capacity(get_hydraulic_properties(hydrology))
    diagonal_coefficient[i, j, k] = max(C, C_min)
    return nothing
end

"""
    $TYPEDSIGNATURES

Store the capacity ([`compute_implicit_capacity!`](@ref)) and face conductivity
([`compute_implicit_conductivity!`](@ref)) at `i, j, k` in `out`.
"""
@propagate_inbounds function compute_implicit_water_flow_coefficients!(
        out, i, j, k, grid, fields,
        hydrology::SoilHydrology{NF, <:RichardsEq},
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry
    ) where {NF}
    compute_implicit_capacity!(out.diagonal_coefficient, i, j, k, grid, fields, hydrology, strat, bgc)
    compute_implicit_conductivity!(out.face_conductivity, i, j, k, grid, fields, hydrology)
    return nothing
end

"""
    $TYPEDSIGNATURES

Store the coefficients and values of the implicit boundary fluxes of the Richards operator for column
`i, j` in `boundary` ([`compute_implicit_boundary_coefficient!`](@ref)), with the conductance
`λ_b = 2 K_b / Δz_b` between the boundary cell and the boundary face, where `K_b` is the hydraulic
conductivity of the boundary cell at the current iterate, i.e. the `hydraulic_conductivity` at the
boundary face (see [`compute_face_hydraulic_conductivity`](@ref)), and `Δz_b` the thickness of the
boundary cell. `pressure_head_bcs` and `saturation_bcs` are the `(bottom, top)` boundary conditions on
`pressure_head` and `saturation_water_ice`, evaluated with `inputs` and `saturation_fields`, respectively.
"""
@propagate_inbounds function compute_implicit_water_flow_boundary_coefficients_xy!(
        boundary, i, j, grid, clock, fields, saturation_water_ice, pressure_head_bcs, saturation_bcs, inputs, saturation_fields
    )
    ground_grid = ground_domain(grid)
    Nz = size(ground_grid, 3)
    K_bottom = fields.hydraulic_conductivity[i, j, 1]
    K_top = fields.hydraulic_conductivity[i, j, Nz + 1]
    conductance_bottom = 2 * K_bottom / Δzᵃᵃᶜ(i, j, 1, ground_grid)
    conductance_top = 2 * K_top / Δzᵃᵃᶜ(i, j, Nz, ground_grid)
    compute_implicit_boundary_coefficient!(
        boundary, i, j, ground_grid, clock, BoundaryConditions.Bottom(),
        pressure_head_bcs.bottom, saturation_bcs.bottom, saturation_water_ice, inputs, saturation_fields, conductance_bottom
    )
    compute_implicit_boundary_coefficient!(
        boundary, i, j, ground_grid, clock, BoundaryConditions.Top(),
        pressure_head_bcs.top, saturation_bcs.top, saturation_water_ice, inputs, saturation_fields, conductance_top
    )
    return nothing
end

"""
    $TYPEDSIGNATURES

Right-hand side `C Ψᵐ - φ (ξᵐ - ξ⁺)` at `i, j, k`, with `C = diagonal_coefficient` and
`ξ⁺ = explicit_saturation`, plus the inhomogeneity of the implicit boundary fluxes of `boundary` in the
boundary rows ([`compute_implicit_linear_rhs`](@ref)).
"""
@propagate_inbounds function compute_implicit_water_flow_rhs(
        i, j, k, grid, fields, diagonal_coefficient, explicit_saturation, boundary,
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry,
        Δt
    )
    ∂θ∂Ψ = diagonal_coefficient[i, j, k]
    Ψ = fields.pressure_head[i, j, k]
    ξ = fields.saturation_water_ice[i, j, k]
    ξ⁺ = explicit_saturation[i, j, k]
    φ = porosity(i, j, k, grid, fields, strat, bgc)
    boundary_rhs = compute_implicit_linear_rhs(i, j, k, ground_domain(grid), boundary, Δt)
    return ∂θ∂Ψ * Ψ - φ * (ξ - ξ⁺) + boundary_rhs
end

"""
    $TYPEDSIGNATURES

Saturation `ξ = ξ⁺ + Δt (Q_diff + Q_bnd) / φ` at `i, j, k`, with `Q_diff = ∂z(K ∂z Ψ)` (1/s) through the
interior faces ([`compute_implicit_diffusion_tendency`](@ref)), the implicit boundary fluxes `Q_bnd` of
`boundary` ([`compute_implicit_linear_tendency`](@ref)), `ξ⁺ = explicit_saturation`, and
`K = face_conductivity`.
"""
@propagate_inbounds function compute_implicit_saturation_update(
        i, j, k, grid, fields, face_conductivity, boundary, explicit_saturation,
        strat::AbstractStratigraphy,
        bgc::AbstractSoilBiogeochemistry,
        Δt
    )
    ground_grid = ground_domain(grid)
    Q_diff = compute_implicit_diffusion_tendency(i, j, k, ground_grid, face_conductivity, fields.pressure_head)
    Q_bnd = compute_implicit_linear_tendency(i, j, k, ground_grid, boundary, fields.pressure_head)
    φ = porosity(i, j, k, grid, fields, strat, bgc)
    ξ⁺ = explicit_saturation[i, j, k]
    ξ = ξ⁺ + Δt * (Q_diff + Q_bnd) / φ
    return ξ
end

"""
    $TYPEDSIGNATURES

Darcy flux `q = -K ∂z Ψ` (m/s, positive upward) at face `i, j, k` of the implicit update, with
`K = face_conductivity`, for the interior faces. At a boundary face (`k = 1` or `k = Nz + 1`), the
realized implicit flux ([`compute_implicit_boundary_flux`](@ref)) if the face has a value condition in
`pressure_head_bcs`, and the current `water_flux` (from `tⁿ`) otherwise
([`compute_implicit_boundary_water_flux`](@ref)).
"""
@propagate_inbounds function compute_implicit_water_flux(i, j, k, grid, water_flux, face_conductivity, pressure_head, boundary, pressure_head_bcs::NamedTuple)
    ground_grid = ground_domain(grid)
    Nz = size(ground_grid, 3)
    q_interior = -face_conductivity[i, j, k] * ∂zᵃᵃᶠ(i, j, k, ground_grid, pressure_head)
    # current flux through face k, kept at boundary faces without a value condition
    q_current = water_flux[i, j, k]
    q_bottom = compute_implicit_boundary_flux(i, j, ground_grid, boundary, BoundaryConditions.Bottom(), pressure_head)
    q_top = compute_implicit_boundary_flux(i, j, ground_grid, boundary, BoundaryConditions.Top(), pressure_head)
    q_bottom_face = compute_implicit_boundary_water_flux(pressure_head_bcs.bottom, q_current, q_bottom)
    q_top_face = compute_implicit_boundary_water_flux(pressure_head_bcs.top, q_current, q_top)
    return ifelse(k == 1, q_bottom_face, ifelse(k == Nz + 1, q_top_face, q_interior))
end

"""
    compute_implicit_boundary_water_flux(bc, current_flux, implicit_flux)

Darcy flux through a boundary face after the implicit update, given the boundary condition `bc` on
`pressure_head` at that face: the realized `implicit_flux` for a value condition, whose flux the
implicit operator carries, and the `current_flux` (from `tⁿ`) otherwise.
"""
@inline compute_implicit_boundary_water_flux(bc, current_flux, implicit_flux) = current_flux
@inline compute_implicit_boundary_water_flux(::BoundaryCondition{<:Value}, current_flux, implicit_flux) = implicit_flux

# Kernels

# Each cell writes its lower face; the top cell also writes the top face Nz + 1.
@kernel inbounds = true function compute_implicit_water_flux_kernel!(water_flux, grid, face_conductivity, pressure_head, boundary, pressure_head_bcs)
    i, j, k = @index(Global, NTuple)
    Nz = size(ground_domain(grid), 3)
    water_flux[i, j, k] = compute_implicit_water_flux(i, j, k, grid, water_flux, face_conductivity, pressure_head, boundary, pressure_head_bcs)
    k_top = ifelse(k == Nz, Nz + 1, k)
    water_flux[i, j, k_top] = compute_implicit_water_flux(i, j, k_top, grid, water_flux, face_conductivity, pressure_head, boundary, pressure_head_bcs)
end

@kernel inbounds = true function compute_implicit_water_flow_boundary_coefficients_kernel!(boundary, grid, args...)
    i, j = @index(Global, NTuple)
    compute_implicit_water_flow_boundary_coefficients_xy!(boundary, i, j, grid, args...)
end

@kernel inbounds = true function compute_implicit_water_flow_coefficients_kernel!(out, grid, fields, args...)
    i, j, k = @index(Global, NTuple)
    compute_implicit_water_flow_coefficients!(out, i, j, k, grid, fields, args...)
end

@kernel inbounds = true function compute_implicit_water_flow_rhs_kernel!(rhs, grid, fields, diagonal_coefficient, explicit_saturation, boundary, strat, bgc, Δt)
    i, j, k = @index(Global, NTuple)
    rhs[i, j, k] = compute_implicit_water_flow_rhs(i, j, k, grid, fields, diagonal_coefficient, explicit_saturation, boundary, strat, bgc, Δt)
end

@kernel inbounds = true function compute_implicit_saturation_update_kernel!(saturation_water_ice, grid, fields, face_conductivity, boundary, explicit_saturation, strat, bgc, Δt)
    i, j, k = @index(Global, NTuple)
    saturation_water_ice[i, j, k] = compute_implicit_saturation_update(i, j, k, grid, fields, face_conductivity, boundary, explicit_saturation, strat, bgc, Δt)
end
