"""
    $TYPEDEF

Base type for the linearized operator of a model's implicitly integrated prognostic variables.
An operator owns its working state (coefficient fields and linear solver), is filled by
[`linearize!`](@ref), and is solved by [`solve!`](@ref) in each solver iteration. Operators of several
variables either compose per-variable operators (e.g. [`SplitOperator`](@ref)) or couple them. They are
allocated by [`implicit_operator`](@ref) at `initialize` and stored in the timestepper's cache (e.g.
[`BackwardEulerCache`](@ref)).
"""
abstract type AbstractLinearOperator end

# Operator splitting

"""
    $TYPEDEF

Composite [`AbstractLinearOperator`](@ref) for operator splitting: `operators` holds per-variable
operators keyed by prognostic variable name, in solve order. The model sets this order in
[`implicit_operator`](@ref); e.g. [`SoilModel`](@ref) and [`LandModel`](@ref) solve
`saturation_water_ice` before `internal_energy`. Solvers apply their single-variable iteration to each
component in turn (see [`Picard`](@ref)). Not exported.

```jldoctest
julia> grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.1, N = 4));

julia> operator = Terrarium.SplitOperator((b = TridiagonalOperator(ground_domain(grid)), a = TridiagonalOperator(ground_domain(grid))));

julia> keys(operator.operators)
(:b, :a)
```

Properties:
$(TYPEDFIELDS)
"""
struct SplitOperator{Operators <: NamedTuple} <: AbstractLinearOperator
    "Per-variable operators, keyed by prognostic variable name, in the order in which they are applied"
    operators::Operators
end

# Variable names of a `SplitOperator` in solve order, as a compile-time constant.
@inline split_variable_names(::SplitOperator{<:NamedTuple{names}}) where {names} = names

# Pointwise diagonal operator

"""
    $TYPEDEF

Diagonal [`AbstractLinearOperator`](@ref) for implicit terms without spatial coupling, e.g. the meltwater
outflow of a single-layer snowpack. Each row of the system reads `D ϕ = rhs`, with the lagged diagonal `D`
in `diagonal`, so that [`solve!`](@ref) is a pointwise division. The `diagonal` field is allocated at the
location of the field the system is solved for.

```jldoctest
julia> grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.1, N = 4));

julia> operator = DiagonalOperator(Field{Center, Center, Nothing}(ground_domain(grid)));

julia> size(operator.diagonal)
(1, 1, 1)
```

Properties:
$(TYPEDFIELDS)
"""
struct DiagonalOperator{Diagonal} <: AbstractLinearOperator
    "Lagged diagonal `D`, at the location of the field it is solved for"
    diagonal::Diagonal
end

"""
    solve!(target, operator::DiagonalOperator, rhs, Δt, args...)

Solve the system of `operator` for `target` with right-hand side `rhs`, `target = rhs / D` pointwise.
"""
function solve!(target, operator::DiagonalOperator, rhs, Δt, args...)
    launch!(target.grid, XYZ, solve_diagonal_kernel!, target, operator.diagonal, rhs)
    return nothing
end

function solve!(target::Field{<:Any, <:Any, Nothing}, operator::DiagonalOperator, rhs, Δt, args...)
    launch!(target.grid, XY, solve_diagonal_xy_kernel!, target, operator.diagonal, rhs)
    return nothing
end

@kernel inbounds = true function solve_diagonal_kernel!(target, grid, diagonal, rhs)
    i, j, k = @index(Global, NTuple)
    target[i, j, k] = rhs[i, j, k] / diagonal[i, j, k]
end

@kernel inbounds = true function solve_diagonal_xy_kernel!(target, grid, diagonal, rhs)
    i, j = @index(Global, NTuple)
    target[i, j, end] = rhs[i, j, end] / diagonal[i, j, end]
end

# Implicit boundary fluxes of a tridiagonal operator

"""
    $TYPEDEF

Per-face data of the implicit boundary fluxes of a [`TridiagonalOperator`](@ref) for the closure
variable `ϕ`. At each boundary face, the implicit part of the flux *out of* the column is

    F_imp = λ (ϕ_b - ϕ_bc),

with the nonnegative `coefficient` `λ` (flux per unit of `ϕ`, e.g. W/m²/K for heat conduction and 1/s for
Richards flow), the boundary-cell value `ϕ_b` (`ϕ_Nz` at the top, `ϕ_1` at the bottom), and the reference
`value` `ϕ_bc`. A value boundary condition on `ϕ` has `λ = 2 κ_b / Δz_b` (the conductance between the
boundary cell and the face) and `ϕ_bc` the prescribed value; a linearized flux `F = F_e + λ ϕ_b` (an
Oceananigans IMEX flux condition) has `ϕ_bc = 0`, since its explicit part `F_e` enters the explicit
stage. Both fields are `NamedTuple`s `(top, bottom)` of `Field{Center, Center, Nothing}` on the grid of
the operator, filled by the process [`linearize!`](@ref) hooks (see
[`compute_implicit_boundary_coefficient!`](@ref)). Not exported.

```jldoctest
julia> grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.1, N = 4));

julia> boundary = Terrarium.ImplicitBoundaryFlux(ground_domain(grid));

julia> keys(boundary.coefficient), size(boundary.value.top)
((:top, :bottom), (1, 1, 1))
```

Properties:
$(TYPEDFIELDS)
"""
struct ImplicitBoundaryFlux{Coefficients <: NamedTuple, Values <: NamedTuple}
    "Nonnegative coefficients `λ` of the implicit boundary fluxes, `(top, bottom)`"
    coefficient::Coefficients

    "Reference values `ϕ_bc` of the implicit boundary fluxes, `(top, bottom)`"
    value::Values
end

"""
    $TYPEDSIGNATURES

Allocate an [`ImplicitBoundaryFlux`](@ref) with zero coefficients and values on `grid`.
"""
function ImplicitBoundaryFlux(grid::AbstractGrid)
    coefficient = (top = Field{Center, Center, Nothing}(grid), bottom = Field{Center, Center, Nothing}(grid))
    value = (top = Field{Center, Center, Nothing}(grid), bottom = Field{Center, Center, Nothing}(grid))
    return ImplicitBoundaryFlux(coefficient, value)
end

Adapt.@adapt_structure ImplicitBoundaryFlux

# Field of the `(top, bottom)` named tuple `fields` at the boundary `side`.
@inline boundary_side_field(fields::NamedTuple, ::BoundaryConditions.Top) = fields.top
@inline boundary_side_field(fields::NamedTuple, ::BoundaryConditions.Bottom) = fields.bottom

# Batched vertical tridiagonal operator

"""
    $TYPEDEF

Marker passed as the `lower_diagonal` of the `BatchedTridiagonalSolver` of a [`TridiagonalOperator`](@ref);
its values come from `Oceananigans.Solvers.get_coefficient`.
"""
struct ImplicitDiffusionLowerDiagonal end

"""
    $TYPEDEF

Marker passed as the `diagonal` of the `BatchedTridiagonalSolver` of a [`TridiagonalOperator`](@ref);
its values come from `Oceananigans.Solvers.get_coefficient`.
"""
struct ImplicitDiffusionDiagonal end

"""
    $TYPEDEF

Marker passed as the `upper_diagonal` of the `BatchedTridiagonalSolver` of a [`TridiagonalOperator`](@ref);
its values come from `Oceananigans.Solvers.get_coefficient`.
"""
struct ImplicitDiffusionUpperDiagonal end

"""
    $TYPEDEF

Batched vertical tridiagonal [`AbstractLinearOperator`](@ref) for implicit vertical diffusion and,
optionally, first-order upwind advection, with one system per column. Row `k` of the system for the
closure variable `ϕ` reads

    C_k ϕ_k - Δt [∂z(κ ∂z ϕ)]_k + Δt [∂z(u ϕ_up)]_k - Δt L_k ϕ_k = rhs_k,

the finite-volume discretization of a backward Euler step of `C ∂ϕ/∂t = ∂z(κ ∂z ϕ) - ∂z(u ϕ)` (see the
derivation of the coefficients in [Tridiagonal operator](@ref)), with the lagged capacity `C` in `diagonal_coefficient` (e.g. the apparent heat capacity, or `∂θ/∂ψ`
for Richards flow), the lagged face conductivity `κ` in `face_conductivity` (thermal or hydraulic
conductivity), the optional advective face velocity `u` in `face_velocity`, and the optional linear
coefficient `L` ([`compute_implicit_linear_coefficient`](@ref)). `u` is in units of capacity times
velocity, so that `u ϕ_up` is the advective flux; e.g. `u = C_w j_w` (W/m²/K) for the heat carried by
the vertical water flux `j_w` (m/s), with `C_w` the volumetric heat capacity of water. `ϕ_up` is the value in the
upwind cell of the face, which keeps the system an M-matrix for any `u`. `face_velocity` is `nothing`
for operators without advection, and the advective terms then vanish by dispatch
([`compute_implicit_face_velocity`](@ref)). Diffusive fluxes and advective inflow through the two
boundary faces of the column are masked and enter through the right-hand side; advective outflow
through the boundary faces (upwind value of the boundary cell itself) is part of the operator, so a
boundary cell cannot lose more than its content.

Fluxes through the boundary faces that are affine in the boundary-cell value of `ϕ` (a value boundary
condition on `ϕ`, or a linearized flux) are carried by the optional `boundary` field, an
[`ImplicitBoundaryFlux`](@ref) with the implicit flux out of the column `F_imp = λ (ϕ_b - ϕ_bc)` at each
boundary face. They enter the system through the linear coefficient `L` of the two boundary rows
([`compute_implicit_linear_coefficient`](@ref)), so that row `Nz` gains `Δt λ_top / Δz_Nz` on the
diagonal and `Δt λ_top ϕ_bc,top / Δz_Nz` on the right-hand side
([`compute_implicit_linear_rhs`](@ref)), and row 1 likewise with `λ_bottom` and `Δz_1`. Since `λ ≥ 0`,
the system stays an M-matrix. `boundary` is `nothing` for operators without implicit boundary fluxes,
and all boundary terms then vanish by dispatch.

Properties:
$(TYPEDFIELDS)
"""
struct TridiagonalOperator{Solver, DiagonalCoefficient, FaceDiffusivity, FaceVelocity, Boundary} <: AbstractLinearOperator
    "Batched tridiagonal solver with `ImplicitDiffusion*Diagonal` marker coefficients"
    tridiagonal_solver::Solver

    "Lagged capacity `C` (Center, Center, Center)"
    diagonal_coefficient::DiagonalCoefficient

    "Lagged face conductivity `κ` (Center, Center, Face)"
    face_conductivity::FaceDiffusivity

    "Lagged advective face velocity `u` (Center, Center, Face), or `nothing` without advection"
    face_velocity::FaceVelocity

    "Implicit boundary fluxes ([`ImplicitBoundaryFlux`](@ref)), or `nothing` without implicit boundary fluxes"
    boundary::Boundary
end

"""
    $TYPEDSIGNATURES

Allocate a [`TridiagonalOperator`](@ref) on `grid`, typically `ground_domain(get_grid(model))`. With
`advection = true`, also allocate a `face_velocity` field; otherwise it is `nothing`. With
`boundary = true`, also allocate an [`ImplicitBoundaryFlux`](@ref) for affine fluxes through the boundary
faces; otherwise `boundary` is `nothing`.

```jldoctest
julia> grid = ColumnGrid(CPU(), Float64, UniformSpacing(Δz = 0.1, N = 4));

julia> operator = TridiagonalOperator(ground_domain(grid));

julia> size(operator.diagonal_coefficient)
(1, 1, 4)

julia> isnothing(operator.face_velocity)
true

julia> size(TridiagonalOperator(ground_domain(grid); advection = true).face_velocity)
(1, 1, 5)

julia> isnothing(operator.boundary)
true

julia> TridiagonalOperator(ground_domain(grid); boundary = true).boundary isa Terrarium.ImplicitBoundaryFlux
true
```
"""
function TridiagonalOperator(grid::AbstractGrid; advection::Bool = false, boundary::Bool = false)
    diagonal_coefficient = Field{Center, Center, Center}(grid)
    face_conductivity = Field{Center, Center, Face}(grid)
    face_velocity = advection ? Field{Center, Center, Face}(grid) : nothing
    boundary_flux = boundary ? ImplicitBoundaryFlux(grid) : nothing
    tridiagonal_solver = BatchedTridiagonalSolver(
        grid;
        lower_diagonal = ImplicitDiffusionLowerDiagonal(),
        diagonal = ImplicitDiffusionDiagonal(),
        upper_diagonal = ImplicitDiffusionUpperDiagonal(),
    )
    return TridiagonalOperator(tridiagonal_solver, diagonal_coefficient, face_conductivity, face_velocity, boundary_flux)
end

# Tridiagonal coefficients, following Oceananigans' `ivd_*_diagonal` construction

"""
    $TYPEDSIGNATURES

Upper diagonal of row `k`, `upper_k = -Δt κ_{k+½} / (Δz^c_k Δz^f_{k+½})`, zero at the top (`k = Nz`).
"""
@propagate_inbounds function compute_implicit_diffusion_upper_diagonal(i, j, k, grid, face_conductivity, Δt)
    Nz = size(grid, 3)
    κ = face_conductivity[i, j, k + 1]
    upper = -Δt * κ / (Δzᵃᵃᶜ(i, j, k, grid) * Δzᵃᵃᶠ(i, j, k + 1, grid))
    return ifelse(k == Nz, zero(upper), upper)
end

"""
    $TYPEDSIGNATURES

Lower diagonal at index `k′`, which multiplies `ϕ_{k′}` in row `k = k′ + 1` (the
`BatchedTridiagonalSolver` convention): `lower_{k′} = -Δt κ_{k-½} / (Δz^c_k Δz^f_{k-½})`, zero at the
bottom (`k = 1`).
"""
@propagate_inbounds function compute_implicit_diffusion_lower_diagonal(i, j, k′, grid, face_conductivity, Δt)
    k = k′ + 1
    κ = face_conductivity[i, j, k]
    lower = -Δt * κ / (Δzᵃᵃᶜ(i, j, k, grid) * Δzᵃᵃᶠ(i, j, k, grid))
    return ifelse(k == 1, zero(lower), lower)
end

"""
    compute_implicit_face_velocity(i, j, k, grid, face_velocity)

Advective face velocity `u` at face `i, j, k` of a [`TridiagonalOperator`](@ref): `face_velocity`, or
`zero(grid)` if it is `nothing` (pure diffusion).
"""
@propagate_inbounds compute_implicit_face_velocity(i, j, k, grid, face_velocity) = face_velocity[i, j, k]

@inline compute_implicit_face_velocity(i, j, k, grid, ::Nothing) = zero(grid)

"""
    $TYPEDSIGNATURES

Upwind advection part of the upper diagonal of row `k`, `Δt min(u_{k+½}, 0) / Δz^c_k`: a downward
velocity through the upper face carries `ϕ_{k+1}` into cell `k`. Zero at the top (`k = Nz`).
"""
@propagate_inbounds function compute_implicit_advection_upper_diagonal(i, j, k, grid, face_velocity, Δt)
    Nz = size(grid, 3)
    u = compute_implicit_face_velocity(i, j, k + 1, grid, face_velocity)
    upper = Δt * min(u, zero(u)) / Δzᵃᵃᶜ(i, j, k, grid)
    return ifelse(k == Nz, zero(upper), upper)
end

"""
    $TYPEDSIGNATURES

Upwind advection part of the lower diagonal at index `k′` (row `k = k′ + 1`),
`-Δt max(u_{k-½}, 0) / Δz^c_k`: an upward velocity through the lower face carries `ϕ_{k-1}` into
cell `k`. Zero at the bottom (`k = 1`).
"""
@propagate_inbounds function compute_implicit_advection_lower_diagonal(i, j, k′, grid, face_velocity, Δt)
    k = k′ + 1
    u = compute_implicit_face_velocity(i, j, k, grid, face_velocity)
    lower = -Δt * max(u, zero(u)) / Δzᵃᵃᶜ(i, j, k, grid)
    return ifelse(k == 1, zero(lower), lower)
end

"""
    $TYPEDSIGNATURES

Upwind advection part of the main diagonal of row `k`,
`Δt (max(u_{k+½}, 0) - min(u_{k-½}, 0)) / Δz^c_k`, i.e. the outflow of `ϕ_k` through both faces,
including the boundary faces of the column. It is nonnegative, which with the nonpositive advective
off-diagonals keeps the system an M-matrix.
"""
@propagate_inbounds function compute_implicit_advection_diagonal(i, j, k, grid, face_velocity, Δt)
    u_upper = compute_implicit_face_velocity(i, j, k + 1, grid, face_velocity)
    u_lower = compute_implicit_face_velocity(i, j, k, grid, face_velocity)
    outflow = max(u_upper, zero(u_upper)) - min(u_lower, zero(u_lower))
    return Δt * outflow / Δzᵃᵃᶜ(i, j, k, grid)
end

"""
    compute_implicit_linear_coefficient(i, j, k, grid, args...)

Coefficient `L_k` (1/s) of an implicit linear term `L ϕ` in row `k`, e.g. a linear sink or a
linearized boundary flux; zero by default. `args` are the trailing arguments of [`solve!`](@ref) after
`Δt`, for dispatch; the first of them is the `boundary` of the [`TridiagonalOperator`](@ref). A nonzero
`L` must also enter the conservative update as `Δt L ϕ` (see [`compute_implicit_linear_tendency`](@ref)).
"""
@inline compute_implicit_linear_coefficient(i, j, k, grid, args...) = zero(grid)

"""
    compute_implicit_linear_coefficient(i, j, k, grid, boundary::ImplicitBoundaryFlux, args...)

Linear coefficient of the implicit boundary fluxes of `boundary` ([`ImplicitBoundaryFlux`](@ref)):
`L_k = -λ_top / Δz_Nz` in row `Nz`, `-λ_bottom / Δz_1` in row 1, and zero elsewhere, so that the
diagonal of both boundary rows gains `Δt λ / Δz ≥ 0`.
"""
@propagate_inbounds function compute_implicit_linear_coefficient(i, j, k, grid, boundary::ImplicitBoundaryFlux, args...)
    Nz = size(grid, 3)
    λ_top = boundary.coefficient.top[i, j, 1]
    λ_bottom = boundary.coefficient.bottom[i, j, 1]
    λ = ifelse(k == Nz, λ_top, zero(λ_top)) + ifelse(k == 1, λ_bottom, zero(λ_bottom))
    return -λ / Δzᵃᵃᶜ(i, j, k, grid)
end

"""
    compute_implicit_linear_rhs(i, j, k, grid, boundary, Δt)

Inhomogeneity of the implicit boundary fluxes of `boundary` in row `k` of the right-hand side of a
[`TridiagonalOperator`](@ref) system, `Δt λ_top ϕ_bc,top / Δz_Nz` in row `Nz` and
`Δt λ_bottom ϕ_bc,bottom / Δz_1` in row 1 (see [`ImplicitBoundaryFlux`](@ref)); zero elsewhere and for
`boundary = nothing`. Process right-hand-side kernel functions add it to accompany
[`compute_implicit_linear_coefficient`](@ref).
"""
@inline compute_implicit_linear_rhs(i, j, k, grid, ::Nothing, Δt) = zero(grid)

@propagate_inbounds function compute_implicit_linear_rhs(i, j, k, grid, boundary::ImplicitBoundaryFlux, Δt)
    Nz = size(grid, 3)
    F_top = boundary.coefficient.top[i, j, 1] * boundary.value.top[i, j, 1]
    F_bottom = boundary.coefficient.bottom[i, j, 1] * boundary.value.bottom[i, j, 1]
    F = ifelse(k == Nz, F_top, zero(F_top)) + ifelse(k == 1, F_bottom, zero(F_bottom))
    return Δt * F / Δzᵃᵃᶜ(i, j, k, grid)
end

"""
    compute_implicit_linear_tendency(i, j, k, grid, boundary, ϕ)

Rate of change of the conserved quantity in cell `k` due to the implicit boundary fluxes of `boundary`,
`L_k ϕ_k` plus the inhomogeneity: `-λ_top (ϕ_Nz - ϕ_bc,top) / Δz_Nz` for `k = Nz` and
`-λ_bottom (ϕ_1 - ϕ_bc,bottom) / Δz_1` for `k = 1` (see [`ImplicitBoundaryFlux`](@ref)); zero elsewhere
and for `boundary = nothing`. Added to the conservative updates next to
[`compute_implicit_diffusion_tendency`](@ref).
"""
@inline compute_implicit_linear_tendency(i, j, k, grid, ::Nothing, ϕ) = zero(grid)

@propagate_inbounds function compute_implicit_linear_tendency(i, j, k, grid, boundary::ImplicitBoundaryFlux, ϕ)
    Nz = size(grid, 3)
    F_top = compute_implicit_boundary_flux(i, j, grid, boundary, BoundaryConditions.Top(), ϕ)
    F_bottom = compute_implicit_boundary_flux(i, j, grid, boundary, BoundaryConditions.Bottom(), ϕ)
    # a top flux (positive upward) leaves the column, a bottom flux (positive upward) enters it
    Q = ifelse(k == 1, F_bottom, zero(F_bottom)) - ifelse(k == Nz, F_top, zero(F_top))
    return Q / Δzᵃᵃᶜ(i, j, k, grid)
end

"""
    compute_implicit_boundary_flux(i, j, grid, boundary, side, ϕ)

Realized implicit boundary flux (positive upward) through the boundary face `side` (Oceananigans' `Top()`
or `Bottom()`) of column `i, j` at the current value of `ϕ`: `λ_top (ϕ_Nz - ϕ_bc,top)` at the top, out of
the column, and `λ_bottom (ϕ_bc,bottom - ϕ_1)` at the bottom, into the column (see
[`ImplicitBoundaryFlux`](@ref)); zero for `boundary = nothing`. For a linearized flux, this is the
implicit part `λ ϕ_b` only; its explicit part is held by the boundary condition.
"""
@inline compute_implicit_boundary_flux(i, j, grid, ::Nothing, side, ϕ) = zero(grid)

@propagate_inbounds function compute_implicit_boundary_flux(i, j, grid, boundary::ImplicitBoundaryFlux, side::BoundaryConditions.Top, ϕ)
    Nz = size(grid, 3)
    λ = boundary.coefficient.top[i, j, 1]
    ϕ_bc = boundary.value.top[i, j, 1]
    return λ * (ϕ[i, j, Nz] - ϕ_bc)
end

@propagate_inbounds function compute_implicit_boundary_flux(i, j, grid, boundary::ImplicitBoundaryFlux, side::BoundaryConditions.Bottom, ϕ)
    λ = boundary.coefficient.bottom[i, j, 1]
    ϕ_bc = boundary.value.bottom[i, j, 1]
    return λ * (ϕ_bc - ϕ[i, j, 1])
end

"""
    $TYPEDSIGNATURES

Main diagonal of row `k`, `diag_k = C_k - lower_{k-1} - upper_k + a_k - Δt L_k`, with the diffusive
off-diagonals `lower` and `upper`, the upwind advection part `a_k`
([`compute_implicit_advection_diagonal`](@ref)), and `L_k` from
[`compute_implicit_linear_coefficient`](@ref) evaluated with the trailing `args`.
"""
@propagate_inbounds function compute_implicit_diffusion_diagonal(i, j, k, grid, face_conductivity, face_velocity, diagonal_coefficient, Δt, args...)
    C = diagonal_coefficient[i, j, k]
    upper = compute_implicit_diffusion_upper_diagonal(i, j, k, grid, face_conductivity, Δt)
    lower = compute_implicit_diffusion_lower_diagonal(i, j, k - 1, grid, face_conductivity, Δt)
    advection = compute_implicit_advection_diagonal(i, j, k, grid, face_velocity, Δt)
    L = compute_implicit_linear_coefficient(i, j, k, grid, args...)
    return C - lower - upper + advection - Δt * L
end

"""
    $TYPEDSIGNATURES

Diffusive tendency `[∂z(κ ∂z ϕ)]_k`, the rate of change of the conserved quantity from the diffusive
fluxes through the interior faces of cell `k` only (consistent with the masked coefficients), used for
the conservative update after each solve. Mirrors the explicit [`diffusive_heat_flux`](@ref) with the
lagged `face_conductivity`.
"""
@propagate_inbounds function compute_implicit_diffusion_tendency(i, j, k, grid, face_conductivity, ϕ)
    Nz = size(grid, 3)
    # diffusive fluxes κ ∂z ϕ through the lower (k) and upper (k + 1) faces of cell k
    F_lower = face_conductivity[i, j, k] * ∂zᵃᵃᶠ(i, j, k, grid, ϕ)
    F_upper = face_conductivity[i, j, k + 1] * ∂zᵃᵃᶠ(i, j, k + 1, grid, ϕ)
    # omit the boundary faces
    F_bottom = ifelse(k == 1, zero(F_lower), F_lower)
    F_top = ifelse(k == Nz, zero(F_upper), F_upper)
    return (F_top - F_bottom) / Δzᵃᵃᶜ(i, j, k, grid)
end

"""
    $TYPEDSIGNATURES

First-order upwind advective flux `u ϕ_up` through face `i, j, k`, with `ϕ_up` taken from the cell
below the face (`k - 1`) for `u > 0` and above it (`k`) otherwise, as in the coefficients of the
[`TridiagonalOperator`](@ref).
"""
@propagate_inbounds function compute_implicit_advective_flux(i, j, k, grid, face_velocity, ϕ)
    u = compute_implicit_face_velocity(i, j, k, grid, face_velocity)
    return max(u, zero(u)) * ϕ[i, j, k - 1] + min(u, zero(u)) * ϕ[i, j, k]
end

"""
    $TYPEDSIGNATURES

Advective tendency `-[∂z(u ϕ_up)]_k`, the rate of change of the conserved quantity from the upwind
fluxes ([`compute_implicit_advective_flux`](@ref)) through the faces of cell `k`, used for the
conservative update after each solve. Through the boundary faces of the column only the outflow
`u ϕ_k` is included; the inflow enters through the right-hand side. Zero
without advection (`face_velocity = nothing`).
"""
@propagate_inbounds function compute_implicit_advection_tendency(i, j, k, grid, face_velocity, ϕ)
    Nz = size(grid, 3)
    F_lower = compute_implicit_advective_flux(i, j, k, grid, face_velocity, ϕ)
    F_upper = compute_implicit_advective_flux(i, j, k + 1, grid, face_velocity, ϕ)
    # only the outflow through the boundary faces, downward at the bottom and upward at the top
    u_lower = compute_implicit_face_velocity(i, j, k, grid, face_velocity)
    u_upper = compute_implicit_face_velocity(i, j, k + 1, grid, face_velocity)
    ϕ_k = ϕ[i, j, k]
    F_bottom = ifelse(k == 1, min(u_lower, zero(u_lower)) * ϕ_k, F_lower)
    F_top = ifelse(k == Nz, max(u_upper, zero(u_upper)) * ϕ_k, F_upper)
    return (F_bottom - F_top) / Δzᵃᵃᶜ(i, j, k, grid)
end

@inline compute_implicit_advection_tendency(i, j, k, grid, ::Nothing, ϕ) = zero(grid)

# `@inbounds` here, as in Oceananigans' own `get_coefficient` methods: the solver kernel's `@inbounds`
# block does not reach this far, since the solver calls these through plain `@inline` functions
# (e.g. `pivot`). A bounds check left in a kernel is a throw path that Reactant cannot raise.
@inline Oceananigans.Solvers.get_coefficient(i, j, k, grid, ::ImplicitDiffusionLowerDiagonal, p, ::ZDirection, face_conductivity, face_velocity, diagonal_coefficient, Δt, args...) =
    @inbounds compute_implicit_diffusion_lower_diagonal(i, j, k, grid, face_conductivity, Δt) +
    compute_implicit_advection_lower_diagonal(i, j, k, grid, face_velocity, Δt)

@inline Oceananigans.Solvers.get_coefficient(i, j, k, grid, ::ImplicitDiffusionDiagonal, p, ::ZDirection, face_conductivity, face_velocity, diagonal_coefficient, Δt, args...) =
    @inbounds compute_implicit_diffusion_diagonal(i, j, k, grid, face_conductivity, face_velocity, diagonal_coefficient, Δt, args...)

@inline Oceananigans.Solvers.get_coefficient(i, j, k, grid, ::ImplicitDiffusionUpperDiagonal, p, ::ZDirection, face_conductivity, face_velocity, diagonal_coefficient, Δt, args...) =
    @inbounds compute_implicit_diffusion_upper_diagonal(i, j, k, grid, face_conductivity, Δt) +
    compute_implicit_advection_upper_diagonal(i, j, k, grid, face_velocity, Δt)

"""
    solve!(target, operator::TridiagonalOperator, rhs, Δt, args...)

Solve the system of `operator` for `target` with right-hand side `rhs` (one Thomas sweep per column).
The `boundary` of `operator` ([`ImplicitBoundaryFlux`](@ref) or `nothing`) and the trailing `args` are
passed on to [`compute_implicit_linear_coefficient`](@ref).
"""
function solve!(target, operator::TridiagonalOperator, rhs, Δt, args...)
    (; tridiagonal_solver, face_conductivity, face_velocity, diagonal_coefficient, boundary) = operator
    Oceananigans.Solvers.solve!(target, tridiagonal_solver, rhs, face_conductivity, face_velocity, diagonal_coefficient, Δt, boundary, args...)
    return nothing
end

# Implicit boundary coefficients from the boundary conditions

"""
    compute_implicit_boundary_coefficient!(boundary, i, j, grid, clock, side, target_bc, prognostic_bc, prognostic, target_fields, prognostic_fields, conductance)

Store the coefficient `λ` and the reference value `ϕ_bc` of the implicit flux through the boundary face
`side` (Oceananigans' `Top()` or `Bottom()`) of column `i, j` in the [`ImplicitBoundaryFlux`](@ref)
`boundary` ([`compute_implicit_boundary_terms`](@ref)), from the boundary condition `target_bc` of the
closure variable that the operator is solved for (e.g. `temperature`) and the boundary condition
`prognostic_bc` of the prognostic variable (e.g. `internal_energy`, whose field is `prognostic`).
`target_fields` and `prognostic_fields` are the fields with which the two conditions are evaluated
(those of the halo fill and of `compute_z_bcs!`, respectively), and `conductance` (`2 κ_b / Δz_b`) is
supplied by the process. A no-op for `boundary = nothing`.
"""
@inline compute_implicit_boundary_coefficient!(::Nothing, i, j, grid, clock, side, args...) = nothing

@propagate_inbounds function compute_implicit_boundary_coefficient!(
        boundary::ImplicitBoundaryFlux, i, j, grid, clock, side, target_bc, prognostic_bc, prognostic, target_fields, prognostic_fields, conductance
    )
    λ, ϕ_bc = compute_implicit_boundary_terms(i, j, grid, clock, side, target_bc, prognostic_bc, prognostic, target_fields, prognostic_fields, conductance)
    boundary_side_field(boundary.coefficient, side)[i, j, 1] = λ
    boundary_side_field(boundary.value, side)[i, j, 1] = ϕ_bc
    return nothing
end

"""
    compute_implicit_boundary_terms(i, j, grid, clock, side, target_bc, prognostic_bc, prognostic, target_fields, prognostic_fields, conductance)

Coefficient `λ ≥ 0` and reference value `ϕ_bc` of the implicit flux `λ (ϕ_b - ϕ_bc)` out of the column
through the boundary face `side` (see [`compute_implicit_boundary_coefficient!`](@ref) for the
arguments), by dispatch on the two boundary conditions of the face:

- a value condition `target_bc::BoundaryCondition{<:Value}` on the closure variable: `λ = conductance`
  and `ϕ_bc` the prescribed value at the clock of the step;
- an Oceananigans IMEX flux condition `prognostic_bc` (the `IEFBC` alias) on the prognostic variable:
  `λ = max(λ_I, 0)` with `λ_I` its `implicit_flux_coefficient`, negated at the bottom (where a positive
  upward flux enters the column), and `ϕ_bc = 0`, since its explicit part enters the explicit stage. In
  Terrarium, the linearized flux `F_e + λ_I ϕ_b` is in the boundary-cell value `ϕ_b` of the closure
  variable;
- any other pair: `λ = 0` and `ϕ_bc = 0`.

A value condition together with an IMEX flux condition on the same face is rejected on the host
([`implicit_boundary_flux_required`](@ref)); its method here returns the terms of the value condition.
"""
@inline compute_implicit_boundary_terms(i, j, grid, clock, side, target_bc, prognostic_bc, args...) = (zero(grid), zero(grid))

@propagate_inbounds function compute_implicit_boundary_terms(
        i, j, grid, clock, side, target_bc::BoundaryCondition{<:Value}, prognostic_bc, prognostic, target_fields, prognostic_fields, conductance
    )
    ϕ_bc = getbc(target_bc, i, j, grid, clock, target_fields)
    return conductance, convert(typeof(conductance), ϕ_bc)
end

@propagate_inbounds function compute_implicit_boundary_terms(
        i, j, grid, clock, side, target_bc, prognostic_bc::IEFBC, prognostic, target_fields, prognostic_fields, conductance
    )
    k = boundary_cell_index(grid, side)
    λ = implicit_flux_coefficient(prognostic_bc, side, i, j, k, grid, prognostic, clock, prognostic_fields)
    λ_out = convert(typeof(conductance), outward_flux_sign(side) * λ)
    return max(λ_out, zero(λ_out)), zero(λ_out)
end

# unreachable (rejected on the host), defined to resolve the ambiguity
@propagate_inbounds function compute_implicit_boundary_terms(
        i, j, grid, clock, side, target_bc::BoundaryCondition{<:Value}, prognostic_bc::IEFBC, prognostic, target_fields, prognostic_fields, conductance
    )
    ϕ_bc = getbc(target_bc, i, j, grid, clock, target_fields)
    return conductance, convert(typeof(conductance), ϕ_bc)
end

# Index of the boundary cell adjacent to the boundary face `side`.
@inline boundary_cell_index(grid, ::BoundaryConditions.Top) = size(grid, 3)
@inline boundary_cell_index(grid, ::BoundaryConditions.Bottom) = 1

# Sign that turns a flux (positive upward) through the boundary face `side` into a flux out of the column.
@inline outward_flux_sign(::BoundaryConditions.Top) = 1
@inline outward_flux_sign(::BoundaryConditions.Bottom) = -1

"""
    $TYPEDSIGNATURES

Validate the boundary conditions of an implicitly integrated variable on the host and return whether
its [`TridiagonalOperator`](@ref) needs an [`ImplicitBoundaryFlux`](@ref), i.e. whether a boundary face
has a value condition in `target_bcs` (the boundary conditions of the closure variable `target`, e.g.
`temperature`) or an Oceananigans IMEX flux condition in `prognostic_bcs` (those of the prognostic
variable `prognostic`, e.g. `internal_energy`). Throws an `ArgumentError` for a value condition and an
IMEX flux condition on the same face, for an IMEX flux condition without an explicit implicit coefficient
(whose Patankar split `λ = F / ϕ_b` is meaningless for a closure variable that changes sign, e.g. a
temperature in °C), and for a mixed (Robin) condition on the closure variable.
"""
function implicit_boundary_flux_required(target::Symbol, target_bcs, prognostic::Symbol, prognostic_bcs)
    required = false
    for side in (:top, :bottom)
        target_bc = getproperty(target_bcs, side)
        prognostic_bc = getproperty(prognostic_bcs, side)
        value = target_bc isa BoundaryCondition{<:Value}
        imex = prognostic_bc isa IEFBC
        value && imex && throw(
            ArgumentError(
                "a value boundary condition on `$target` and an IMEX flux boundary condition on `$prognostic` were both given at the $side boundary; only one implicit flux per boundary face is supported"
            )
        )
        imex && !(prognostic_bc.condition isa IMEXFlux) && throw(
            ArgumentError(
                "the IMEX flux boundary condition on `$prognostic` at the $side boundary has no implicit coefficient; pass both parts, `IMEXFluxBoundaryCondition(explicit_flux, implicit_coefficient)`, since the split chosen by the condition is not defined for `$target`"
            )
        )
        target_bc isa BoundaryCondition{<:Mixed} && throw(
            ArgumentError(
                "mixed boundary conditions on `$target` (found at the $side boundary) are not supported when `$prognostic` is integrated implicitly; use a value, gradient, or flux boundary condition, or an explicit timestepper"
            )
        )
        required |= value | imex
    end
    return required
end
