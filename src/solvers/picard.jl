# Picard (lagged-coefficient) solver of implicit time steps: `implicit_step!` for a `SplitOperator` (operator
# splitting), for a `BlockOperator` (variables iterated together), and for a single variable (fixed number of
# Picard iterations over the process hooks).

"""
    $TYPEDEF

Picard (fixed-point) solver for the implicit system of a timestepper such as
[`BackwardEuler`](@ref). Each iteration linearizes the implicit operator of a prognostic variable at the
latest iterate ([`linearize!`](@ref)), solves the linear system for the closure variable (e.g.
temperature) with [`solve!`](@ref), which dispatches on the [`AbstractLinearOperator`](@ref) (e.g. a
batched tridiagonal solve for a [`TridiagonalOperator`](@ref)), updates the conserved variable
conservatively ([`implicit_update!`](@ref)), and re-evaluates the closure
([`implicit_closure!`](@ref)). The solver is generic over the operator; the process-specific parts are
the hooks, which the model forwards to the process that owns the variable.

The iteration is a fixed-point iteration `uⁿ⁺¹ᵐ⁺¹ = g(uⁿ⁺¹ᵐ)` on the nonlinear system of the implicit step, where
`g(v)` is the solution of the linear system with the coefficients evaluated (lagged) at `v`, starting from
`uⁿ⁺¹⁰ = uⁿ`; a fixed point `u = g(u)` solves the nonlinear system. A single iteration (`iterations = 1`) is
the linearly implicit scheme used by most land surface models [bonanClimateChangeTEMSoilMoisture2019](@cite).
The default of two iterations substantially reduces the lagged-coefficient error near freezing fronts and
is the minimum recommended for the modified Picard iteration of the Richards equation
[CeliaEtAl1990](@cite).

Properties:
$(TYPEDFIELDS)

# References

* [CeliaEtAl1990](@cite) Celia et al., Water Resources Research 26, 1483–1496 (1990)
* [bonanClimateChangeTEMSoilMoisture2019](@cite) Bonan, Climate Change and Terrestrial Ecosystem Modeling, Cambridge University Press (2019)
"""
struct Picard <: AbstractImplicitSolver
    "Number of Picard iterations (linearizations and linear solves) per implicit step"
    iterations::Int
end

"""
    $TYPEDSIGNATURES

Construct a [`Picard`](@ref) solver. `NF` is accepted for consistency with other timestepping
constructors; the solver holds no floating-point parameters. `iterations` must be at least one.

```jldoctest
julia> Picard(Float32).iterations
2

julia> Picard(Float32; iterations = 3).iterations
3
```
"""
function Picard(::Type{NF}; iterations::Int = 2) where {NF}
    iterations >= 1 || throw(ArgumentError("`iterations` must be at least one, got $iterations"))
    return Picard(iterations)
end

"""
    $TYPEDSIGNATURES

Solve the implicit system of a [`SplitOperator`](@ref) with the [`Picard`](@ref) `solver` by operator
splitting: the single-variable method below is applied to each component of `operator` in order, with
the [`ImplicitSolverWorkspace`](@ref) of that variable from `workspaces`, and the block method to each
[`BlockOperator`](@ref) component, with the workspaces of the variables of the block. Each variable is solved
at the latest state of the variables solved before it and the initial iterate of those after it, and forms
its explicit stage from its current field, as in a sequential split.
"""
function implicit_step!(solver::Picard, operator::SplitOperator, workspaces::NamedTuple, state, model::AbstractModel, Δt)
    # iterate over the components of `operator` (keys resolved at compile time) and their workspaces
    fastiterate(operator.operators, component_workspaces(operator.operators, workspaces)) do component_operator, component_workspace
        implicit_step!(solver, component_operator, component_workspace, state, model, Δt)
    end
    return nothing
end

# Workspaces of the components of a `SplitOperator`, keyed like its components: the workspace of the variable
# for a per-variable operator and the workspaces of its variables for a `BlockOperator`.
@generated function component_workspaces(operators::NamedTuple{names}, workspaces::NamedTuple) where {names}
    exprs = [:(component_workspace(operators.$name, workspaces, Val($(QuoteNode(name))))) for name in names]
    return :(NamedTuple{$names}(($(exprs...),)))
end

@inline component_workspace(::AbstractLinearOperator, workspaces::NamedTuple, ::Val{name}) where {name} = getproperty(workspaces, name)
@inline component_workspace(operator::BlockOperator, workspaces::NamedTuple, ::Val) = select_keys(workspaces, operator.operators)

"""
    $TYPEDSIGNATURES

Solve the implicit system of the variables of a [`BlockOperator`](@ref) with the [`Picard`](@ref) `solver`,
iterating the variables together. On entry, the prognostic fields in `state` hold the initial iterates `u⁰`
and the `explicit_stage` of each [`ImplicitSolverWorkspace`](@ref) in `workspaces` holds `Δt G_exp` of its
variable. The step first forms `u⁺ = u⁰ + Δt G_exp` of every variable of the block, so that the hooks of
each variable can read the explicit stages of all of them. Each of the `solver.iterations` iterations is
then a sweep over the variables in the order of `operator` (block Gauss–Seidel), calling the four hooks of
each variable as in the single-variable method, with the `NamedTuple` of the explicit stages of the block in
place of a single explicit stage, and `final = true` in the last sweep only. Each variable therefore sees the
latest iterate of the variables before it in the sweep.
"""
function implicit_step!(solver::Picard, operator::BlockOperator, workspaces::NamedTuple, state, model::AbstractModel, Δt)
    # explicit stages u⁺ = u⁰ + Δt G_exp of all variables of the block, before any of them is solved
    fastiterate(workspaces) do workspace
        explicit_stage = workspace.explicit_stage
        add_scaled!(explicit_stage, getproperty(state, varname(workspace.iteration)), one(eltype(explicit_stage)))
    end
    explicit_stages = map(workspace -> workspace.explicit_stage, workspaces)
    # all but the last sweep
    for number in 1:(solver.iterations - 1)
        picard_iteration!(state, model, operator, workspaces, explicit_stages, Δt, iteration -> Iteration(iteration; number))
    end
    picard_iteration!(state, model, operator, workspaces, explicit_stages, Δt, iteration -> Iteration(iteration; final = true, number = solver.iterations))
    return nothing
end

"""
    $TYPEDSIGNATURES

Solve the implicit system of the variable of `workspace` with the [`Picard`](@ref) `solver` and the
variable's linear `operator`. On entry, the prognostic field in `state` holds the initial iterate `u⁰`
(`uⁿ` for [`BackwardEuler`](@ref), plus any change `δ` made by the closures of variables solved before
it) and `workspace.explicit_stage` holds `Δt G_exp`. The step forms `u⁺ = u⁰ + Δt G_exp` in
`workspace.explicit_stage` (keeping `δ`), then for each of the `solver.iterations` iterations calls
[`linearize!`](@ref) (lagged coefficients of `operator` and `workspace.rhs`), [`solve!`](@ref) (for the
`target` field of the [`Iteration`](@ref) label `workspace.iteration`), [`implicit_update!`](@ref)
(conservative update from `u⁺`), and [`implicit_closure!`](@ref), passing the label with its 1-based
`number` and `final = true` in the last iteration only. On exit, the prognostic field holds `uⁿ⁺¹` and
the closure variables are consistent with it.
"""
function implicit_step!(solver::Picard, operator::AbstractLinearOperator, workspace::ImplicitSolverWorkspace, state, model::AbstractModel, Δt)
    (; rhs, explicit_stage, iteration) = workspace
    # explicit stage u⁺ = u⁰ + Δt G_exp
    add_scaled!(explicit_stage, getproperty(state, varname(iteration)), one(eltype(explicit_stage)))
    # all but the last iteration
    for number in 1:(solver.iterations - 1)
        picard_iteration!(state, model, operator, rhs, explicit_stage, Δt, Iteration(iteration; number))
    end
    picard_iteration!(state, model, operator, rhs, explicit_stage, Δt, Iteration(iteration; final = true, number = solver.iterations))
    return nothing
end

# Single Picard iteration: the four process hooks, solving for the target of `iteration`.
function picard_iteration!(state, model, operator, rhs, explicit_stage, Δt, iteration::Iteration)
    linearize!(operator, rhs, state, model, explicit_stage, Δt, iteration)
    solve!(getproperty(state, targetname(iteration)), operator, rhs, Δt)
    implicit_update!(state, model, operator, explicit_stage, Δt, iteration)
    implicit_closure!(state, model, iteration)
    return nothing
end

# Single Picard iteration of a block: a sweep over its variables, one iteration of each with the explicit stages
# of the whole block and the label `label(iteration)` of the variable.
function picard_iteration!(state, model, operator::BlockOperator, workspaces::NamedTuple, explicit_stages::NamedTuple, Δt, label::F) where {F <: Function}
    fastiterate(operator.operators, workspaces) do variable_operator, workspace
        picard_iteration!(state, model, variable_operator, workspace.rhs, explicit_stages, Δt, label(workspace.iteration))
    end
    return nothing
end
