# Make the `Variable` element type a type parameter

> Status: **in progress**. Plan approved; implementation under way.

Date of initial draft: 2026-11-29

Author: Claude Opus 5.5 (claude-opus-5-5), Claude Code

Reviewer: Brian Groenke (brian.groenke@pik-potsdam.de)

Base revision: 41308037ef0b0fb80125aba656cdc1251e224c04

## Originating prompt

> Why is the `eltype` a field of `Variable` and not just a type parameter?

> create a new worktree off of main and draft a short implementation plan

> Defer the examples checks to the examples-maintenance branch so that this PR is standalone. Otherwise the plan is approved.

## Problem description

Commit `fe26224ed` ("eltype on variables") added a field `eltype::Union{Nothing, DataType}` to `Variable` (`src/abstract_variables.jl`).
Because of this field, `Variable` is no longer an isbits type.
`Variable` instances are used as placeholders in boundary conditions that read their value from an input field, e.g. `PrescribedSurfaceTemperature(:Tair)`, which builds `ValueBoundaryCondition(var(:Tair, ...))`.
These boundary conditions are passed to the halo-filling kernels as-is and resolved by `getbc(::Variable{name}, ...)`.
Since `fe26224ed`, this fails on both non-CPU backends:

- on the GPU, CUDA rejects the kernel argument (`KernelError: passing non-bitstype argument`, `.eltype is of type Union{Nothing, DataType} which is not isbits`);
- on Reactant, tracing fails with `MethodError: no method matching nameof(::Type{Union{Nothing, DataType}})`.

CI does not catch this because the CPU tests have no isbits requirement and the Reactant tests only use constant-valued boundary conditions.
The regression was found while running the example scripts: `examples/simulations/soil_heat_global_era5.jl` (GPU) and `examples/autodiff/global_sensitivity.jl` (Reactant) both fail for this reason.

## Background

### Why the element type was added

The `eltype` field was introduced by [#209](https://github.com/NumericalEarth/Terrarium.jl/pull/209) ("Add an eltype on Variables", M. Ayoub Chettouh, merged 2026-10-07).
It lets a variable override the element type of its `Field`, so that each grid cell can hold a small static vector (e.g. `SVector{3, NF}`) instead of a scalar.
The motivating use case is a set of internal states that are not defined on the grid, such as several carbon pools, where transfers between pools can then be written as plain linear algebra.
The PR compared this with the existing alternative of one variable per pool in a `namespace` and reported, for the CPU:

- a fixed compile time, whereas each additional namespaced variable added about 1 s;
- a 4 to 6 times faster time step, depending on the number of pools;
- allocations per time step that stay fixed instead of growing with the number of pools (one Euler kernel launch per variable);
- a penalty of about 12 times when accessing one pool at a time, which is not the intended use.

GPU results were mixed (1.5 times faster with 4 pools, about half the speed with 7).
The feature is opt-in: with the default `eltype = nothing`, variables use the grid's scalar element type as before.
The PR description already noted that it might cause "Reactant issues (due to for example type conversions)".
During review, the accessor was changed from a separate `vareltype` function to `Base.eltype`, and the type stability of `field_eltype` was checked with `@code_warntype`.
Whether `Variable` stays isbits was not discussed, and the field was stored as a runtime value of type `Union{Nothing, DataType}`.

### Where the element type is used

The element type is only used on the host, when allocating and comparing variables:

- `field_eltype(grid, var)` in `src/state_variables.jl` picks the `Field` element type;
- `src/timesteppers/backward_euler.jl` reads it when building the implicit solver cache;
- `==` and `varmeta` in `src/abstract_variables.jl` compare it;
- `tendency(var)` forwards it to the tendency variable.

None of these need the value at runtime, so it can live in the type domain.
This keeps everything #209 enables (any element type, including `SVector`s, chosen per variable at construction) and only changes where the information is stored.
As a side effect, the return type of `field_eltype` becomes inferable from the variable's type alone.

## Summary of changes

1. Add a fourth type parameter `ET` to `Variable`, so that `Variable{name, VL, UT, ET} <: AbstractVariable{name, VL, UT}`, and remove the `eltype` field.
2. Keep the constructor's `eltype::Union{Nothing, DataType} = nothing` keyword argument and pass it as the type parameter (`new{name, typeof(loc), typeof(units), eltype}(loc, units)`).
3. Replace `Base.eltype(var::Variable) = var.eltype` with a method that returns `ET` from the type.
4. Leave all other code unchanged: the `var`, `prognostic`, `auxiliary`, `input`, and `tendency` helpers keep their keyword interface.
   Existing constraints such as `Var <: Variable{name, VL, UT}` and dispatch on `Variable{name}` still match because `ET` is left free.
5. Update the field docstring to describe the type parameter.

## Testing and verification

- Add a unit test asserting that `var(:x, XY())` and a variable with a custom `eltype` are isbits, and that `Base.eltype` returns `nothing` and the custom type, respectively.
- Run `test/timestepping/vector_eltype.jl`, `test/state_variables.jl`, and `test/boundary_conditions.jl` on the CPU.
- Run the full test suite and a draft doc build, as required by `AGENTS.md`.

Checking the two affected examples is deferred to `bg/examples-maintenance`, which holds the example fixes they also need, so that this change stays standalone.

## Documentation changes

None beyond the updated docstring.

## Known limitations

Variables that differ only in element type become distinct concrete types.
This is harmless, since they were already compared as unequal, but it may cause slightly more specialization.

## Future work

- Add a GPU or Reactant test with a `Variable`-valued boundary condition, so that a similar regression is caught by CI.
- On `bg/examples-maintenance`, once this change is merged: check on the GPU that `examples/simulations/soil_heat_global_era5.jl` gets past the first `timestep!`, and on Reactant that `examples/autodiff/global_sensitivity.jl` compiles its gradient.

## Revision log

1. 2026-11-29, Claude Opus 5.5 (claude-opus-5-5): moved the example checks to future work on `bg/examples-maintenance` so that this change is standalone (approved together with the plan).
