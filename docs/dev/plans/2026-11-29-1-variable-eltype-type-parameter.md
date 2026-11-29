# Make the `Variable` element type a type parameter

> Status: **planned**. Awaiting review; no code has been changed.

Date of initial draft: 2026-11-29

Author: Claude Opus 5.5 (claude-opus-5-5), Claude Code

Reviewer:

Base revision: 41308037ef0b0fb80125aba656cdc1251e224c04

## Originating prompt

> hmm, why is the eltype a field and not just a type parameter?

> create a new worktree off of main and draft a short implementation plan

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

The element type is only used on the host, when allocating and comparing variables:

- `field_eltype(grid, var)` in `src/state_variables.jl` picks the `Field` element type;
- `src/timesteppers/backward_euler.jl` reads it when building the implicit solver cache;
- `==` and `varmeta` in `src/abstract_variables.jl` compare it;
- `tendency(var)` forwards it to the tendency variable.

None of these need the value at runtime, so it can live in the type domain.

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
- Check on the GPU that `examples/simulations/soil_heat_global_era5.jl` gets past the first `timestep!` (it currently fails with the non-isbits kernel argument).
- Check on Reactant that `examples/autodiff/global_sensitivity.jl` compiles its gradient (it currently fails while tracing).
  Both examples also need the example fixes on `bg/examples-maintenance`, so this check runs there after merging or rebasing.

## Documentation changes

None beyond the updated docstring.

## Known limitations

Variables that differ only in element type become distinct concrete types.
This is harmless, since they were already compared as unequal, but it may cause slightly more specialization.

## Future work

- Add a GPU or Reactant test with a `Variable`-valued boundary condition, so that a similar regression is caught by CI.

## Revision log
