# Make the autodiff examples run on CPU and GPU

> Status: **completed**. Implemented; the main and Enzyme test suites pass and the three examples run (the plain Enzyme example on the CPU only, see known limitations).

Date of initial draft: 2026-12-01

Author: Claude Fable 5.1 (claude-fable-5-1), Claude Code

Reviewer: Brian Groenke (brian.groenke@pik-potsdam.de)

Base revision: ba40c8a7d69caf28746a214ec2e7323dcb9f49ad

## Originating prompt

> Please try running the AD examples for Terrarium (except for the lateral coupling one) from the current `main` branch. Check whether or not they run with Enzyme on both CPU and GPU.

> change the name of the branch/worktree to fix-ad-exampels and then try to get all three of the above working on both CPU and GPU

## Problem description

The three autodiff examples in `examples/autodiff/` were run from `main` on Julia 1.13.4 with Enzyme v0.13.220, Reactant v0.2.309, CUDA v6.4.1, and Adapt v4.8.1 on a node with an NVIDIA A40.
The results were:

| Example | CPU | GPU |
|---|---|---|
| `differentiating_terrarium_reactant.jl` | passes | passes |
| `global_sensitivity.jl` | fails in plotting | fails in plotting |
| `differentiating_terrarium.jl` | fails in the reverse-mode parameter gradient | fails on scalar indexing |

### `global_sensitivity.jl`

The gradient computations succeed.
The script then passes `zs = znodes(integrator.state.temperature)`, which is a Reactant array, to `Makie.scatterlines!`, and Makie fails with `MethodError: no method matching primitive_type(::Type{Point{2, Float32}})` while trying to allocate a `ConcretePJRTArray` of points.
The same pattern occurs twice (lines 159 and 331).
`differentiating_terrarium_reactant.jl` already avoids this by moving the nodes to the CPU with `on_architecture(CPU(), ...)`.

### `differentiating_terrarium.jl` on the GPU

The script hardcodes `arch = CPU()`.
With `arch = GPU()`, the first differentiated function extracts a layer temperature with `interior(...)[1, 1, 2]`, which is scalar indexing into a `CuArray` and is disallowed.
Several plotting calls further down likewise pass raw GPU array slices to Makie.

### `differentiating_terrarium.jl` reverse-mode parameter gradient

Sections 1 and 2 (reverse mode with respect to the initial state, forward mode with respect to one parameter) succeed on the CPU.
Section 3 rebuilds the model from a parameter vector inside the differentiated function and calls `Terrarium.initialize!(perturbed)` before `run!`.
Enzyme's reverse pass fails at run time with

```
MethodError: no method matching getindex(::Base.ValueIterator{OrderedDict{Symbol, AbstractVariable}}, ::Int64)
```

in `Enzyme.Compiler.runtime_iterate_rev`, called from the `Variables` constructor at `src/abstract_variables.jl:565`.
That line is `check_duplicates(values(prognostic_vars)..., values(auxiliary_vars)..., values(input_vars)..., values(namespaces)...)`.
Enzyme handles a splat (`Core._apply_iterate`) with a runtime-activity fallback that assumes the iterated collections support integer indexing, which `Base.ValueIterator` does not.
The `Variables` constructor is reached from `initialize!(::ModelIntegrator)`, which calls `reset_inputs!(integrator.state, Variables(variables(integrator.model)))`.

The `Enzyme_examples.yml` workflow has the run step for this example commented out, so CI does not exercise it.

## Background

`Variables` is a metadata container: it sorts the `AbstractVariable`s declared by a model into `OrderedDict`s of prognostic, auxiliary, input, and tendency variables, and namespaces.
`check_duplicates` is a pure validation step at the end of the constructor.
It either throws or returns `nothing`, and it has no floating-point outputs, so it carries no derivative information.

`reset_inputs!` uses the `inputs` dictionary of the resulting `Variables` to apply the default values declared by the (reconstructed) model to the input fields.
A default may be a number that is itself a model parameter, so the path from `variables(model)` through `reset_inputs!` into the input fields is in principle differentiable and should not be cut.

`ext/TerrariumEnzymeExt/` already hosts hand-written `EnzymeRules` for cases where Enzyme's activity analysis cannot cope on its own (the clock rules in `clock.jl`).

## Summary of changes

### Example-only changes (applied, no source change)

1. `examples/autodiff/global_sensitivity.jl`: move the vertical nodes to the CPU with `on_architecture(CPU(), znodes(...))` at both plotting sites.
2. `examples/autodiff/differentiating_terrarium.jl`:
   - the architecture stays `CPU()` because of the Enzyme/CUDA limitation described under known limitations;
   - extract the layer temperature in `layer_temperature` with `sum(view(interior(...), :, :, 2))` instead of scalar indexing, with a comment explaining why;
   - convert the array slices and node coordinates handed to Makie with `Array` and `on_architecture(CPU(), ...)`.
   The Oceananigans Makie recipe already moves `Field`s to the CPU, so the calls that plot a `Field` directly are unchanged.

### Source change (requires approval)

3. Refactor `reset_inputs!` in `src/state_variables.jl` so that it never constructs `Variables`.
   `initialize!(::ModelIntegrator)` calls `reset_inputs!(integrator.state, variables(integrator.model))` with the raw variable tuple.
   `reset_inputs!(state, vars::Tuple)` selects the input variables with the existing generated helpers, which are dictionary-free and type-stable:

   ```julia
   function reset_inputs!(state::StateVariables, vars::Tuple)
       fastiterate(input_variables(vars)) do var
           name = varname(var)
           if !isnothing(var.default) && hasproperty(getfield(state, :inputs), name)
               set!(getproperty(getfield(state, :inputs), name), var.default)
           end
       end
       fastiterate(filter(var -> isa(var, Namespace), vars)) do ns
           name = varname(ns)
           if hasproperty(getfield(state, :namespaces), name)
               reset_inputs!(getproperty(getfield(state, :namespaces), name), variables(ns))
           end
       end
       return nothing
   end
   ```

   The traversal must be unrolled (`fastiterate`, or Base's tuple-specialized `foreach`) rather than a `for` loop.
   A `for` loop over a heterogeneous tuple iterates through a type-unstable `getindex`, and Enzyme then silently drops the derivative of a `Float32` default stored in an `InputVariable` (the `Float64` case happens to survive).
   This was found with the example: with `Float32`, the adjoints with respect to `T₀`, `Qgeo`, `vadose_zone_saturation`, and `water_table_depth`, which enter the state only as input defaults, came out as exactly zero while finite differences gave `-0.98`, `0.10`, `1.0e-3`, and `3.0e-6` K; every parameter that enters the kernels directly (including the initializer's `k_eff`) agreed with finite differences to four digits.

   The method taking `Variables` is removed.
   Semantics are unchanged: `Variables` only registers an input if its name is not already prognostic or auxiliary, and such a name has no field in `state.inputs`, so the `hasproperty` check skips it.
   Closures declare no input variables, so the closure-input merge of the `Variables` constructor has no counterpart here.
   `deduplicate_vars` keeps the first declaration of a name, as `register!` does.
   The `Variables` constructor, and with it the `values(dict)...` splat, is then no longer on the differentiated path, and `initialize!` is as cheap as `initialize` intends it to be.
4. No Enzyme rule is added.
   `check_duplicates` and the `Variables` constructor remain reachable only from `initialize`, which is not differentiated.

## Testing and verification

- Run all three examples on the CPU and on the GPU from `examples/autodiff/` with Julia 1.13 and confirm that each exits cleanly.
  The plain Enzyme example compiles for roughly 40 minutes on the GPU, so the GPU run is done once after the source change is in place.
- Add an Enzyme unit test under `test/differentiability/` that differentiates `initialize!` followed by a short `run!` of a reconstructed model with respect to a parameter vector, mirroring section 3 of the example, so that CI covers the path that the example depends on.
  The test is run in `Float32` and checks the adjoint of an input-default parameter (`T₀`) against a finite difference, so that the type-stability requirement on `reset_inputs!` stays covered.
- Run the Enzyme test suite (`Pkg.test(; test_args = ["enzyme"])`) since `initialize!` is on the differentiated path of the existing Enzyme tests.
- Run the full test suite and a draft doc build.

## Documentation changes

- Update the `reset_inputs!` docstring to describe the tuple argument.

## Known limitations

- The autodiff example environment cannot be resolved on Julia 1.10: Pkg 1.10 ignores `[sources]`, and `main` requires RingGrids 1.0.2 and SpeedyWeatherInternals 1.0.1, which are only available from the SpeedyWeather `main` branch.
  The Julia 1.10 entry of the `examples_CI.yml` matrix therefore does not test `main`'s autodiff examples; this is not addressed here.
- `differentiating_terrarium.jl` cannot run on the GPU: with `arch = GPU()`, the very first reverse pass (section 1, through Checkpointing's `Revolve`) fails after about an hour of compilation inside Enzyme's custom-rule setup for CUDA's kernel launch (`AssertionError: roots_val isa LLVM.Value` in `push_box_for_argument!`, Enzyme v0.13.220, CUDA v6.4.1).
  This is an upstream Enzyme/CUDA.jl limitation, not something the example or Terrarium can work around, so the example stays on `arch = CPU()` with a comment; the array handling is nonetheless written to be GPU-safe.
  GPU differentiation is covered by the two Reactant examples, which pass on both backends.
- The parameter sensitivities printed by `global_sensitivity.jl` differ between the CPU and GPU backends by roughly 8% (`∂T̄_col/∂κ_mineral` 6.13e-8 vs 6.62e-8); this is not investigated here.

## Future work

- Re-enable the run step in `Enzyme_examples.yml` so the plain Enzyme example is exercised in CI.

## Revision log

1. 2026-12-01, Claude Fable 5.1 (claude-fable-5-1): replaced the proposed `EnzymeRules.inactive` rule for `check_duplicates` with a refactor of `reset_inputs!` that uses `input_variables` and never builds `Variables`, after the reviewer pointed out that `Variables` construction belongs in `initialize`, not `initialize!`.

> why is initialize! constructing `Variables`? that should only happen in `initialize`

> pretty sure you should be able to use this [`input_variables`]

2. 2026-12-01, reviewer: dropped `input_variables(closure_variables(vars))`, since closures declare no input variables; plan approved.

3. 2026-12-01, Claude Fable 5.1 (claude-fable-5-1): after the `reset_inputs!` refactor, the parameter gradient in `differentiating_terrarium.jl` computes, but the example's finite-difference check then failed because perturbing `sand = 1` by +1% leaves the unit interval, and its hard-coded list of 19 axis labels no longer matches the 31 parameters that `parameters(model)` now returns (porosity, texture, thickness, impedance, and the initializer parameters were added since). Example-only fix: one-sided differences at parameter bounds taken from `params[:bounds]`, and axis labels generated from the parameter paths.

4. 2026-12-01, Claude Fable 5.1 (claude-fable-5-1): the `for` loops in the refactored `reset_inputs!` lose the derivative of `Float32` input defaults under Enzyme (see the source-change section); revised to traverse with `fastiterate`, and the new unit test is changed to `Float32` with a finite-difference check on `T₀`. Approved by the reviewer, who extended the scope to every other loop on the hot path in `src/state_variables.jl`: `fill!(::StateVariables, value)` and `copyto!(::StateVariables, ::StateVariables)`, the two helper methods intended for use with Enzyme, iterated `getproperty` with runtime `Symbol`s (a type-unstable field access) and are rewritten with `fastiterate` over the field `NamedTuple`s as well; the `initialize` loop over the `OrderedDict` of variables is construction-time only and is left alone.

> ok approved, switch to fastiterate, also anywhere else in state_variables.jl that's on the hot path
