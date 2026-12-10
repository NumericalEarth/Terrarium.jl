# Optional multi-scale timestepping

> Status: **planned**. Revision 1 drafted with the reviewer's decisions; awaiting human approval, no code has been changed.

Date of initial draft: 2026-12-02

Author: Claude Opus 5.5 (claude-opus-5-5), Claude Code (via opencode)

Reviewer:

Base revision: ba40c8a7d69caf28746a214ec2e7323dcb9f49ad

## Originating prompt

> Read the markdown file docs/dev/plans/terrarium_multiscale_timestepping.md
>
> Walk me through the Terrarium code (in this repo)

> Let's make some modifications:
> 1. No discrete-time dynamics, we will still multiply by dt.
> 2. For yearly tracking: We base not on calendar year, but on t0.
>
> Estimate how difficult/breaking this modification will be. This is a necessary modification going forward, different processes run on different timescales, and it makes no sense to run a soil carbon model on hourly/sub-hourly timesteps because soil thermodynamics are represented by stiff PDE's

> 1. Turn the current notes into a plain
> 2. State that this is optional rather than mandatory. So it is still possible for the user to run the model at fixed timesteps if they wish.

## Problem description

Every prognostic variable of a Terrarium model is currently advanced with the same timestep `Δt`.
The base timestep of a `LandModel` is 15 minutes (`default_timestepper(::Type{<:LandModel}, NF)` in `src/models/coupled/land_model.jl`), and it is set by the stiff soil heat and water PDEs and the explicit snow heat conduction.
Slow processes such as soil organic carbon decomposition, vegetation carbon pools, and vegetation cover dynamics evolve on timescales of days to decades.
Evaluating and applying their tendencies every 15 minutes has no physical benefit.
It also gives no natural way for a slow process to consume time-integrated or time-averaged values of fast quantities (e.g. daily mean NPP or daily mean decomposition rate) without storing past states.

This plan adds **optional** multi-scale timestepping.
Each process may declare the timescale on which its tendencies are evaluated and applied.
The integrator advances base-scale variables every step and slow-scale variables once per slow interval.
Fast quantities are passed to slow processes through **accumulators**, which are prognostic variables integrated at the base scale.

Multi-scale timestepping is **opt-in**.
It is enabled only when the model's timestepper is wrapped in the new `Multiscale` timestepper.
With any existing timestepper (`ForwardEuler`, `Heun`, `IMEX`, ...), all processes are integrated with the same fixed `Δt`, exactly as they are today, regardless of the timescales that processes declare.
A user can always run a model at a single fixed timestep.

## Background

### Design notes this plan is based on

This plan is based on the design notes in `docs/dev/notes/2026-12-02_NOTE_multiscale_timestepping_design.md`.
Two decisions taken after those notes were written change the design substantially:

1. **No discrete-time dynamics.**
   Slow processes remain ordinary differential equations.
   Their tendencies are computed by `compute_tendencies!` in units per second and applied as `u ← u + Δt_S ⋅ ∂u∂t`, where `Δt_S` is the length of the slow interval.
   This keeps the continuous-time requirement of `AGENTS.md`.
   Sections 2.6 (slow processes as discrete maps), 3.2 (min/max accumulators), and 3.7 (`*_lastyear` double buffers) of the notes are dropped.
2. **Scale boundaries are relative to the initial time t0, not to the calendar.**
   Every scale has a fixed length that is an integer multiple of the base timestep.
   No calendar is needed, steps never need to be split at boundaries, and a single `Clock` suffices.
   Sections 2.1 (calendar-aware periods), 2.3 (step splitting), and the `MultiClock` of the notes are dropped.

### Relevant parts of the current code

- `ModelIntegrator` (`src/timesteppers/model_integrator.jl`) holds an Oceananigans `Clock`, which is shared with `state.clock`.
  `timestep!(integrator, Δt)` converts `Δt` to `NF` and calls `timestep!(integrator, timestepper, Δt)`, which steps all prognostic variables and calls `tick!` once.
- `explicit_stage!(state, grid, timestepper, Δt, names)` (`src/timesteppers/abstract_timestepper.jl`) already applies `u += ∂u∂t ⋅ Δt` only to the prognostic variables listed in `names`.
- `IMEX` (`src/timesteppers/imex.jl`) already routes each prognostic variable to a sub-stepper.
  The class of each variable is resolved once from the trait `timestepping(var, model, imex)` and stored as a type parameter of `IMEXCache{classes}`.
  The names of each class are then selected at compile time by `prognostic_names(state, cache, class)`.
  Routing variables by timescale follows the same pattern.
- `update_state!` (`src/state_variables.jl`) resets **all** tendencies and calls `compute_tendencies!(state, model)`, which computes **all** tendencies.
- `StateVariables` stores exactly one tendency field per prognostic variable.
- Models call the methods of their processes explicitly and in a fixed order (e.g. `compute_tendencies!(state, model::LandModel)`).
  Two coupled processes mix fast and slow components:
  `SoilEnergyWaterCarbon` (fast energy and hydrology, slow biogeochemistry) and `PrognosticVegetation` (fast growing degree days, slow carbon and vegetation dynamics).
- `closure!(state, model)` is model-wide.
  Besides the closure relations proper (e.g. internal energy → temperature), it enforces constraints by modifying prognostic state (`adjust_saturation_profile!`, `enforce_snow_constraints!`).
  The soil energy closure reads the soil biogeochemistry (organic carbon changes porosity and heat capacity), so a slow variable already enters a fast closure.
- `PALADYNPhenology` already integrates growing degree days as a prognostic variable with a continuous relaxation instead of an annual reset.
  It is an example of the running-mean pattern used in this plan.
- `convert_dt` (`src/utils/time.jl`) maps `Month(1)` to 30 days and `Year(1)` to 365 days.
  `seconds_per_year` (`src/processes/unit_conversions.jl`) uses Unitful's Julian year of 365.25 days.
- The Reactant extension compiles the whole stepping loop with `Reactant.@trace for` and makes the clock a traced `ConcreteRNumber` (`ext/TerrariumReactantExt/integrator.jl`).
- The Enzyme extension already needs a hand-written rule for `tick!` (`ext/TerrariumEnzymeExt/clock.jl`), and Enzyme compile time and type analysis of `LandModel` steps have been a problem before (`docs/dev/notes/2026-09-24_NOTE_enzyme_landmodel_compile_time.md`, and the comment on `reset_field!` in `src/state_variables.jl`).

## Summary of changes

### Terminology

- The **base scale** is the timestep `Δt` of the wrapped timestepper.
- A **slow scale** `S` is a period `P_S` declared by a process, e.g. `Day(1)`.
  Its length in seconds is `Δt_S = convert_dt(NF, P_S)`, which must be an integer multiple `n_S ≥ 1` of `Δt`.
- A slow scale is **due** after base step number `m` (counted from t0) if `m mod n_S == 0`.

### 1. Process timescales

Add a trait to `src/abstract_model.jl`:

```julia
timescale(::AbstractProcess) = nothing  # base scale
```

- Process implementations may return a `Dates.Period` value, e.g. `timescale(::SinglePoolSoilCarbon) = Day(1)`.
- Periods are converted to seconds with `convert_dt` only.
  In particular, the model year is `convert_dt(Second, Year(1))`, i.e. 365 days, and a month is 30 days.
  No other definition of a year is used by the scheduler.
- `timescale(model)` collects the distinct timescales of `processes(model)` with the existing generated `processes` accessor.
- Every prognostic variable inherits the timescale of the process that declares it.
  A prognostic variable belongs to exactly one scale; see "Known limitations".
- The trait is only read by the `Multiscale` timestepper.
  Declaring a timescale has no effect on models that use any other timestepper.

### 2. The `Multiscale` timestepper wrapper

Add `src/timesteppers/multiscale.jl` with

```julia
struct Multiscale{NF, TS <: AbstractTimeStepper{NF}, Overrides} <: AbstractTimeStepper{NF}
    "Timestepper for the variables of the base scale"
    base::TS

    "User overrides of process timescales; empty by default"
    timescales::Overrides
end
```

- Usage: `LandModel(grid; timestepper = Multiscale(IMEX(ForwardEuler(NF; Δt = 900), BackwardEuler(NF))))`.
- `default_dt(::Multiscale)` and `timestepping(::Multiscale)` forward to `base`.
- `initialize(ms::Multiscale, state, progvars, model)` resolves the scale of each prognostic variable on the host and validates that every `Δt_S / Δt` is an integer and that slow-scale variables are not routed to an implicit sub-stepper.
  It returns a `MultiscaleCache{scales}` that wraps the cache of `base` and stores the resolved scales as a type parameter, like `IMEXCache{classes}`.
- `get_cache` and `resolved_timestepping` forward to the wrapped cache, so `timestepping(state, Val(name))` keeps working for process code.
- A `@generated` `prognostic_names(state, cache::MultiscaleCache, scale)` selects the names of one scale at compile time.

**Timescale overrides (low priority).**
Users may override the timescale declared by a process, e.g. `Multiscale(base; timescales = (SinglePoolSoilCarbon => Day(5),))`.
The resolved timescale of a process is the override matching its type, if any, and otherwise `timescale(process)`.
Overrides are resolved once in `initialize` and stored in the type parameter of the cache.
Since the overrides hold `Type`s, which are not `isbits`, `Adapt.adapt_structure` for `Multiscale` drops them (as for `InputVariable`), so the timestepper can still be passed to kernels.
This item can be implemented after the rest of the plan without changing it.

### 3. Stepping order

`timestep!(integrator, ms::Multiscale, Δt)`:

1. Advance the base-scale variables with `base` over `Δt`.
   Only base-scale tendencies are reset and computed (see section 4).
2. Apply `closure!` and `tick!` the clock once, as the existing timesteppers do.
3. For each slow scale `S`, from the shortest to the longest, if `S` is due:
   1. reset the tendencies of scale `S`;
   2. compute the auxiliary variables and the tendencies of scale `S` at the current state;
   3. apply a single explicit stage `u ← u + Δt_S ⋅ ∂u∂t` to the variables of scale `S` with `explicit_stage!`;
   4. drain the accumulators that target scale `S` (see section 5);
   5. apply `closure!`.

Slow scales therefore fire at the **end** of their interval and consume the accumulators filled during that interval.
The slow update is a forward Euler step of length `Δt_S`, independent of the base timestepper.
Splitting is first order: base-scale processes see slow variables held constant over each slow interval.

Supporting this order requires one refactor of the existing timesteppers.
`timestep!(integrator, timestepper, Δt)` currently selects all prognostic names itself and ticks the clock.
The names to advance must become an argument (a `names`-taking method already exists for single explicit timesteppers; `IMEX` needs one), and the clock tick must happen in exactly one place.

### 4. Tendencies per scale

- Add a scale argument to the model-level methods: `update_state!(state, model, inputs; compute_tendencies, scale)` and `compute_tendencies!(state, model, scale)`.
  The existing two-argument `compute_tendencies!(state, model)` remains and computes all scales, so non-`Multiscale` timesteppers are unaffected.
- `reset_tendencies!(state, names)` resets only the tendencies of the given names.
- Models (`LandModel`, `SoilModel`, `VegetationModel`, `SnowModel`, `SurfaceEnergyModel`, `SurfaceHydrologyModel`) forward the scale to their processes.
  Processes whose timescale does not match the requested scale are skipped.
  Since timescales are host-side constants, this decision is ordinary Julia control flow at trace time and never depends on traced data.
- `SoilEnergyWaterCarbon` and `PrognosticVegetation` forward the scale to their sub-processes in the same way.
- Auxiliary variables are still computed for all processes on every base step.
  They are cheap, and base-scale processes read the auxiliary variables of slow processes.

### 5. Accumulators

A slow process declares the time integrals it consumes:

```julia
accumulators(::SinglePoolSoilCarbon) = (Accumulated(:respiration_rate),)
```

- Under `Multiscale`, each `Accumulated(:x)` declared by a process of scale `S` allocates a base-scale prognostic variable `A` with `A(t0) = 0` and tendency `∂A/∂t = x`.
  It is integrated by the base timestepper with the same stages as everything else.
- When scale `S` fires, the consumer reads the interval mean `x̄ = A / Δt_S`.
- The drain is written as a flux rather than as a discrete reset: the accumulator receives the tendency `−A / Δt_S`, which applied over `Δt_S` returns it to zero.
  A process that moves the accumulated quantity into a pool (e.g. litter carbon into soil carbon) adds the identical increment to that pool, so mass is conserved exactly.
  The drain is applied by the framework, after all processes of scale `S` have read `A`, so one consumer cannot empty an accumulator before another reads it.
- Process code reads the mean through a kernel function `accumulated_mean(i, j, k, grid, fields, acc, timestepper)`.
  Without `Multiscale`, no accumulator is allocated and this function returns the instantaneous value of `x`.
  A process using accumulators therefore behaves identically to today when multi-scale timestepping is disabled.
- Running means of the form `dX/dt = (x − X) / τ` need no framework support; they are ordinary prognostic variables (as in `PALADYNPhenology`).
- Min and max accumulators are not supported, since they cannot be written as tendencies.

**Multiple accumulators.**
The one-scale rule applies to the variable being *updated*, not to the quantities it *reads*.
Accumulators are many-to-many:

- A slow process may declare any number of accumulators, e.g. soil carbon could consume both the mean respiration rate and the mean litter flux.
- The same source quantity may be accumulated for several consumers.
  The name of an accumulator is derived from its source and its target scale (e.g. `respiration_rate_accumulated_1d`).
  Consumers on the same scale therefore share one accumulator, which the existing deduplication of identical declarations in `Variables` merges automatically.
  Consumers on different scales get separate accumulators, each drained when its own scale fires.
- Sources may be prognostic, auxiliary, or input variables.

### 6. Clock, restarts, and output

- The integrator keeps the single Oceananigans `Clock`.
  Whether a scale is due is computed from `clock.iteration`, which counts base steps from t0.
- Accumulators are prognostic variables, and the scale phase follows from `clock.iteration`.
  A run that stops mid-interval and is resumed (including from a checkpoint that stores the prognostic fields and the clock) continues the interval correctly.
- `Multiscale` requires a constant `Δt`.
  `conjure_time_step_wizard!` throws an `ArgumentError` for a `Multiscale` integrator.
- Output writers are unchanged.

### 7. Pilot process

`SinglePoolSoilCarbon` is the first process tagged with a slow timescale (`Day(1)`).
Its decomposition term uses the accumulated mean of `respiration_rate` instead of the instantaneous value, so that the diurnal temperature cycle is not sampled at a single time of day.
Vegetation carbon and cover dynamics are left at the base scale in this plan (see "Future work").

### 8. Extensions (feasibility not yet established)

Whether `Multiscale` works under Reactant and Enzyme is an open question.
Both are checked early (see "Implementation order"), and `Multiscale` is merged even if one of them is not supported yet.
Because the feature is opt-in, an unsupported backend only affects users who enable it.
In that case, `initialize` throws an informative error for that backend instead of failing during compilation.

- **Reactant.**
  The traced stepping loop calls `timestep!(integrator, timestepper, Δt)` once per base step, so `Multiscale` is traced like any other timestepper.
  The "is scale `S` due" test depends on the traced `clock.iteration` and would be lowered with `Reactant.@trace if`.
  If that does not work, the fallback is a `run_timesteps!` override that nests fixed-length `@trace for` loops (an inner loop of `n_S` base steps followed by the slow stage) and requires runs to start and end on slow-interval boundaries.
- **Enzyme.**
  On the host, the due test is integer control flow and the slow stage is a linear update, so in principle no new rules are needed.
  In practice, the extra branch, the second `update_state!` call per slow step, and the extra fields may push Enzyme's type analysis or compile time over its limits, as happened before for `LandModel`.
  The fallback is hand-written reverse rules in `TerrariumEnzymeExt`, in the same way as for `tick!`.
  The slow stage and the accumulator drain are linear in the state, so rules for these two operations are small.
  For the stage `u ← u + Δt_S ⋅ ∂u∂t`, the adjoint leaves `ū` unchanged and adds `Δt_S ⋅ ū` to the adjoint of the tendency.
  For the drain, which moves `A` into a target pool `C` (`C ← C + A`, `A ← 0`), the adjoint sets `Ā ← C̄` and leaves `C̄` unchanged.
  A rule for the whole slow step (including `update_state!` at the slow scale) would be considerably more work and is only attempted if the smaller rules are not enough.

### Implementation order

1. Refactor the existing timesteppers so that the names to advance are an argument and the clock is ticked in one place (no behavior change).
2. `timescale` trait, `Multiscale`, `MultiscaleCache`, per-scale tendencies, and the stepping order, on the host, with a toy model.
3. Enzyme and Reactant feasibility checks on the toy model.
   The findings are recorded in this plan before continuing.
4. Accumulators.
5. Model and coupled-process scale forwarding, and the `SinglePoolSoilCarbon` pilot.
6. Documentation.
7. Timescale overrides (low priority).

### Files expected to change

- `src/abstract_model.jl`: `timescale` trait and model-level collection.
- `src/abstract_variables.jl`: `Accumulated` declaration and allocation of accumulator variables.
- `src/state_variables.jl`: scale-aware `update_state!` and per-name `reset_tendencies!`.
- `src/timesteppers/multiscale.jl` (new), `src/timesteppers/model_integrator.jl`, `src/timesteppers/imex.jl`, `src/timesteppers/abstract_timestepper.jl`: wrapper, cache, stepping order, names-based stepping, single clock tick.
- `src/models/**`: scale argument for all model types.
- `src/processes/soil/soil_coupled.jl`, `src/processes/vegetation/prognostic_vegetation.jl`: scale forwarding.
- `src/processes/soil/biogeochem/single_pool_soil_carbon.jl`: pilot.
- `ext/TerrariumReactantExt/integrator.jl`: traced due test or nested loops.
- `ext/TerrariumEnzymeExt/`: reverse rules, if needed.
- `src/Terrarium.jl`: exports (`Multiscale`, `timescale`, `Accumulated`).

## Testing and verification

- **Opt-out regression.**
  All existing tests pass unchanged.
  Models with timescale declarations but without `Multiscale` produce bit-identical results to the base revision.
- **Degenerate case.**
  `Multiscale(ts)` with all scales equal to the base step reproduces `ts` for models without accumulators.
- **Scheduling.**
  For a toy model with a base-scale and a `Day(1)`-scale variable, the slow variable changes exactly once per day of simulated time, also across several `run!` calls that stop mid-interval.
  A `Year(1)`-scale variable changes every 365 days of simulated time.
- **Accumulators.**
  For a constant source `x`, `A = x ⋅ Δt_S` just before the drain and `A = 0` (to round-off) after it.
  The accumulated mean of a sinusoidal source matches its analytical interval mean.
  One source accumulated for two consumers on different scales gives two accumulators, each with the correct interval mean.
- **Conservation.**
  Total carbon of the pilot soil carbon model (pool + accumulator + cumulative respiration flux) is conserved to round-off.
- **Convergence.**
  As `n_S → 1`, the `Multiscale` solution approaches the single-scale solution.
- **Validation errors.**
  Non-integer `Δt_S / Δt`, implicit slow-scale variables, and the time step wizard raise `ArgumentError`s on the host.
- **Overrides.**
  An override changes the scale of the targeted process only.
- **Enzyme.**
  A gradient test in `test/differentiability` for the toy model and for the pilot model under `Multiscale`, checked against finite differences.
- **Reactant.**
  A test in `test/reactant` that the compiled `Multiscale` run matches the host run, run in CI only unless the extension is edited.
- Full test suite plus a draft doc build (`julia --project=docs docs/make.jl --local --draft`).

## Documentation changes

- New section "Multi-scale timestepping" in `docs/src/running/time_stepping.md`.
  It explains that the feature is optional, shows a fixed-step and a `Multiscale` configuration of the same model, describes the stepping order and the splitting error, and documents accumulators, running means, and timescale overrides.
  It states which backends (CPU, GPU, Reactant, Enzyme) are supported.
- Docstrings with `jldoctest` examples for `Multiscale`, `timescale`, `Accumulated`, and `accumulated_mean`.
- The doc page of `SinglePoolSoilCarbon` lists its default timescale and its accumulator.

## Known limitations

- First-order splitting between scales; slow variables are held constant over each slow interval.
- The slow stage is forward Euler.
  It is stable and positivity-preserving only if `k ⋅ Δt_S < 1` for the fastest rate `k` of the slow process.
  A `Year` scale is suitable only for pools with turnover times of decades or longer.
- A prognostic variable belongs to exactly one scale.
  A tendency contribution written by a process of another scale is not applied.
  Coupling across scales goes through accumulators (which may be many per variable) or auxiliary variables.
- `Multiscale` requires a constant base `Δt`.
- The year is a fixed 365-day interval from t0 (`convert_dt`).
  It drifts against the calendar by about a quarter of a day per year, and it differs from the 365.25-day year used by `seconds_per_year` to convert per-year rate parameters.
  This only matters for long runs that are compared with calendar-aligned data.
- Reactant and Enzyme support are not yet established (section 8).

### Slow-scale variables cannot be integrated implicitly

The implicit sub-stepper of an `IMEX` (e.g. `BackwardEuler`) is tied to the base step in three ways:

- `update_cache!` stores `uⁿ` at the start of each base step, and `implicit_step!` solves `(u − u⁺) / Δt = G_imp(u)` with the base `Δt`, where `u⁺` is the result of the explicit step of the **same** base step.
  A slow variable is not part of that explicit step, so there is no `u⁺` for it to start from.
- The linear operator is built by `implicit_operator(model, state, names)`, which only the soil and snow processes implement, for `internal_energy`, `saturation_water_ice`, and `snow_water_equivalent`.
  None of the processes that would run on a slow scale (soil carbon, vegetation carbon, vegetation cover) has one.
- The implicitly integrated variables are exactly the stiff ones that set the base timestep.
  Moving a stiff variable to a slow scale would freeze it for base-scale processes over a whole slow interval, which defeats the purpose of the splitting.

Supporting implicit slow scales would need a second implicit solve inside the slow stage, with its own `uⁿ` cache, `Δt_S`, and operators implemented by the slow processes.
It could become relevant if, for example, vertical transport of soil carbon (bioturbation, cryoturbation) is added as a stiff diffusion term.
`initialize(::Multiscale, ...)` rejects slow-scale variables whose `timestepping` class is `Implicit`.

### Closures on slow-scale variables are allowed

The first draft of this plan also excluded slow-scale variables with closures.
On closer inspection that restriction is not needed, because `closure!` runs after the slow stage (step 3.5 of the stepping order) as well as after each base step.
What the plan does need is the following:

- `closure!(state, model)` is model-wide and not filtered by scale.
  After a slow stage it re-applies all closures, including those of base-scale variables, and after a base step it re-applies the closures of slow variables that have not changed.
  This is correct only if each closure is idempotent, i.e. applying it twice to the same state gives the same result.
  The closure relations proper (prognostic → diagnostic variable) are idempotent.
  The constraint enforcement in `closure!` (`adjust_saturation_profile!`, `enforce_snow_constraints!`) is idempotent if a state that already satisfies the constraints is left unchanged; this is checked by a test.
- A slow variable that enters a fast closure changes the diagnosed fast quantities in a step at each slow tick.
  For example, an update of `density_soc` changes the porosity and heat capacity used by the soil energy closure, so the temperature diagnosed from the (unchanged) internal energy jumps.
  Energy is conserved, since the prognostic internal energy is unchanged, but the diagnosed temperature is discontinuous at slow ticks.
  Soil water is stored as saturation relative to porosity, so a change in porosity changes the water volume for the same saturation.
  This already happens continuously today; with a slow scale it happens in steps.
  Whether this needs a correction (e.g. adjusting saturation to conserve water volume when porosity changes) is left to the pilot and documented with its results.

## Future work

- Tag `PALADYNCarbonDynamics` and `PALADYNVegetationDynamics` with a slow timescale and feed them accumulated NPP.
- Chained accumulators, e.g. the annual mean of a daily mean.
- Per-scale tendency buffers for variables written at more than one scale.
- Higher-order slow stages, which need a drain consistent with the stage weights.
- Implicit slow scales (see "Slow-scale variables cannot be integrated implicitly").

## Revision log

1. 2026-12-02, Claude Opus 5.5 (claude-opus-5-5): decisions from the reviewer folded in before approval.

   > Move it.
   > Use `convert_dt` for model year.
   > Users should be able to override the process's timescale (low priority)
   > Whether Reactant works or not remains to be seen. Enzyme is even more worrisome and may require hand-writing derivatives
   >
   > Restrictions: All acceptable. While each variable belongs to one scale only, it may have multiple accumulators. Elaborate a little on "slow variables can't be solved implicitly or have closures"
   >
   > The switch as a timestepper wrapper: Seems acceptable
   > Choices 2 and 3 are the logical choice.

   - Design notes moved to `docs/dev/notes/2026-12-02_NOTE_multiscale_timestepping_design.md`.
   - Model year defined by `convert_dt` (365 days); open decision 1 closed.
   - Timescale overrides added as a low-priority item; open decision 2 closed.
   - Reactant and Enzyme marked as unestablished, with an early feasibility step, hand-written Enzyme rules as fallback, and the option to merge with a backend unsupported.
   - Many-to-many accumulators specified.
   - Explanation of the implicit restriction added.
   - The closure restriction was dropped after review of `closure!`; it is replaced by an idempotency requirement and a note on step changes of diagnosed fast quantities.
   - Implementation order added.
