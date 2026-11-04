# Add support for multiscale (nested) time stepping

> Status: **planned**. Revisions 2 to 4 (integrator-level scales, single clock, `Timescale` type, `Timescales` tuple alias with step sizes set by models and users) await review; no implementation has started.

Date of initial draft: 2026-11-04

Author: Claude Opus 5.5 (`claude-opus-5-5`), Claude Code (VS Code extension)

Reviewer:

Base revision: 54a9929e38b16b61a5c41b8f368795ba3ab858ac (branch `bg/multiscale-timestepping`, based on `bg/implicit-timestepping`, i.e. PR #196)

## Originating prompt

> Please draft an implementation plan for multiscale timestepping, see this GitHub issue:
>
> https://github.com/NumericalEarth/Terrarium.jl/issues/147
>
> Note that this branch is based on bg/implicit-timestepping to avoid conflicts.

## Revision log

> **Revision 1, 2026-11-04 (Claude Opus 5.5).** Initial draft.
> It composed the scales in a new `Multiscale` timestepper with one sub-stepper per scale and tracked them with a `MultiClock` of per-scale counters.

> **Revision 2, 2026-11-04 (Claude Opus 5.5).** Reviewer prompts:
>
> > I don't understand the rationale for change 1. Why the `Multiscale` timestepper? That means that multiscale models have to support both multi- and single-scale timesteppers.
>
> > Before you write it up, let's also think about `MultiClock`. Is there a way to maintain a single `Clock`? Should we force the `Clock` to always be a `Dates.TimeType`?
>
> > What if the time step isn't fixed? Does this still work?
>
> > Ok drop MultiClock and update the plan
>
> Changes:
> (a) The `Multiscale` timestepper is dropped.
> As the issue proposes, the integrator resolves the scales and steps each scale's variables with the model's single timestepper, restricted to that scale's names.
> This removes the second configuration that multiscale models would otherwise have to support, the per-scale caches, and the cache-swapping state rebuild (formerly risk R2).
> The cost is that all scales use the same scheme.
> (b) `MultiClock` is dropped.
> Whether a scale is due is a stateless function of the time: each slow scale steps on a fixed grid `t₀ + n·hₖ`.
> The model time is kept by the existing Oceananigans `Clock`, which now always stores `Float64` seconds (with `kernel_time_type = NF` for kernels) and is snapped to whole milliseconds on each tick, so that grid comparisons are exact (superseded by revision 4 (e)).
> A `Dates.TimeType` clock is not required (reviewer decision D9).
> (c) Variable step sizes are supported: a requested step is split at slow-scale grid points, so slow steps always land exactly on their grid and no divisibility between the requested step and the slow step sizes is needed.
> (d) The fastest scale is stepped with the requested step (pieces of it), never subcycled, so single-scale models behave exactly as today (reviewer decision D4).

> **Revision 3, 2026-11-04 (Claude Opus 5.5).** Reviewer prompts:
>
> > On point 2, why does the time scale need to be another explicit argument? Can't we always just convert the timestep to the next `Period` that is < dt?
>
> > I think `scale::Type{Day}` might look a bit arcane/ugly, so perhaps we should make a wrapper type `Timescale{Day}`...?
>
> Changes:
> (a) B5.2 records why the scale cannot be derived from the step size: the unit of a step depends on its value (pieces of a split step, adaptive steps), which is type unstable, and steps of different scales can share a unit.
> (b) Scales are represented by instances of a new singleton type `Timescale{P <: Dates.FixedPeriod}` instead of bare `Period` types.
> Besides reading better in signatures, this is needed for type stability: a tuple of types such as `(Day, Second)` has type `Tuple{DataType, DataType}`, which hides the scales from the compiler, and Julia does not reliably specialize on `Type` arguments that are only passed through.
> `timescale(process)` returns a `Timescale`, its constructor validates that `P` is a fixed period, and `isless` orders scales by `oneunit(P)`.
> (c) The integrator struct formerly called `Timescales` is renamed `TimescaleSchedule`, to avoid confusion with `timescale`, `timescales`, and `Timescale`.

> **Revision 4, 2026-11-04 (Claude Opus 5.5).** Reviewer prompts:
>
> > Change `TimescaleSchedule` back to `Timescales` and just make it alias of a tuple of `Timescale`s, if possible.
>
> > Why the need to use integer milliseconds? Can't we use floating point seconds?
>
> > Apply the `Float64`-seconds design into revision 4
>
> Changes:
> (a) `TimescaleSchedule` is removed; `Timescales` is the alias `const Timescales = Tuple{Vararg{Timescale}}`, and the `ModelIntegrator` holds the resolved `Timescales` of its model.
> (b) To make this possible, each resolved `Timescale` carries what the schedule used to hold for it: the names of its prognostic variables as a type parameter and its step size as a field (`Timescale{P, names, D}` with `Δt::D`).
> `Timescale` is therefore no longer a singleton, but its type is still concrete, and methods still dispatch on `::Timescale{Day}`.
> (c) Processes declare only the label, as the issue requires (a scale is an order of magnitude and does not prescribe a step size): the public constructor is `Timescale(P)`, and a declared `Timescale` carries no step size (`Δt::Nothing`).
> Step sizes are attached only when the scales of a model are resolved, from a model-level default `default_timestep(model, scale)` (one unit of the label unless the model specializes it) and the user's `timesteps` overrides.
> (d) The grid origin `t₀` is dropped: `initialize!` resets the clock to zero (Oceananigans' `reset!`), so every scale grid starts at time zero.
> This also keeps the grid fixed in absolute model time across restarts.
> (e) The scale-grid arithmetic of D4 works in `Float64` seconds instead of integer milliseconds, and the per-tick millisecond snapping of the clock (revision 2) is dropped.
> Grid points `n·hₖ` of whole-second step sizes are exact in `Float64`, the clock is assigned the grid point (rather than incremented) whenever a piece ends on one, which discards any accumulated rounding, and a tolerance absorbs near misses from adaptive steps.
> The `Float64` clock is kept: a `Float32` clock (or one counting in days) has the same relative precision and cannot represent sub-daily steps exactly.

## Problem description

Land surface processes span characteristic time scales from seconds (soil heat conduction, Richards flow, surface energy balance) to days and years (vegetation carbon allocation, vegetation dynamics, phenology).
Terrarium currently advances every prognostic variable of a model with one timestepper and one step size.
Issue #147 asks for *multiscale* (nested) time stepping, in which slow components are advanced with large steps while fast components take many small steps in between.
This is a prerequisite for #137 (a functional vegetation model), whose PALADYN-derived carbon and vegetation dynamics were designed for daily steps but must run alongside sub-hourly soil and snow physics.

The issue proposes the following design (summarized):

1. Each process declares a single `timescale(::Process)`, returning a `Dates.Period` *type* (an order of magnitude, not a step size).
2. Models collect the time scales of their processes; a model may therefore have several.
3. The `ModelIntegrator` sorts the time scales in descending order and tracks them with a new `MultiClock` composed of one `Clock` per scale.
4. `timestep!` accepts only `Dates.Period` step sizes, which are converted to `NF` only where tendencies are applied.
5. In each `timestep!`, the integrator determines which scales are due and loops over them in descending order (fastest innermost).
6. Models may provide `timestep!` dispatches per scale, e.g. `timestep!(integrator, model::LandModel, Δt::Year)`.
7. Only the transient prognostic state is visible to every component; there is no history buffer and no delay differential equation.
   Time averages needed by slow components must be accumulated as prognostic variables.

The issue also states that both options, a single shared intermediate time scale (enabled by implicit stepping, #196) and nested time steps, should be supported.

## Background

### B1. The timestepping system on this branch

The IMEX work (#196, plan `docs/dev/2026-09/2026-09-20_PLAN_01_implicit_explicit_timestepping.md`) reshaped the timestepping system in ways that this plan builds on directly:

- `ModelIntegrator` (`src/timesteppers/model_integrator.jl`) holds an Oceananigans `Clock`, the model, the inputs, and the `StateVariables`.
  The same `Clock` object is `state.clock`, which input sources, boundary conditions, and `KernelFunctionOperation`s read.
- `timestep!(integrator, Δt)` converts `Δt` to `NF` seconds immediately (`convert_dt(NF, Δt)`) and calls `timestep!(integrator, timestepper, Δt)`.
- A single timestepper is dispatched via its `timestepping` trait to `timestep!(integrator, timestepper, ::Timestepping, Δt)`, which steps *all* prognostic names through `timestep!(integrator, timestepper, Δt, names)` and then ticks the clock.
  `ForwardEuler` and `Heun` already implement the `names`-restricted method, and `explicit_step!(state, grid, timestepper, Δt, names)` already steps a subset of prognostic variables (recursing into namespaces).
- `IMEX` resolves a `Timestepping` class per prognostic variable at `initialize` (`timestepping(var, model, imex)`) and stores the classes as a type parameter of `IMEXCache`, so that the routing is resolved at compile time (`prognostic_names(state, cache, class)` is `@generated`).
  `IMEX`'s `timestep!(integrator, ::AbstractIMEX, Δt)` steps every prognostic variable and ticks the clock itself; there is no `names` method.
- Processes that need to know how a variable is integrated receive the model's timestepper and call `timestepping(timestepper, state, Val(name))`.
- The model hook `timestep!(state, model, timestepper, Δt)` applies post-step corrections (snow constraints in `LandModel`), followed by `closure!`.
- `update_state!` always resets all tendencies and calls `update_inputs!`, `compute_auxiliary!`, `compute_boundary_conditions!`, and (optionally) `compute_tendencies!` for the whole model.

### B2. Clock, step sizes, and units

- `convert_dt` (`src/utils/time.jl`) treats numbers as seconds and approximates `Month` as 30 days and `Year` as 365 days.
- Kernels receive `Δt` as a plain `NF` (a traced `NF` under Reactant).
- `ForwardEuler` and `Heun` store `Δt::NF` in seconds; `default_dt(::IMEX)` delegates to the explicit partner; `BackwardEuler` has no step size.
- Terrarium's host `default_clock(model)` and the `StateVariables` constructors build `Clock(time = zero(NF))`, so the clock time is a `Float32` when `NF = Float32`.
  After one year (about 3.15 × 10⁷ s), the spacing of representable `Float32` times is 2 s, so the model time drifts and comparisons against a daily grid are unreliable.
- The Oceananigans clock (`Oceananigans.TimeSteppers.Clock{TT, KT, …}`) separates the stored time type `TT` from the `kernel_time_type` `KT` passed to kernels.
  Oceananigans' Reactant clock, which Terrarium already uses for `ReactantState` models, stores `Float64` time and sets `kernel_time_type = FT`.
  A `Float64` sum of whole-second steps is exact up to 2⁵³ s.
- Oceananigans also supports `DateTime` clocks, which tick by adding `Nanosecond` offsets and pass the `DateTime` itself to kernels by default.
- About 105 call sites in `test/` and `examples/` pass `Δt` as a real number.

### B3. Reactant

- `run_timesteps!` for a `ReactantState` integrator (`ext/TerrariumReactantExt/integrator.jl`) compiles the whole loop into a single `stablehlo.while` via `Reactant.@trace for`, with `track_numbers = false`, so `Δt` and other Julia numbers in the loop body are compile-time constants.
- Inside the traced loop, `clock.time` and `clock.iteration` are traced.
  A Julia `if` on them fails; data-dependent branching requires `@trace if` (both branches compiled, identical return types) or branchless selection.
- A `DateTime` wraps a concretely typed `Int64` and therefore cannot hold a traced number; a `DateTime` clock would not advance inside the compiled loop.
- Changing `Δt` or the step count already triggers recompilation.

### B4. Vegetation processes and their time scales

Survey of `src/processes/vegetation/`:

| Process | Prognostic variable | Current form | Natural time scale |
|---|---|---|---|
| `PALADYNCarbonDynamics` | `carbon_vegetation` | turnover in yr⁻¹, converted to s⁻¹; driven by the `net_primary_production` input (kg/m²/s) | days |
| `PALADYNVegetationDynamics` | `vegetation_area_fraction` | `γv_min` in yr⁻¹, converted to s⁻¹ | days to years |
| `PALADYNPhenology` | `growing_degree_days` | continuous ODE (K d), relaxation time in days, driven by air temperature | sub-daily forcing, daily response |
| photosynthesis, stomatal conductance, respiration, root distribution, plant-available water | none (auxiliary only) | evaluated in one fused auxiliary kernel together with the slow carbon auxiliaries | sub-daily |

Two consequences matter for this plan.
First, the fast auxiliaries (photosynthesis and stomatal conductance) drive transpiration and the surface energy balance, so they must remain on the fast scale; only the carbon and vegetation dynamics are candidates for a slow scale.
Second, if the carbon dynamics are stepped once per day from the *instantaneous* net primary production, the result depends on the time of day at which the slow step occurs (e.g. zero at midnight).
The slow components therefore need a time-averaged driver accumulated on the fast scale, exactly as the issue anticipates.

The survey also found a likely pre-existing unit/name mismatch in `PALADYNAutotrophicRespiration` (`daily_leaf_respiration` declared in g/m²/s while the photosynthesis output is `leaf_respiration`).
This is out of scope and should be filed as a separate issue.

### B5. Deviations from the issue design, and why

The plan follows the issue's structure (process time scales collected by the model, scales resolved and stepped by the integrator in descending order, scale-specific model behavior, `Period` step sizes, no history buffer) with these changes:

1. **No `MultiClock`; a single clock.**
   Each slow scale steps on a fixed grid of times `n·hₖ`, so whether it is due is a stateless function of the current time.
   Per-scale clocks would add state that must be reset, checkpointed for restarts, and traced under Reactant, without enabling anything the grid rule cannot do.
   The model time stays in the existing Oceananigans `Clock`, which Oceananigans `Simulation`s, output writers, and input sources read directly.
2. **The scale is passed explicitly, not encoded in the type of `Δt`.**
   Dispatching on `Δt::Day` fails as soon as the step is expressed in another unit: a 15-minute fast step is a `Minute`, not a `Second`, and `Hour(24)` would not hit a `Day` method.
   Converting `Δt` to its largest exact unit (900 s to `Minute(15)`, `Hour(24)` to `Day(1)`) and dispatching on that type does not help either.
   The unit depends on the *value* of `Δt`, which varies when requested steps are split at grid points (D4) or chosen adaptively, so the dispatch would be type unstable.
   Steps of different scales can also share a unit: a fast IMEX step of `Hour(24)` would dispatch like a daily vegetation step, and a `Day` scale with a 36-hour step would not.
   Scale-specific model methods therefore take the scale as an argument, an instance of the type `Timescale{P}` (D1), e.g. `compute_tendencies!(state, model::LandModel, ::Timescale{Day})`.
   The integrator holds the scale at compile time anyway, since it selects the variables of each scale by type.
3. **Scales are restricted to fixed periods.**
   `Month` and `Year` have no fixed length; `convert_dt` approximates them, which would make step sizes and grids inexact.
   Scale labels and step sizes are restricted to `Dates.FixedPeriod` (`Week`, `Day`, `Hour`, `Minute`, `Second`, `Millisecond`); an annual process is labeled `Day` (or `Week`), and the model or the user sets the step size of that scale to `Day(365)` (reviewer decision D2).
4. **Real-valued `Δt` is still accepted at the public boundary.**
   Oceananigans' `time_step!(model, Δt)` and the `TimeStepWizard` produce floating-point steps, and about 105 call sites use reals.
   Reals are converted once, at entry, to `Millisecond`; everything below the entry points works with `Period`s, as the issue proposes (reviewer decision D3).
5. **The fastest scale is not subcycled.**
   The requested step is the step of the fastest scale; only the slower scales have their own step sizes.
   This keeps `timestep!(integrator, Δt)` meaning "one step of size `Δt`" for single-scale models, as today (reviewer decision D4).

## Design

### D1. Time scale API

```julia
"""
    Timescale{P <: Dates.FixedPeriod, names, D}

Characteristic time scale labeled by the `FixedPeriod` type `P` (an order of magnitude, not a step size).
A `Timescale` declared by a process carries only the label. When the scales of a model are resolved, the
integrator attaches the tuple of prognostic variable `names` integrated on the scale and its step size `Δt`.
"""
struct Timescale{P <: Dates.FixedPeriod, names, D <: Union{Nothing, Millisecond}}
    "Step size of a resolved scale (`nothing` for a declared scale); ignored for the fastest scale of a model, which takes the requested step"
    Δt::D
end

Timescale(::Type{P}) where {P <: Dates.FixedPeriod} = Timescale{P, (), Nothing}(nothing)

"""
    Timescales

Alias for a tuple of [`Timescale`](@ref)s, e.g. the resolved scales of a model in descending order.
"""
const Timescales = Tuple{Vararg{Timescale}}

"""
    timescale(process::AbstractProcess)::Timescale

Characteristic time scale of `process`.
"""
timescale(::AbstractProcess) = Timescale(Second)
```

- Scales are passed and stored as `Timescale` instances, never as bare `Period` types (see revision 3 for the type-stability reasons).
  The type of a `Timescale` is concrete, so a `Timescales` tuple is concrete too, and methods dispatch on the label alone (`::Timescale{Day}`) regardless of the step size and names.
  `Timescale(Month)` and `Timescale(Year)` are method errors, which enforces the restriction to fixed periods (D2) at the point of declaration.
  `isless` orders scales by `oneunit(P)`, and `show` prints e.g. `Timescale(Day)`.
- Processes declare only the label; there is no public constructor taking a step size.
  Step sizes are attached during resolution (D2).
- `prognostic_names(scale::Timescale{P, names}) = names` returns the variables of a resolved scale; it is a constant, resolved at compile time without a `@generated` function.
- Leaf processes declare one scale; `Timescale(Second)` is the default, so only slow processes need a method.
  Phase 2 adds `timescale(::PALADYNCarbonDynamics) = Timescale(Day)` and `timescale(::PALADYNVegetationDynamics) = Timescale(Day)`.
  `PALADYNPhenology` stays on `Second`, since its tendency is driven by the diurnally varying air temperature (reviewer decision D5).
- `timescale(var::PrognosticVariable, model::AbstractModel)` returns the scale of the leaf process that declares `var` as prognostic, found by walking `processes(model)` recursively and matching `prognostic_variables(variables(process))` (the same pattern `LandModel` already uses to find the snow variables).
  Models may specialize it, mirroring `timestepping(var, model, imex)`.
  Resolution happens on the host; a prognostic name declared by processes of different scales is an `ArgumentError`.
- `timescales(model)` returns the resolved `Timescales` of the model: one `Timescale` per distinct label, sorted in descending order, each with the names of its prognostic variables in its type and its step size from D2, e.g. `(Timescale{Day, (:carbon_vegetation, :vegetation_area_fraction), Millisecond}(Day(1)), Timescale{Second, (:internal_energy, …), Millisecond}(Second(1)))`.

### D2. Integrator-level scale resolution

`initialize(model; …)` calls `timescales(model)` on the host, applies any overrides, and stores the result in a new `ModelIntegrator` field `timescales::TS` with `TS <: Timescales`.
There is no separate schedule type: the tuple holds everything the stepping loop needs.

- The step size of each scale comes from the model: `default_timestep(model::AbstractModel, ::Timescale{P})` returns `oneunit(P)` (so `Timescale(Day)` steps by `Day(1)`), and models may specialize it, e.g. to step an annual vegetation component by `Day(365)`.
  Declaring a scale is therefore enough for the common case.
- Users override step sizes with a keyword argument, e.g. `initialize(model; timesteps = (Day => Day(2),))`, which rebuilds the corresponding `Timescale`.
  Overrides must be fixed periods, and step sizes must decrease strictly from slow to fast scales; violations throw an `ArgumentError`.
- The fastest scale's step size is ignored; it is stepped with the requested `Δt` (D4).
- A model with a single scale gets a one-element `Timescales`, and the integrator takes exactly the current code path.
- Single-rate stepping of a multiscale model (the issue's "shared intermediate time scale" option) is requested with `initialize(model; multiscale = false)`, which merges all scales into one (reviewer decision D8 for the keyword name).
  It then follows the same single-scale code path, not a separate configuration.

**Timestepper.**
All scales are stepped by the model's single timestepper, restricted to the names of the scale, via the existing `timestep!(integrator, timestepper, Δt, names)`.
Phase 0 adds the corresponding `names` method for `AbstractIMEX`, which intersects the implicitly routed names with `names` and skips the implicit solve when the intersection is empty (the existing `isempty` guard).
A slow step under `IMEX(ForwardEuler(NF), BackwardEuler(NF))` is therefore a forward Euler step of the slow variables, since none of them is routed to the implicit sub-stepper.
The timestepper cache, the `timestepping` routing, and every existing scheme are unchanged.
The price is that all scales share one scheme (see "Known limitations").

### D3. Clock

- There is a single Oceananigans `Clock`, shared by the integrator and `state.clock`, as today.
- Its time is always stored as `Float64` seconds, with `kernel_time_type = NF`, so kernels and boundary condition functions still receive `NF` (the Oceananigans Reactant clock already works this way).
  This changes `default_clock` and the `StateVariables` constructor defaults (Phase 0).
- Scale-grid arithmetic (D4) is done in `Float64` seconds, the unit of the clock.
  For whole-second step sizes (all slow scales in practice), every grid point `n·hₖ` is an integer and exactly representable up to 2⁵³ s, so whether `t` lies on a grid is an exact `==` comparison.
- When a piece of a step ends on a grid point, the clock is *assigned* that grid point instead of being incremented.
  Rounding accumulated from arbitrary (e.g. adaptive) step sizes between grid points is thereby discarded at every grid point and never builds up.
- A requested step whose end falls within a tolerance `ε` of the next grid point (a single named constant, e.g. 1 μs) is treated as ending on it.
  Without this, rounding can leave the clock 10⁻¹¹ s short of the grid point, and the next call would take a sliver step that costs a full model evaluation.
- A `Float32` clock, or one counting days instead of seconds, would not do: floating-point precision is relative, so after one year either one has a resolution of about 2 s, and sub-daily steps such as 1/96 day are not exactly representable.
  The `Float64` time costs nothing in kernels, which receive `NF` via `kernel_time_type`; it would only matter on devices without `Float64` support, for which an integer clock is the fallback (see "Known limitations").
- Every scale grid starts at time zero: `initialize!` resets the clock with Oceananigans' `reset!`, which sets the time to zero, so no grid origin needs to be stored.
  The grids are therefore fixed in absolute model time, also across restarts, and calendar alignment (e.g. daily steps at midnight) follows from a model time origin at midnight.
- `Dates.TimeType` clocks are not required (reviewer decision D9): they cannot be traced under Reactant (B3), and kernels and boundary condition functions would need an epoch to convert them to `NF` seconds.
  Optional support on CPU and GPU can be added later without changing this design.

### D4. Step semantics

Let the slow scales be ordered `k = 1, …, m−1` from slowest to fastest with step sizes `h₁ > h₂ > … > hₘ₋₁`, and let scale `m` be the fastest scale.
`timestep!(integrator, Δt::Period)` advances the model from `t` to `t_end = t + Δt` with the following loop, in `Float64` seconds:

```
while t < t_end
    for k in 1:m-1                       # slowest first
        if t == n·hₖ for some integer n  # on the grid of scale k
            step the variables of scale k by hₖ, using the state at t
        end
    end
    g = next grid point after t of any slow scale
    if |t_end - g| < ε                   # near miss: end exactly on the grid point
        t_end = g
    end
    b = min(t_end, g)
    step the variables of scale m by b - t and set the clock time to b   # assigned, not incremented
    t = b
end
```

Properties of this rule:

- **Slow steps land exactly on their grid**, for any sequence of requested step sizes, because requested steps are split at grid points.
  No divisibility between `Δt` and the `hₖ` is needed, and adaptive (`TimeStepWizard`) steps work unchanged.
- **Long requested steps** that span several grid points of a slow scale step that scale once per grid point, interleaved with the fast pieces.
- **Short requested steps** step a slow scale only on the calls whose interval starts on its grid.
- **Single-scale models** have no slow grid, so the loop performs exactly one step of size `Δt`, as today.
- **Slow steps never advance the clock**; only the fastest scale ticks it.
  The clock's `iteration` is incremented once per requested step (not per piece), so that Oceananigans `IterationInterval` schedules count requested steps as today.
- **Restarts** need no additional state: the schedule depends only on `t` and the `hₖ`.

This is a *slowest-first* multirate scheme: at a grid point, the slow variables are advanced from their tendencies at that time, and the fast steps up to the next grid point then see the slow variables at their end-of-step values (zero-order hold).
It is first-order accurate in the slow step, which matches the forward Euler stepping currently used for the vegetation dynamics.
The alternative *fastest-first* ordering (advance the fast scale to the next grid point with the slow state frozen, then step the slow scale) is reviewer decision D6.

A requested step that is not on the slow grid of a scale whose step it exceeds produces a short fast piece before the grid point; this is stable (the piece is shorter than `Δt`) and only costs one extra fast step.
Adaptive step sizes *within* a slow scale are not supported, since the grid requires a fixed `hₖ` (see "Future work").

### D5. Scale-specific model behavior

Stepping scale `k` performs, through the timestepper, the usual sequence: `update_state!`, stage(s) on the names of scale `k` only, the model hook, and `closure!`.
Two model hooks gain a scale argument, with defaults that preserve current behavior:

- `compute_tendencies!(state, model, scale::Timescale)`, defaulting to `compute_tendencies!(state, model)`.
  `update_state!` receives the scale and forwards it.
  Computing tendencies of variables that are not stepped is correct but wasteful; `LandModel` and `VegetationModel` specialize this hook so that the `Second` scale skips the carbon and vegetation dynamics and the `Day` scale skips the soil, snow, and surface hydrology tendencies.
- `timestep!(state, model, timestepper, scale::Timescale, Δt)`, defaulting to the existing `timestep!(state, model, timestepper, Δt)`.
  This is the scale-specific model `timestep!` of the issue.

With a single scale (including `multiscale = false`), the scale argument is the only scale and the defaults reduce to the current calls, so models never maintain two configurations.

`compute_auxiliary!` remains unrestricted in this plan: every scale step recomputes all auxiliaries.
Since slow steps are rare, the overhead is small; splitting the fused vegetation auxiliary kernel into fast and slow parts is future work.

### D6. Fast-to-slow coupling

Slow processes read only the transient state, per the issue.
Where a slow process is driven by a fast, diurnally varying quantity, a time-averaged prognostic variable on the fast scale provides the driver.
Phase 2 adds, for the carbon dynamics, a running mean of the net primary production governed by the exponential smoothing ODE

    d x̄ / d t = (x − x̄) / τ,

with `x` the instantaneous net primary production and `τ` an averaging time scale (default one day), as proposed in #137 for phenology.
This is continuous in time, differentiable, and consistent with the project rule against discrete-time dynamics.
Its drawback is that a smoothing window of one day still passes about 16% of the amplitude of a diurnal cycle (the gain `1/√(1 + (ωτ)²)` with `ω = 2π/day`), so the slow step sees a weakly time-of-day-dependent driver; a longer `τ` reduces the ripple at the cost of lag.
The alternative is an exact accumulator `∫ x dt` over each slow interval, reset by the slow step; it gives the exact interval mean but introduces a discrete reset, which the project rules only allow with explicit justification.
The choice is reviewer decision D7.

### D7. `Period` step sizes

- `ForwardEuler` and `Heun` store `Δt::Millisecond`; their constructors accept any `FixedPeriod` or a real number of seconds and convert to `Millisecond`.
  `default_dt` therefore returns a `Millisecond`.
- `timestep!(integrator, Δt)`, `run!(integrator; Δt, period)`, and `Oceananigans.TimeSteppers.time_step!` accept a `FixedPeriod` or a real (seconds); reals are converted once to `Millisecond` with `convert_dt(Millisecond, Δt)`.
  Below these entry points, `Δt` is a `Period` until the stepping loop of D4 converts it to `Float64` seconds for the grid arithmetic; it is converted to `NF` only in `explicit_step!` and `implicit_step!`, where `convert_dt(NF, Δt)` already exists.
- `get_steps` uses exact integer division of periods; a `period` that is not a multiple of `Δt` keeps the current behavior (floor, with the existing warning when `period < Δt`).
- Under Reactant, `Δt` remains a compile-time constant (it already is, via `track_numbers = false`), so no traced period arithmetic is needed.
- Enzyme: `Δt` is not differentiated, so a `Period` argument (marked `Const`) is unproblematic; this is checked by the existing differentiability tests.

## Summary of changes

### Phase 0: behavior-preserving refactoring

1. Thread `Δt::Period` from the public entry points down to the conversion sites (D7), including the Reactant and checkpointing extensions.
2. Move the clock tick out of the timestepper-level `timestep!` methods into a single call site in the integrator-level step, so that a scale can be stepped without advancing the clock.
   Heun's internal `tick_stage!` and restore logic remain.
3. Add `timestep!(integrator, ::AbstractIMEX, Δt, names)`; the existing method calls it with all prognostic names.
4. Store the clock time as `Float64` with `kernel_time_type = NF` in `default_clock` and the `StateVariables` constructors (D3).

All existing tests must pass without modifying any numerical assertion.
The final states of the IMEX `LandModel` regression runs must be bitwise identical in `Float64`; in `Float32`, differences may only arise from the more accurate clock time and must be explained if they occur.

### Phase 1: multiscale infrastructure

1. `Timescale`, `timescale(process)`, `timescale(var, model)`, and `timescales(model)` (D1), in a new `src/timesteppers/timescales.jl`.
2. The `Timescales` alias, `default_timestep`, the `ModelIntegrator` field, the `timesteps` and `multiscale` keywords of `initialize`, and the stepping loop of D4, in `src/timesteppers/timescales.jl` and `model_integrator.jl`.
3. Scale arguments for `update_state!`, `compute_tendencies!`, and the model hook (D5).
4. Exports: `Timescale`, `Timescales`, `timescale`, `timescales`.

### Phase 2: vegetation on a daily scale

1. `timescale(::PALADYNCarbonDynamics) = Timescale(Day)` and `timescale(::PALADYNVegetationDynamics) = Timescale(Day)`.
   With integrator-level resolution, this makes every `LandModel` and `VegetationModel` with these processes multiscale by default.
2. The smoothed net primary production prognostic variable (D6) and its use as the driver of the carbon dynamics.
3. Scale-specific `compute_tendencies!` for `LandModel` and `VegetationModel`.

### Phase 3: Reactant and differentiability

1. In `TerrariumReactantExt`, the traced body of `run_timesteps!` is one requested step.
   Splitting a step at grid points produces a data-dependent number of pieces, which cannot be traced; under Reactant, the slow step sizes must therefore be multiples of `Δt` and the start time must lie on the requested-step grid (validated on the host before compilation).
   Each traced step then consists of the due slow scales followed by one fast step of size `Δt`.
2. The due check uses `@trace if` on the traced `Float64` clock time.
   If `@trace if` fails to raise for the full model step, fall back either to branchless masking (step with `Δt = 0` when not due), which computes the slow step every time but is cheap since slow steps are few, or to restructuring the loop into an outer loop over slow steps with a static inner loop of `hₖ ÷ Δt` fast steps.
   This is a spike with an explicit go/no-go at the start of the phase.
3. Enzyme test of a two-scale toy model.

### Phase 4: documentation and example

See "Documentation changes".

## Testing and verification

- **Toy model** (new `test/timestepping/multiscale_tests.jl`): two linear ODEs declared by processes of scales `Day` and `Second`, coupled one way (the fast variable decays toward the slow one) and with exact solutions.
  Checks: first-order convergence in the slow step; exact agreement with `multiscale = false` when the slow step equals the requested step; the slow scale is stepped exactly once per grid point, at the grid times, for requested steps shorter than, equal to, and longer than `h₁`.
- **Variable step sizes:** a run with a random sequence of non-integer requested steps (e.g. drawn uniformly from 10 s to 1000 s) summing to a fixed period steps the slow scale at exactly the same times and the same number of times as a run with constant steps, and takes no sliver steps shorter than `ε`.
- **Long Float32 run:** one simulated year with `NF = Float32` and `Δt = Minute(15)`, verifying the exact number of daily steps, that every slow step occurs at a time exactly equal to its grid point, and an exact final clock time (guards D3).
- **Restart:** stopping a run between slow grid points and continuing it reproduces the uninterrupted schedule.
- **Validation errors:** non-fixed periods (`Month`, `Year`), non-decreasing step sizes, conflicting scales for one variable, and, under Reactant, slow step sizes that are not multiples of `Δt` all throw `ArgumentError`.
- **Routing:** with an `IMEX` timestepper, soil energy and water are integrated implicitly on the fast scale exactly as in a single-scale model, and slow steps perform no implicit solve.
- **Type stability and allocations:** `@inferred` and `@allocated` checks on the multiscale `timestep!`.
- **Phase 0 regression:** the full suite passes unchanged; bitwise identical `Float64` `LandModel` final states.
- **Vegetation (Phase 2):** a `LandModel` run over one year comparing multiscale stepping with `multiscale = false` at 15 minutes; vegetation carbon must agree within a tolerance set by the smoothing error, and the vegetation carbon budget (net primary production in minus turnover out) must close to roundoff.
- **GPU:** run through the existing CUDA CI.
- **Reactant (Phase 3):** parity test in `test/reactant/` between host and compiled runs of the toy model and of a `LandModel` with two scales; gradient test in the style of `test/reactant/autodiff.jl`.
- **Enzyme (Phase 3):** gradient of the toy model's slow variable with respect to a fast-process parameter, checked against finite differences.
- Per the project rules, the full suite is followed by a draft doc build (`julia --project=docs docs/make.jl --local --draft`).

## Documentation changes

- `docs/src/running/time_stepping.md`: a "Multiscale time stepping" section covering scales, step sizes and the `timesteps` and `multiscale` keywords, the step semantics of D4, and the coupling guidance of D6.
- `docs/src/extending/implementing_processes.md`: how and when to declare `timescale`.
- `docs/src/models/vegetation_model.md` and `land_model.md`: the daily scale of the carbon and vegetation dynamics and the smoothed driver.
- `docs/src/running/reactant.md`: the restrictions on step sizes under Reactant.
- A short example comparing single-rate and multiscale stepping of a vegetated `LandModel`, extending the time stepping example added on this branch.
- Docstrings with `jldoctest` blocks for `Timescale`, `timescale`, and `timescales`.

## Known limitations

- All scales are stepped by the model's single timestepper; a different scheme per scale (e.g. Heun for a slow scale under an IMEX fast scale) is not possible.
- Slowest-first multirate stepping is first order in the slow step, and the fast components see slow variables as piecewise constant.
- Auxiliaries are recomputed for the whole model at every scale step (D5).
- Only one slow scale is exercised by the existing processes; more scales are supported by the design but only tested with the toy model.
- Only fixed periods are supported, and slow step sizes are constant.
- The fastest scale is not subcycled, so a requested step must be small enough for the fast physics (as today).
- Under Reactant, slow step sizes must be multiples of the requested step.
- The clock time is a `Float64`, which a traced Reactant clock keeps on the device; devices without `Float64` support would need an integer (e.g. `Int64` millisecond) clock with conversions to seconds at every interface that reads the time.
- Slow step sizes must be whole seconds for grid points to be exact in `Float64`.

## Future work

- Split the fused vegetation auxiliary kernel so that slow auxiliaries are computed only on slow steps.
- Adaptive step sizes for slow scales, which would need per-scale "next update" state.
- Optional `DateTime` clocks on CPU and GPU for calendar-aware schedules.
- Per-scale timestepping schemes, if a need arises, e.g. as a per-scale override of `timestepping`.
- Higher-order multirate schemes (e.g. multirate infinitesimal step or multirate Runge–Kutta methods) once higher-order IMEX partners exist.
- Time-averaged drivers for phenology and vegetation dynamics, and multiple PFTs (#137).
- Fix the respiration unit and name mismatch (B4) in a separate PR.

## Reviewer decisions

- **D1.** Resolve scales in the integrator with the model's single timestepper (D2), and pass the scale explicitly as a `Timescale` instance rather than encoding it in the type of `Δt` (B5.2, D1).
- **D2.** Restrict scales and step sizes to `FixedPeriod` types, with annual processes on the `Day` or `Week` scale (B5.3)?
- **D3.** Keep accepting real-valued `Δt` (seconds) at the public entry points, converted once to `Millisecond`, rather than accepting only `Period`s as the issue proposes (B5.4)?
- **D4.** Step the fastest scale with the requested step and never subcycle it (B5.5), so that `run!(integrator; Δt = Day(1))` remains a single fast step of one day?
- **D5.** Keep `PALADYNPhenology` on the fast scale?
- **D6.** Slowest-first (proposed, as in the issue) or fastest-first ordering at slow grid points?
- **D7.** Exponential smoothing (proposed) or an exact interval accumulator with a reset for the fast-to-slow drivers?
- **D8.** Keyword names `timesteps` (slow step sizes) and `multiscale = false` (single-rate stepping) for `initialize`?
- **D9.** Keep a numeric `Float64` clock (proposed) rather than requiring a `Dates.TimeType` clock?
