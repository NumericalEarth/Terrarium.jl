# Multi-scale timestepping in Terrarium.jl: design notes

## Summary

The goal is to let each process in Terrarium declare its own timescale (hourly, daily, yearly, …). The integrator updates a process only when its time comes.

This document records:

1. the proposed design;
2. problems found in it, with suggested fixes;
3. a design for **accumulation**, meaning how slow processes get the time-integrated or averaged values of fast quantities without storing past states;
4. the decisions still open;
5. how existing projects handle this.

Main points:

- `Month` and `Year` are not fixed-length periods, so the clock must be calendar-aware.
- Steps must be split at scale boundaries.
- Slow processes should fire at the **end** of their interval.
- Prognostic variables and tendencies must be **partitioned by scale**.
- Accumulators should be ordinary prognostic variables. The consumer declares them, the fast integrator integrates them, and the integrator resets them.

**Note to the code agent:** read the codebase against the "Problems" and "Accumulation" sections. For each item, identify the types and functions that would need to change: `AbstractProcess`, `AbstractModel`, `ModelIntegrator`, `Clock`, `timestep!`, the tendency/state containers, variable metadata (`AbstractVariable`), initializers, output and checkpointing. Note any conflicts with the current architecture. The checklist at the end is the working list.

---

## 1. Proposed design

- Each process implementation declares one or more timescales with a new API:

  ```julia
  timescale(::Process) = Second
  ```

  The return value is a `Dates.Period` **type**. It gives only the order of magnitude and does not set timestep sizes.

- Each `AbstractModel` implementation collects timescales from all of its processes and returns a `Tuple` of `Period` types from `timescale(::AbstractModel)`.
- `ModelIntegrator` collects all timescales and sorts them in descending order.
- A new `MultiClock` type composes several `Clock`s, one per timescale.
- `timestep!` accepts only `Dates.Period` values. These are converted to `NF` only when tendencies are actually applied.
- On each `timestep!`, the integrator checks the `MultiClock` to see which timescales are due within the requested step. For example, if only one month has passed on the `Year` clock since its last update, several `Day(1)` steps can be taken before `Year` is updated.
- The integrator loops over the active timescales within the requested step in descending order, so the shortest timescale is the innermost loop.
- Each `AbstractModel` can optionally provide a `timestep!` dispatch for the relevant timescale type, e.g. `timestep!(integrator, model::LandModel, dt::Year)`.
- **Constraint:** every model component, at every scale, sees only the current (transient) prognostic state. The integrator stores no past states, so delay differential equations are not supported, formally or informally. Any time averages needed must be accumulated directly as prognostic variables.

---

## 2. Problems and suggested fixes

### 2.1 `Month` and `Year` are not fixed-length

`Second`, `Minute`, `Hour` and `Day` are `Dates.FixedPeriod`s. `Month` and `Year` are `Dates.OtherPeriod`s.

- **Conversion to `NF` is undefined without a calendar.** How many seconds `Year(1)` is depends on the year. The clock must be calendar-aware: either `DateTime`, or CFTime.jl for the noleap/360-day calendars common in ESM forcing. A slow step's duration should be `t_now - t_last_update`, not the nominal period.
- **Sorting fails.** `Day(1) < Month(1)` throws a `MethodError`. Define an explicit rank instead:

  ```julia
  scale_rank(::Type{Second}) = 1
  scale_rank(::Type{Minute}) = 2
  scale_rank(::Type{Hour})   = 3
  scale_rank(::Type{Day})    = 4
  scale_rank(::Type{Month})  = 5
  scale_rank(::Type{Year})   = 6
  ```

  With this, the tuple of scale types can be sorted at compile time (e.g. in a `@generated` function), which keeps it type-stable.

### 2.2 Separate the dispatch type from the actual duration

`timestep!(integrator, model, dt::Year)` is good for dispatch, but the value `Year(1)` is misleading. The first interval may be partial if the run starts mid-year, and leap years differ. Suggested signature:

```julia
timestep!(integrator, model, ::Type{Year}, Δt::NF)  # Δt = actual elapsed seconds
```

### 2.3 Split steps at scale boundaries

If a scale boundary (e.g. midnight for `Day`) falls inside a requested step (e.g. `Hour(5)`), cut the step at the boundary. Oceananigans does the same thing when it shortens Δt to align with output-writer schedules. Without this, accumulators don't cover exact intervals.

Decision needed: what does "daily" mean?

- **Calendar-aligned** (midnight, Jan 1). Matches forcing data. Caveat: a Jan 1 boundary cuts the Southern Hemisphere growing season in half. LPJ-family models accept this.
- **Relative to t0.** Simpler, but doesn't line up with the calendar.

### 2.4 Make the order of slow and fast steps explicit

"Outer loop = longest scale" doesn't say whether the slow process runs **before** or **after** the fast steps inside its interval. This is first-order operator splitting, so the order is a modelling choice and should be documented.

**Recommendation:** slow processes fire at the **end** of their interval, after the enclosed fast steps, and consume what those steps accumulated. Annual allocation, establishment and mortality all need this. A recursive formulation over the sorted tuple makes the order explicit and unrolls in a type-stable way:

```julia
# scales sorted longest → shortest
function step_scales!(integ, model, (S, rest...)::Tuple, t_end)
    while integ.clock[S].time < t_end   # S's clock; boundaries are aligned
        t_next = min(next_boundary(integ.clock, S), t_end)
        step_scales!(integ, model, rest, t_next)             # fast scales first
        timestep!(integ, model, S, elapsed(integ.clock, S))  # then S fires
        reset_accumulators!(integ, S)
    end
end
step_scales!(integ, model, ::Tuple{}, t_end) = nothing
```

This is a sketch. The base case still needs to advance the clock, and the finest scale's loop takes the actual fast steps.

### 2.5 Partition prognostic variables and tendencies by scale

If e.g. `ForwardEuler` applies every tendency field on each fast step, a `Year`-scale variable with a nonzero tendency gets updated thousands of times per year.

- Each prognostic variable needs a **scale tag**, inherited from the process that declares it.
- Each scale applies **only its own tendencies**.
- A variable written at more than one scale (e.g. soil carbon gets daily litter input and annual turnover) needs **one tendency buffer per scale**.

### 2.6 Treat slow processes as maps, not ODEs

A forward Euler step of a full year is rarely appropriate. Most annual processes are discrete updates, `state ← f(state, accumulators)`. The per-scale model `timestep!` dispatch already allows this. Consider making discrete updates the default for scales of `Day` and longer, rather than reusing the tendency × Δt machinery.

### 2.7 Keep the clock on the host (AD / GPU)

With Enzyme and Reactant, the decision to fire a scale should be ordinary host-side control flow that doesn't depend on traced data. `Period`s are `Int64`, which helps. Do not let clock time become a traced number. Kernels never see the schedule; they only receive `Δt::NF`.

### 2.8 Initialization of slow outputs

Auxiliary variables produced by slow processes and read by fast ones (e.g. LAI from annual or daily vegetation dynamics) are held constant between updates. They need valid values **before the first slow step**, so initializers must cover them.

---

## 3. Accumulation

The constraint (no stored history; averages are prognostic variables) leads to a clean design if accumulators are treated as **prognostic variables that connect a source scale to a target scale**.

### 3.1 Integral accumulators: sums, means, GDD, chilling days

An accumulator `A = ∫ x dt` is a prognostic variable whose **tendency is `x`**. The existing fast-scale integrator integrates it. This gives:

- **Conservation.** Accumulated NPP is integrated with exactly the same scheme (and stage values) as the fluxes it mirrors. Carbon passed to annual allocation then matches what left the fast pools. A separate `acc += x * dt` hook could drift from the integrator.
- **Means without counters.** `mean = A / elapsed(clock, S)`. This handles 28- vs 31-day months and partial first intervals.
- **Nonlinear integrands.** e.g. GDD = `∫ max(T - T_base, 0) dt`.

### 3.2 Reduction accumulators: min and max

Min and max are not integrals, so they can't be tendencies. They need an in-place update after each fast step, e.g. `A .= max.(A, x)`, which requires a small post-step hook. AD sees a kink at ties.

### 3.3 Running means: no reset

Many "memory" variables in land models (e.g. ORCHIDEE's long-term reference temperature, 30-day running means) work better as exponential relaxations:

```
dX/dt = (x - X) / τ
```

These are ordinary fast-scale prognostic variables. They are smooth, have no reset discontinuity, and are AD-friendly. Offer them as a first-class option next to interval accumulators.

### 3.4 The consumer declares what it needs

The **slow process** declares what it consumes. The framework creates the field, adds the tendency at the source scale, and handles reset:

```julia
accumulators(::AnnualAllocation) = (
    Accumulated(:npp,             Integral(), Year),
    Accumulated(:air_temperature, Max(),      Day),
)
```

The fast process only computes `npp` as an auxiliary variable and knows nothing about the consumer. This keeps processes decoupled, in line with Terrarium's modularity goals.

### 3.5 Reset belongs to the integrator

The integrator resets accumulators after **all** processes at the target scale have run (`reset_accumulators!` in §2.4). Processes must not zero accumulators themselves, or one consumer can wipe the value before another has read it.

### 3.6 Chaining for nested statistics

"Annual mean of daily max T" is a `Max` accumulator from the fast scale to `Day`, then an `Integral` accumulator from `Day` to `Year`, fed by the daily value.

### 3.7 `lastyear`-style values

ORCHIDEE-style `gdd0_lastyear` or `precip_lastyear` need a double buffer: on reset, copy to a `*_previous` field, then zero. This keeps one value, not a history, so it does not bring in DDEs. Make it opt-in, e.g. `keep_previous = true`.

### 3.8 Restarts and output

Checkpoints must contain **both the accumulators and each scale's last-update time**. Otherwise a restart mid-year silently drops part of a year's accumulation, a classic land-model bug. Give accumulators their own variable category (e.g. `AccumulatedVariable <: AbstractVariable`) so that initialization (zero), output and checkpointing handle them explicitly.

---

## 4. Open decisions

1. Calendar-aligned or t0-relative scale boundaries (§2.3).
2. Slow processes fire at the start or end of their interval (§2.4). Recommended: end.
3. Calendar support: `DateTime` only, or CFTime.jl calendars (noleap, 360-day) too (§2.1).
4. Default update style for slow scales: discrete map or tendency × Δt (§2.6).
5. Whether `Month` is needed as a scale at all, or `Day` and `Year` are enough for now.
6. How to represent per-scale tendency buffers in the existing state containers (§2.5).

---

## 5. Prior art

- **Vivarium (vivarium-core, Python).** Processes declare their own timestep, and a discrete-event engine updates each process when its next update time arrives. The closest match to this design. vEcoli keeps a per-process `next_update_time` store. https://github.com/vivarium-collective/vivarium-core
- **ModelingToolkit.jl clocks.** Several discrete partitions, each with its own `Clock`. `Sample` and `Hold` operators handle the coupling between rates; `Hold` keeps a discrete value constant between ticks. Marked experimental. https://docs.sciml.ai/ModelingToolkit/dev/tutorials/SampledData/
- **Modelica synchronous clocks.** The formal basis for the MTK feature. Derived (sub-sampled) clocks have exact integer relationships to their base clock. https://specification.modelica.org/maint/3.6/synchronous-language-elements.html
- **Oceananigans.jl schedules.** `IterationInterval`, `TimeInterval` (supports `Dates` periods), `SpecifiedTimes`, or any `model -> Bool` function. Δt is shortened to align with output schedules. Terrarium already depends on this. https://clima.github.io/OceananigansDocumentation/stable/simulations/schedules
- **ClimaLand.jl.** Slow updates go through callbacks (`IntervalBasedCallback(period::Dates.Period, ...)`) rather than a scheduler built into the timestepper. https://clima.github.io/ClimaLand.jl/dev/APIs/Callbacks
- **ORCHIDEE.** SECHIBA (energy and water, ~30 min) plus STOMATE (carbon and vegetation, daily). STOMATE aggregates SECHIBA variables into daily values and keeps `*_lastyear` and long-term memory variables. A good reference for which accumulators a real land model needs.
- JULES (TRIFFID every N days), CLM/CTSM and LPJ-GUESS/LPJmL (daily plus annual) hard-code their multirate structure in the driver. Not checked in detail.
- **Not the same thing:** multirate ODE integrators (MRI-GARK, SUNDIALS ARKODE `MRIStep`) solve stiffly coupled fast and slow terms within one system. This design is scheduled operator splitting.

---

## 6. Checklist for the code review

- [ ] Where is `Clock` defined and used? Can it hold `DateTime` (or a CFTime type)? What would `MultiClock` replace?
- [ ] Where does `timestep!` currently take `dt::NF`? List every call site that would change to `Period` / `(::Type{S}, Δt::NF)`.
- [ ] How are tendencies stored and applied (e.g. in `ForwardEuler`)? What is needed for per-scale tendency buffers and scale-tagged prognostic variables?
- [ ] How are variables declared (`AbstractVariable`, prognostic vs auxiliary)? Where would `AccumulatedVariable` and a scale tag fit?
- [ ] How do coupled models (e.g. `LandModel`, `SoilEnergyWaterCarbon`) gather variables and processes from their components? Reuse that mechanism for `timescale(::AbstractModel)` and `accumulators(...)`.
- [ ] Where would a post-step hook go (for min/max accumulators and resets)?
- [ ] Initializers: how are auxiliary variables initialized before the first step? Slow-scale outputs need this.
- [ ] Output and checkpointing: what is saved? Accumulators and per-scale last-update times must be included.
- [ ] Is anything that the schedule decision depends on traced by Reactant or differentiated by Enzyme? Keep the clock on the host.
- [ ] Is there any interaction with Oceananigans' `Simulation`/`Clock`/callback machinery that should be reused rather than duplicated?
