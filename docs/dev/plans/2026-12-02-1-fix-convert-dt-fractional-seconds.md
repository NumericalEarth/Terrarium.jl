# Fix `convert_dt` for periods with fractional seconds

> Status: **completed**. Implemented; the utilities test file and the full test suite pass, and the draft doc build reports only network-related errors.

Date of initial draft: 2026-12-02

Author: Claude Opus 5.5 (claude-opus-5-5), Claude Code

Reviewer: Brian Groenke (brian.groenke@pik-potsdam.de)

Base revision: ba40c8a7d69caf28746a214ec2e7323dcb9f49ad

## Originating prompt

> ```
> [ Info: Running simulation for 60 days
> ERROR: LoadError: InexactError: divexact(Int64, 1.04545125e7)
> Stacktrace:
>   [1] divexact
>     @ .../Dates/src/periods.jl:379 [inlined]
>   [2] convert
>     @ .../Dates/src/periods.jl:405 [inlined]
>   [3] convert_dt
>     @ .../Terrarium.jl/src/utils/time.jl:11 [inlined]
> ```

> How do you want to handle the fractional-second convert_dt bug? Both (script workaround now, plus a plan doc and a new bg/ branch and worktree for the one-line src fix). Base branch: main.

## Problem description

Converting a `Period` to a number of seconds with `convert_dt(::Type{<:Number}, ::Period)` throws an `InexactError` whenever the period is not a whole number of seconds, e.g. `convert_dt(Float64, Millisecond(1500))`.
The method converts the period to `Second` first, and `Dates` only converts `Millisecond` to `Second` exactly.

This is reached through `timestamp` whenever an input time series with numeric times (e.g. a `FieldTimeSeries` with times in seconds) is read with a `DateTime` model clock, which is the case for every input of a Terrarium model coupled to SpeedyWeather (`src/input_output/input_sources.jl`, `t = timestamp(eltype(source.fts.times), source.reftime, clock.time)`).
The difference `clock.time - reftime` is a `Millisecond`, and it has a fractional number of seconds as soon as a time step does.
In `examples/simulations/speedy_wet_land.jl` at T128, the atmospheric time step is 225 s and the first `Leapfrog` half steps are 112.5 s, so the land clock reaches a fractional second after the first step and the lookup of the leaf area index time series fails.
At T32 and T64 the half steps happen to be whole seconds, which is why this has not shown up before.

## Background

`src/utils/time.jl`:

```julia
convert_dt(::Type{NF}, Δt::Period) where {NF <: Number} = convert(NF, convert_dt(Second, Δt).value)
```

The conversion to `Second` is also what handles `Month` and `Year` (approximated as 30 and 365 days) via the dedicated `convert_dt(::Type{P}, ::Month)` and `convert_dt(::Type{P}, ::Year)` methods, so that behavior must be kept.
The conversions *to* a `Period` (e.g. `convert_dt(Second, 1.5)`) intentionally throw for inexact values, which is tested in `test/utils.jl`, and are not changed.

## Summary of changes

In `src/utils/time.jl`, convert via milliseconds instead of whole seconds:

```julia
convert_dt(::Type{NF}, Δt::Period) where {NF <: Number} = convert(NF, convert_dt(Millisecond, Δt).value / 1000)
```

The division is done in `Float64` before converting to `NF`, so that large millisecond counts do not lose precision in `Float32` before the division.
`Month` and `Year` still go through their dedicated methods, now targeting `Millisecond`.
Periods finer than a millisecond (`Microsecond`, `Nanosecond`) with a fractional number of milliseconds still throw, as they do now for fractional seconds; Terrarium and SpeedyWeather do not use them.

## Testing and verification

Add to the `Time utilities` test set in `test/utils.jl`:

- `convert_dt(Float64, Millisecond(1500)) == 1.5` and `convert_dt(Float32, Millisecond(112_500)) == 112.5f0`.
- `timestamp(Float64, reftime, reftime + Millisecond(10_454_512_500)) == 10_454_512.5`, the value from the original error.
- `convert_dt(Float64, Month(1)) == 30 * 24 * 3600` to check that the `Month` approximation is kept.

Run `test/utils.jl` via TestEnv and then the full suite with `Pkg.test()`, followed by the draft documentation build.
The Enzyme and Reactant suites are not affected (no changes to extensions or kernels) and are left to CI.

## Documentation changes

None; the docstring of `convert_dt` already describes the intended behavior.

## Known limitations

None beyond the sub-millisecond periods noted above.

## Future work

Once merged, drop the `Δt_at_T32 = Minute(16)` workaround in `examples/simulations/speedy_wet_land.jl` (branch `bg/update-readme`) and return to `Minute(15)`.

## Revision log
