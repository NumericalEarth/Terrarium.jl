# Implicit snow heat conduction under IMEX

> Status: **in progress**. Phase 1 (`BlockOperator`, with the snow drainage as a one-member block) is implemented and approved; Phase 2 is next.

Date of initial draft: 2026-12-24

Author: Claude Opus 5.5 (`claude-opus-5-5`), Claude Code

Reviewer: Brian Groenke (brian.groenke@pik-potsdam.de)

Base revision: `9129440051aa8928802c4c18fd546329f7353df0` (`main`, merge of PR #347), branch `bg/implicit-snow-energy`

## Originating prompt

> Create a new worktree and branch from main and draft an implementation plan for handling snow energy implicitly in IMEX. See: https://github.com/NumericalEarth/Terrarium.jl/issues/250

## Problem description

Under `IMEX(ForwardEuler, BackwardEuler)`, the snow meltwater drainage of a `LandModel` is implicit, but the heat conduction of the single-layer snowpack is explicit.
For a thin pack at the conduction floor (`min_snow_conduction_thickness`, half the uppermost soil cell), the explicit conduction to the surface and the soil is limited to steps of about 1000 s (`τ ≈ 2000 s`; revision 20 of the IMEX plan).
This caps the default `LandModel` step at 15 min (`default_timestepper(::Type{<:LandModel}, NF)`, `src/models/coupled/land_model.jl:195`).
At 1800 s, the 31-day ERA5-Land check of revision 21 of the IMEX plan failed in cold packs without melt (Yakutia −104.6 °C, Alaska −84.6 °C).

Issue #250 proposes:

- a per-column backward Euler step of `snow_energy`, with the surface (skin) and soil temperatures at `tⁿ`;
- conservation with the soil by recomputing the snow–soil flux after the snow solve and applying the same flux to the soil;
- reuse of the existing implicit hooks with a scalar (per column) operator, like the snow drainage `DiagonalOperator`;
- tests of the energy conservation of the snow–soil column against the atmosphere-side flux at steps of several hours, and of agreement with the explicit scheme at small `Δt`.

## Background

All references are to the base revision.

### Snow energy balance

The prognostic `snow_energy` `Ū` (J/m²) of `SingleLayerSnow` evolves as (`compute_snow_energy_tendency`, `src/processes/snow/energy/snow_energy.jl`)

    dŪ/dt = (Q_base − Q_top + Q_subl)·(W > 0) + Q_prcp,

where `Q_base = snow_basal_heat_flux` and `Q_top = snow_surface_heat_flux` are grid-cell means scaled by the snow cover fraction `f`.
Both are stored fields, computed after the surface energy balance by `compute_snow_interface_fluxes!` (`src/processes/snow/snow_interfaces.jl`):

- `Q_base = f (T_soil − T_snow) / (R_soil + R_snow)`, with `R_soil = Δz_soil / (2κ_soil)` and `R_snow = d_eff / (2κ_snow)`, `d_eff = max(d_snow, d_min)`;
- with the tiled `SurfaceEnergyBalance`, `Q_top = f·G₀(Tₛˢⁿ)`, the demand `R_net + H + LE` of the snow-covered tile at its skin temperature `Tₛˢⁿ = min(T̂ₛˢⁿ, 0 °C)` (`compute_snow_grid_surface_heat_flux!`, `src/processes/surface/surface_energy_balance.jl:572`); below the melting point it equals the conduction `Gˢⁿ = 2κ_snow (T_snow − Tₛˢⁿ) / d_eff`, while the melting-point limit is active it is independent of `T_snow`;
- with `PrescribedSurfaceEnergyBalance`, `Q_top = f·Gˢⁿ` at the prescribed skin temperature (`compute_snow_top_fluxes!`).

The soil receives the blended top flux `soil_heat_flux = Q_base + (1 − f) G` as a flux boundary condition, which enters the explicit increment `Δt G_exp` of its implicit heat step (`linearize!` of `SoilThermodynamics`, `src/processes/soil/energy/soil_energy_implicit.jl`).

### Snow energy closure

`SnowEnergyTemperatureClosure` (`src/processes/snow/energy/snow_energy_closures.jl`) recovers the temperature from `Ū` with the `FreeWater` relations.
With `d = W ρ_w / ρ_snow`, `d_eff = max(d, d_min)`, and the ice heat capacity `C_i = C_snow(ρ_snow, 0)`, the temperature is

    T(Ū) = min(Ū / (d_eff C_i) + ρ_snow L_f / C_i, 0)

on the frozen branch (`Ū < −d ρ_snow L_f`) and `T = 0` otherwise.
`T(Ū)` is continuous and nondecreasing.
`SnowEnergyTemperatureClosure` does not implement `varname`, which `BackwardEuler` uses to resolve the target field of a variable with closure.

### IMEX machinery

`timestep!(integrator, ::AbstractIMEX, Δt)` (`src/timesteppers/imex.jl:167`) stores `uⁿ` of the implicit variables, takes the full explicit step of all variables, and calls `implicit_step!` of `BackwardEuler`, followed by a single `closure!`.
`BackwardEuler` stores `Δt G_exp` of each implicit variable in its `ImplicitSolverWorkspace` and resets **all** implicit variables to `uⁿ` before calling the solver once (`src/timesteppers/backward_euler.jl`).
`Picard` solves a `SplitOperator` component by component; each component forms its explicit stage `u⁺ = u⁰ + Δt G_exp` from its current field, so changes `δ` made to a later variable's field by earlier components are kept (`src/solvers/picard.jl`).
The per-variable hooks (`linearize!`, `solve!`, `implicit_update!`, `implicit_closure!`) see only the explicit stage of their own variable.

`LandModel` builds `SplitOperator(merge(soil_operators, snow_operators))`, so the snow is solved after the soil (`src/models/coupled/land_model.jl:207`).
The drainage of `snow_water_equivalent` is linearized in `snow_liquid_fraction` and reads the ice content from `fields.snow_energy`, which is `Ū⁺` while `snow_energy` is explicit (`compute_snow_ice_content`, `src/processes/snow/snow_implicit.jl`).

`cell_diffusion_timescale(state, ::LandModel)` takes the minimum of the soil timescale (which accounts for implicit routing) and the snow timescale (which does not) (`src/timesteppers/cell_diffusion_timescale.jl:51`).

### The coupling problem between the two snow variables

Once `snow_energy` is implicit, both snow variables are reset to `uⁿ` before the solves, and each hook sees only its own explicit stage.
The two depend on each other within the step:

- the energy solve needs the snow depth after the explicit stage, `d(W⁺)`, to map `Ū` to `T`: fresh snowfall enters `Ū⁺` as `−ρ_w L_f P_s Δt` (`compute_snow_precip_heat_flux`), and with the depth of `Wⁿ` it would read as a cold anomaly of the old pack;
- the drainage needs the ice content of `Ūⁿ⁺¹` (or at least `Ū⁺`), not `Ūⁿ`.

With the current `SplitOperator`, whichever variable is solved first sees the other at `uⁿ`.
For example, if the drainage is solved first, its ice content `W_i = −Ūⁿ / (ρ_w L_f)` misses this step's snowfall, whose mass is in `W⁺`: a pack with `Wⁿ = 10 mm` of ice and 5 mm of snowfall gives `W⁺ = 15 mm` and `W_i = 10 mm`, so the fresh snow is counted as liquid water and drained.
The plan therefore solves the two snow variables jointly (section 3).

## Summary of changes

### 1. Implicit snow conduction step (formulation)

The conductive fluxes are linearized in `T_snow` with all other temperatures and all coefficients lagged at `tⁿ`.
With the melting-point indicator `m = (Tₛˢⁿ ≥ 0)` of the snow-covered tile (`m = 0` with a prescribed SEB) and the snow-top conductance `K_top` (decision 2), the implicit part of the energy tendency is

    F(T) = A − Λ T,
    Λ = f (1 / (R_soil + R_snow) + (1 − m) K_top) ≥ 0,
    A = f T_soilⁿ / (R_soil + R_snow) + f (1 − m) K_top Tₛⁿ − m Q_topⁿ,

where `Q_topⁿ` is the stored `snow_surface_heat_flux` (already scaled by `f`).
`R_snow`, `d_eff`, and `C_i` use the depth of `W⁺`, the explicit stage of `snow_water_equivalent` (section 3); `R_soil`, `T_soilⁿ`, `Tₛⁿ`, `f`, and `m` are those of `tⁿ`.
`Λ` and `A` are gated by `Wⁿ > 0`, as the explicit conduction is now, using the `snow_water_equivalent` field, which holds `Wⁿ` while the energy is solved.

Under implicit routing, `compute_snow_energy_tendency` omits `Q_base − Q_top` (but keeps `Q_subl` and `Q_prcp`), mirroring the omission of the drainage from `compute_snow_water_tendency`.
The backward Euler step is the scalar equation

    G(Ū) = Ū − Ū⁺ − Δt (A − Λ T(Ū)) = 0,

which is strictly increasing and piecewise linear in `Ū`, so it has a unique root, found exactly without iteration:

    T* = (Ū⁺ + d_eff ρ_snow L_f + Δt A) / (d_eff C_i + Δt Λ),
    Tⁿ⁺¹ = min(T*, 0),
    Ūⁿ⁺¹ = Ū⁺ + Δt (A − Λ Tⁿ⁺¹).

`T* < 0` is the frozen branch; otherwise the pack is at the melting point and its energy changes only by the (fixed) boundary fluxes at `T = 0`.
The update is conservative by construction: `Ūⁿ⁺¹ − Ū⁺` is exactly `Δt` times the flux balance at `Tⁿ⁺¹`.
Since all coefficients are lagged at `tⁿ` or `W⁺`, the result does not depend on the number of Picard iterations.

In terms of the hooks, the target is `snow_temperature` (a new `varname(::SnowEnergyTemperatureClosure) = :snow_temperature`), and the operator is a `DiagonalOperator` with diagonal `d_eff C_i + Δt Λ` and right-hand side `Ū⁺ + d_eff ρ_snow L_f + Δt A`:

1. `linearize!`: diagonal and right-hand side as above (new kernel function `compute_implicit_snow_conduction_coefficients!`);
2. `solve!`: the existing pointwise division of `DiagonalOperator`;
3. `implicit_update!`: `Tⁿ⁺¹ = min(T*, 0)` and the conservative update of `Ū` (new kernel function `compute_implicit_snow_energy_update!`); `Λ` and `A` are recomputed here from the same lagged inputs rather than stored, so the operator needs no extra fields;
4. `implicit_closure!`: the snow closure.

### 2. Conservation with the soil

The soil received `Q_baseⁿ` through `soil_heat_flux` in its explicit increment.
In the final iteration only (`Iteration{:snow_energy, :snow_temperature, true}`), so that the correction is applied once, `implicit_update!` of `snow_energy` computes the basal flux at the new snow temperature, `Q_baseⁿ⁺¹ = f (T_soilⁿ − Tⁿ⁺¹) / (R_soil + R_snow)`, and

- adds `−Δt (Q_baseⁿ⁺¹ − Q_baseⁿ) / Δz_soil` to `internal_energy` of the uppermost soil cell, which the soil step then carries into its explicit stage (the `δ` mechanism of `Picard`, which requires the snow to be solved **before** `internal_energy`);
- overwrites `snow_basal_heat_flux` and `soil_heat_flux` with the fluxes actually applied, so that the stored diagnostics close the budget of the step.

The snow–soil column then changes its energy by exactly `Δt` times the atmosphere-side flux `(1 − f) G + Q_topⁿ` (with `Q_top` linearized as above), plus the precipitation and sublimation terms.
The same correction applies when `internal_energy` is routed explicitly by a user override, since the soil field then holds its explicit `uⁿ⁺¹`.
The soil top cell temperature remains lagged in the snow step; a fully coupled snow–soil column (the snow as an extra row of the soil tridiagonal system) is left to future work.

### 3. Joint solve of the snow variables with a `BlockOperator` (decision 1)

A new operator type in `src/solvers/linear_operators.jl` groups variables that a process solves together:

```julia
struct BlockOperator{Operators <: NamedTuple} <: AbstractLinearOperator
    "Per-variable operators, keyed by prognostic variable name, in sweep order"
    operators::Operators
end
```

Unlike a `SplitOperator`, whose components are solved one after another, the variables of a block are iterated together.
A block can be a component of a `SplitOperator`, keyed by a group name, e.g. `SplitOperator((snow = BlockOperator((snow_energy = …, snow_water_equivalent = …)), saturation_water_ice = …, internal_energy = …))`.

`Picard` (`src/solvers/picard.jl`) gains a method for a block:

```julia
function implicit_step!(solver::Picard, operator::BlockOperator, workspaces::NamedTuple, state, model::AbstractModel, Δt)
    # form u⁺ = u⁰ + Δt G_exp of every block variable before any of them is solved
    fastiterate(workspaces) do workspace
        u = getproperty(state, varname(workspace.iteration))
        add_scaled!(workspace.explicit_stage, u, one(eltype(u)))
    end
    stages = map(workspace -> workspace.explicit_stage, workspaces)
    for number in 1:(solver.iterations - 1)
        block_sweep!(state, model, operator, workspaces, stages, Δt, number, Val(false))
    end
    block_sweep!(state, model, operator, workspaces, stages, Δt, solver.iterations, Val(true))
    return nothing
end

# One Gauss–Seidel sweep: the four hooks for each variable of the block in order.
function block_sweep!(state, model, operator, workspaces, stages, Δt, number, ::Val{final}) where {final}
    fastiterate(operator.operators, workspaces) do variable_operator, workspace
        iteration = Iteration(workspace.iteration; number, final)
        picard_iteration!(state, model, variable_operator, workspace.rhs, stages, Δt, iteration)
    end
    return nothing
end
```

`picard_iteration!` is reused unchanged; the hooks of block members receive the `NamedTuple` of the block's explicit stages in the `explicit_stage` argument instead of a single field.
The hook docstrings in `src/solvers/implicit_solvers.jl` are updated accordingly.

The `SplitOperator` method of `Picard` currently selects the workspace of each component by its key (`select_keys(workspaces, operator.operators)`).
It instead selects them with a helper that is resolved at compile time:

```julia
component_workspaces(::Val{name}, ::AbstractLinearOperator, workspaces) where {name} = workspaces[name]
component_workspaces(::Val, ::BlockOperator{<:NamedTuple{names}}, workspaces) where {names} = NamedTuple{names}(workspaces)
```

`split_variable_names` returns the variable names of all components, with blocks flattened.
`BackwardEuler` is unchanged: its workspaces stay keyed by variable name, and it still resets all implicit variables to `uⁿ` and calls the solver once.

`SingleLayerSnow` always returns a `BlockOperator`, with one member (drainage only, e.g. `SnowModel`) or two (`LandModel`, energy first).
Its hooks therefore always receive the stages as a `NamedTuple`:

- the energy hooks read `Ū⁺ = stages.snow_energy` and the depth of `W⁺ = stages.snow_water_equivalent` (section 1);
- the drainage hooks read `W⁺` from `stages.snow_water_equivalent` and the ice content from the `snow_energy` field, which holds `Ūⁿ⁺¹` once the energy has been swept, and `Ū⁺` when `snow_energy` is explicit, as now; `compute_snow_ice_content` keeps its current form.

Since the energy coefficients are lagged at `tⁿ` and `W⁺`, repeating the energy solve in later sweeps gives the same result; the additional sweeps refine only the Newton iteration of the drainage.
No new kernels are needed for the block itself: the block logic is host-side dispatch on concrete `NamedTuple` types, so Reactant and Enzyme trace only the existing hooks.

### 4. Routing, model integration, and step size

- `timestepping(::AbstractVariable{:snow_energy}, ::LandModel, ::AbstractIMEX) = Implicit()`.
  `SnowModel` keeps `snow_energy` explicit: its surface and basal fluxes are prescribed inputs, so there is no stiff conduction term.
- `compute_tendencies!` and the snow tendency kernel functions receive the class of `snow_energy` as they receive that of `snow_water_equivalent`.
- `implicit_operator(::LandModel, …)` places the snow block before the soil: `SplitOperator((snow = BlockOperator((snow_energy = …, snow_water_equivalent = …)), saturation_water_ice = …, internal_energy = …))`, with the routed subset in this order; `SnowModel` returns `SplitOperator((snow = BlockOperator((snow_water_equivalent = …,)),))`.
  The soil hydrology and energy steps do not read the snow state within the step (meltwater reaches the soil in the next step), so moving the snow first changes the soil solution only through the basal flux correction.
- `LandModel` forwards the hook methods for `Iteration{:snow_energy}` to the snow, with the soil and surface energy balance as extra arguments (needed for `R_soil`, `T_soilⁿ`, `Δz_soil`, and `m`).
- `cell_diffusion_timescale(state, grid, snow, constants, timestepper)` returns `Inf` when `snow_energy` is implicit.
- The default `Δt` of `LandModel` becomes 3600 s if the ERA5-Land check (see Testing and verification) is stable at that step, and 1800 s otherwise (decision 3).
  The comments at `default_timestepper(::Type{<:LandModel}, NF)` and the docs are updated accordingly.

## Testing and verification

Solver unit tests (`test/solvers/`):

- `BlockOperator` with a toy block of two coupled scalar variables: the Gauss–Seidel sweeps converge to the exact backward Euler solution, and each hook sees the explicit stages of both variables;
- `SplitOperator` with a block component selects the right workspaces, and `split_variable_names` flattens the block.

Phase 1 regression: with the drainage as a one-member block, the final states of the existing `SnowModel` and `LandModel` IMEX runs are identical to those of the base revision (before-and-after snapshot, as in revision 14 of the IMEX plan), and no numerical test assertion changes.

Snow unit tests (`test/snow/snow_energy_tests.jl`, new testset for the implicit step):

- the update satisfies `G(Ūⁿ⁺¹) = 0` to round-off on both branches (frozen and melting point) and at the kink;
- the result is identical for 1, 2, and 5 Picard iterations;
- with both snow variables implicit, a frozen pack with snowfall in the step drains no fresh snow, and the drainage sees the ice content of `Ūⁿ⁺¹`;
- `Ūⁿ⁺¹` reduces to `Ū⁺` for `Λ = A = 0` (`Wⁿ = 0`), and `Tⁿ⁺¹ ≤ 0`;
- a thin pack at the conduction floor stays within the bounds of `T_soilⁿ`, `Tₛⁿ`, and `0 °C` at `Δt` of 1 h, 3 h, and 1 day;
- `Float32` type stability of the new kernel functions.

`LandModel` tests (`test/coupled_models/`, `test/timestepping/imex.jl`):

- routing: `snow_energy` is `Implicit()` under IMEX, the operator layout and solve order are as in section 4 (the `imex.jl` tests of the operator keys are updated), and `SnowModel` keeps `snow_energy` explicit;
- energy conservation of the snow–soil column at `Δt` of 1 h and 3 h: the change of `Ū + ∑ U_soil Δz` equals `Δt` times the atmosphere-side, precipitation, sublimation, and bottom fluxes to round-off, for a cold pack and for a melting pack;
- water conservation across a melt event is unchanged (existing test);
- agreement with the explicit scheme: IMEX at 60 s versus `ForwardEuler` at 60 s over a few days, and convergence toward that reference as `Δt` decreases from 3 h to 60 s.

The bare-ground-with-snow ERA5-Land check of revision 21 of the IMEX plan, at 900 s, 1800 s, 3600 s, and 3 h against IMEX at 60 s (minimum snow temperatures, hourly RMS snow temperature, final SWE, hourly RMS ground heat flux at all snow sites).
The script of that check is not in the repository; it needs to be located or rewritten (flagged; see Known limitations).
As a longer job, it would be run as a Slurm job by the reviewer.

Enzyme and Reactant: the change touches `src/solvers/` and snow kernels but not the extensions or their tests, so these suites are left to CI.
New kernel functions use `ifelse`/`min` only and no throw paths.

## Documentation changes

- `docs/src/processes/snow/snow_energy.md`: a section on the implicit conduction step under IMEX (formulation of section 1, the soil correction of section 2), with non-canonical docstrings of the new hook methods and kernel functions.
- `docs/src/running/time_stepping.md`: the list of implicitly routed variables (line 104 currently states that the snow energy always remains explicit), the default `LandModel` step (line 91), and the limitations.
- `docs/src/processes/snow/snow_mass.md`: the implicit drainage as a member of the snow block, sweeping after the energy.
- `docs/src/solvers/solvers.md`: `BlockOperator`, its `Picard` method, and the explicit stages passed to the hooks of block members.
- `docs/src/models/land_model.md`: the solve order of the implicit split.

## Known limitations

- The skin and soil temperatures are lagged at `tⁿ`; the snow–soil–skin system is not solved jointly, so large steps damp the diurnal cycle of the snow temperature.
- The melting-point indicator `m` of the snow-covered tile is lagged at `tⁿ`, so the switch between conductive and demand-limited surface coupling lags one step.
- With `K_top = 2κ_snow / d_eff` (decision 2, option a), the snow is coupled more strongly to `Tₛⁿ` than the skin solve implies, since the skin temperature itself responds to `T_snow`.
- `PrescribedSurfaceEnergyBalance` uses the same conductive form with the prescribed skin temperature.
- The ERA5-Land check script of revision 21 of the IMEX plan is not available in the repository (needs verification of its location).

## Future work

- An effective snow-top conductance `K_eff = (2κ/d) λ / (2κ/d + λ)` with `λ = ∂G₀/∂Tₛ` from the skin temperature solve, shared with the deferred `IMEXFluxBoundaryCondition` for the ground heat flux (IMEX plan, Future work).
- The snow as an extra row of the soil tridiagonal system, coupling `T_snow` and the soil top cell implicitly.
- Multi-layer snow, which would use a `TridiagonalOperator` on a snow grid in place of the `DiagonalOperator`.

## Reviewer decisions

1. **Decided: joint solve of the snow variables with a `BlockOperator`** (section 3). A sequential solve (drainage first, with the ice content lagged one step) was considered and rejected, since the drainage would see the snow mass after the explicit stage but the energy at `tⁿ`.
2. **Decided: `K_top = 2κ_snow / d_eff` with `Tₛⁿ`**, as proposed in #250. The alternatives were `K_top = 0` (only the basal conduction implicit) and the effective conductance of Future work.
3. **Decided: the default `LandModel` step becomes 3600 s if the ERA5-Land check is stable at that step, and 1800 s otherwise**, in this PR.
4. **Approved: phasing**, with review after each phase:
   - Phase 1: `BlockOperator`, its `Picard` methods, and the snow drainage as a one-member block, behavior preserving to round-off;
   - Phase 2: the implicit snow conduction as the second member of the block, the soil correction, the new solve order of the `LandModel` split, tests, and documentation;
   - Phase 3: the ERA5-Land check and the default step.

## Revision log

> Create a new worktree and branch from main and draft an implementation plan for handling snow energy implicitly in IMEX. See: https://github.com/NumericalEarth/Terrarium.jl/issues/250

> 1. Let's do the 1-step lag for now
> 2. Option a
> 3. Change to either 30 mins or 60 mins depending on if the latter is stable
> 4. Phasing is approved

> Ok maybe we should do the BlockOperator then. Can you sketch what that would look like?

> Yes let's go with that. But collapse all of the revisions into one.

> Add the context in the revision log as to why we changed to BlockOperator but otherwise approved.

> **Revision 1, 2026-12-24 (Claude Opus 5.5). Approved.** Initial draft with the reviewer decisions: joint solve of the snow variables with a `BlockOperator`, `K_top = 2κ_snow / d_eff`, default step 3600 s or 1800 s after the ERA5-Land check, and three phases.
> Why a `BlockOperator`: the reviewer first chose a sequential solve of the snow variables (drainage before energy) with a one-step lag, which needs no solver changes.
> Recording that decision showed a flaw: `BackwardEuler` resets all implicit variables to `uⁿ`, so the drainage would see the snow mass after the explicit stage (`W⁺`, including this step's snowfall) but the energy at `tⁿ` (`Ūⁿ`, without the ice energy of that snowfall), count the fresh snow as liquid water, and drain it.
> Recomputing the precipitation and sublimation energy in the drainage kernel would have avoided this, at the cost of duplicated physics and a remaining lag of conductive melt and refreezing.
> The reviewer instead chose the joint solve, in which the hooks of both snow variables see both explicit stages, removing the lag and the workaround.

> Phase 1 implementation notes (2026-12-24, Claude Opus 5.5). Approved 2026-12-25:
> `BlockOperator` is defined in `src/solvers/linear_operators.jl` (not exported, like `SplitOperator`), and `split_variable_names` flattens block components.
> `Picard` gains the `BlockOperator` method in `src/solvers/picard.jl`, with the sweep over the block as a `picard_iteration!` method for `BlockOperator` (reviewer request, instead of a separate `block_sweep!`); its `SplitOperator` method selects the workspaces of each component with the generated `component_workspaces`.
> `implicit_operator(snow::AbstractSnow, state, grid, names)` returns a `BlockOperator`, and the drainage hooks take the block's explicit stages (`explicit_stages::NamedTuple`) in place of `explicit_water`.
> `SnowModel` returns `SplitOperator((snow = …,))`; `LandModel` keeps the snow block after the soil operators until Phase 2.
> A toy model test of a two-variable block (`test/timestepping/imex.jl`) checks that each hook sees both explicit stages and that the sweeps converge to the backward Euler solution.
> Behavior preservation: final states of two `LandModel` melt runs (with and without snowfall, 48 steps of 900 s) and two `SnowModel` runs (2 and 5 Picard iterations) are bitwise identical to those of the base revision.
> The full test suite passes on Julia 1.13.4.
