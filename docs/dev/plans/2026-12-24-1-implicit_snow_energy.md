# Implicit snow heat conduction under IMEX

> Status: **completed**. Phases 1 to 3 (`BlockOperator`, the implicit snow heat conduction with revisions 2 to 4, and the ERA5-Land check with the default `LandModel` step of 3600 s) are implemented and reviewed.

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

- `Q_base = f κ_base (T_soil − T_snow) / Δz_base`, with the thickness-weighted harmonic mean `κ_base = (Δz_soil + d_eff) / (Δz_soil/κ_soil + d_eff/κ_snow)`, the midpoint distance `Δz_base = (Δz_soil + d_eff) / 2`, and `d_eff = max(d_snow, d_min)` (revision 4; previously written as the series resistance `1 / (Δz_soil/(2κ_soil) + d_eff/(2κ_snow))`, which is identical);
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

The basal conductive flux is linearized in `T_snow` with the soil temperature and all coefficients lagged at `tⁿ`.
The snow-top flux is the stored demand `Q_topⁿ` of the surface energy balance (`snow_surface_heat_flux`, already scaled by `f`), applied explicitly (decision 2, revision 3), so that the snow receives exactly the flux that the surface energy balance delivers at the skin of the snow-covered tile.
The implicit part of the energy tendency is

    F(T) = A − Λ T,
    Λ = f κ_base / Δz_base ≥ 0,
    A = Λ T_soilⁿ.

`d_eff` (in `κ_base` and `Δz_base`) and `C_i` use the depth of `W⁺`, the explicit stage of `snow_water_equivalent` (section 3); `κ_soil`, `T_soilⁿ`, and `f` are those of `tⁿ`.
`Λ` and `A` are gated by `Wⁿ > 0`, as the explicit conduction is, using the stored `snow_depth` of `tⁿ` (Phase 2 implementation notes).
Without a soil (`SnowModel`), the basal flux is the prescribed `Q_baseⁿ` (`snow_basal_heat_flux`): `Λ = 0` and `A = Q_baseⁿ`.

Under implicit routing, `compute_snow_energy_tendency` omits `Q_base` (but keeps `−Q_top`, `Q_subl`, and `Q_prcp`), mirroring the omission of the drainage from `compute_snow_water_tendency`.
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

1. `linearize!`: diagonal and right-hand side as above (new kernel function `compute_implicit_snow_heat_conduction_coefficients!`);
2. `solve!`: the existing pointwise division of `DiagonalOperator`;
3. `implicit_update!`: `Tⁿ⁺¹ = min(T*, 0)` and the conservative update of `Ū` (new kernel function `compute_implicit_snow_energy_update!`); `Λ` and `A` are recomputed here from the same lagged inputs rather than stored, so the operator needs no extra fields;
4. `implicit_closure!`: the snow closure.

### 2. Conservation with the soil

The soil received `Q_baseⁿ` through `soil_heat_flux` in its explicit increment.
In the final iteration only (`Iteration{:snow_energy, :snow_temperature, true}`), so that the correction is applied once, `implicit_update!` of `snow_energy` computes the basal flux at the new snow temperature, `Q_baseⁿ⁺¹ = A − Λ Tⁿ⁺¹`, and

- adds `−Δt (Q_baseⁿ⁺¹ − Q_baseⁿ) / Δz_soil` to `internal_energy` of the uppermost soil cell, which the soil step then carries into its explicit stage (the `δ` mechanism of `Picard`, which requires the snow to be solved **before** `internal_energy`);
- overwrites `snow_basal_heat_flux` and `soil_heat_flux` with the fluxes actually applied, so that the stored diagnostics close the budget of the step.

`snow_surface_heat_flux` is not modified: the snow-top flux applied in the step is the stored `Q_topⁿ` (revision 3).
The snow–soil column then changes its energy by exactly `Δt` times the atmosphere-side flux `(1 − f) G + Q_topⁿ` of the surface energy balance, plus the precipitation and sublimation terms, and the skin energy balance of the snow-covered tile holds with the stored fluxes after the step.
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

- `timestepping(::AbstractVariable{:snow_energy}, ::LandModel, ::AbstractIMEX) = Implicit()`, and the same for `SnowModel` (revision 2).
- The two snow variables share one `Timestepping` class (revision 2): a split of explicit and implicit integration between `snow_water_equivalent` and `snow_energy` is not allowed.
  The snow defines a method `timestepping(timestepper, state, snow)`, which returns the common class of both variables (`Explicit()` for `snow = nothing`) and throws an `AssertionError` if they differ (revision 4; previously `snow_timestepping` with an `ArgumentError`); the classes are type parameters, so the check costs nothing at run time and fails at the first `compute_auxiliary!`/`compute_tendencies!` call (or during Reactant tracing).
  `LandModel` and `SnowModel` call it on the host and pass the resulting trait as `timestepping::Timestepping` to the snow `compute_auxiliary!`, `compute_tendencies!`, and `cell_diffusion_timescale` (revision 4; these default to `Explicit()` for standalone evaluation, as the previous `timestepper = nothing` did), and on to the kernel functions `compute_snow_tendencies!`, `compute_snow_properties!`, `compute_snow_water_tendency`, and `compute_snow_energy_tendency`, which take it as a required argument.
- `SnowModel` has no soil and no surface energy balance: its surface and basal fluxes are prescribed inputs.
  Its energy member conducts the prescribed basal flux, `Λ = 0` and `A = Q_baseⁿ` (gated by `snow_depth > 0`; `Q_topⁿ` is explicit, revision 3), selected by dispatch on `soil::Nothing`, which `SnowModel` passes to the `Iteration{:snow_energy}` hooks.
  The final iteration applies no soil correction and leaves the prescribed flux inputs unchanged.
  The backward Euler step with `Λ = 0` equals the explicit step, so `SnowModel` results change only by round-off.
- `implicit_operator(::LandModel, …)` places the snow block before the soil: `SplitOperator((snow = BlockOperator((snow_energy = …, snow_water_equivalent = …)), saturation_water_ice = …, internal_energy = …))`, with the routed subset in this order; `SnowModel` returns `SplitOperator((snow = BlockOperator((snow_energy = …, snow_water_equivalent = …)),))` (revision 2).
  The soil hydrology and energy steps do not read the snow state within the step (meltwater reaches the soil in the next step), so moving the snow first changes the soil solution only through the basal flux correction.
- `LandModel` forwards the hook methods for `Iteration{:snow_energy}` to the snow, with the soil as an extra argument (needed for `κ_soil`, `T_soilⁿ`, and `Δz_soil`); `SnowModel` passes `nothing` (revision 3: the surface energy balance is no longer an argument).
- `cell_diffusion_timescale(state, grid, snow, constants, timestepper)` returns `Inf` when `snow_energy` is implicit.
- The default `Δt` of `LandModel` becomes 3600 s if the ERA5-Land check (see Testing and verification) is stable at that step, and 1800 s otherwise (decision 3).
  The comments at `default_timestepper(::Type{<:LandModel}, NF)` and the docs are updated accordingly.
  Implemented in Phase 3: the check is stable at 3600 s, so the default is `IMEX(ForwardEuler(NF; Δt = 3600), BackwardEuler(NF))`.
  Tests that pinned the previous default of 900 s use the new default instead (reviewer instruction, Phase 3): the default-timestepper test in `test/timestepping/imex.jl`, the implicit drainage test in `test/coupled_models/land_model_tests.jl`, and the idealized melt column test in `test/snow/snow_melt_tests.jl` (`Δt = default_dt(integrator)`).
  The thin-pack melt-out test runs at 1800 s with a TODO (reviewer instruction): at 3600 s, the melt-out surplus of the last step leaves 1.53 % of the initial latent heat in the vanishing pack, above the 1 % bound of the test.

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
- a thin pack at the conduction floor stays stable and finite at `Δt` of 1 h, 3 h, and 1 day (revision 3: with the explicit snow-top flux, the bound by `Tₛⁿ` no longer holds by construction);
- the stored `snow_surface_heat_flux` is unchanged by the step, and the snow budget `Ūⁿ⁺¹ − Ūⁿ = Δt (Q_baseⁿ⁺¹ − Q_topⁿ + Q_subl + Q_prcp)` closes with the stored fluxes (revision 3);
- `Float32` type stability of the new kernel functions.

`LandModel` tests (`test/coupled_models/`, `test/timestepping/imex.jl`):

- routing: `snow_energy` is `Implicit()` under IMEX, the operator layout and solve order are as in section 4 (the `imex.jl` tests of the operator keys are updated), and `SnowModel` keeps `snow_energy` explicit;
- energy conservation of the snow–soil column at `Δt` of 1 h and 3 h: the change of `Ū + ∑ U_soil Δz` equals `Δt` times the atmosphere-side, precipitation, sublimation, and bottom fluxes to round-off, for a cold pack and for a melting pack;
- water conservation across a melt event is unchanged (existing test);
- agreement with the explicit scheme: IMEX at 60 s versus `ForwardEuler` at 60 s over a few days, and convergence toward that reference as `Δt` decreases from 3 h to 60 s.

The bare-ground-with-snow ERA5-Land check of revision 21 of the IMEX plan, at 900 s, 1800 s, 3600 s, and 3 h against IMEX at 60 s (minimum snow temperatures, hourly RMS snow temperature, final SWE, hourly RMS ground heat flux at all snow sites).
The script of that check was not in the repository; Phase 3 rewrote it as `experiments/diagnostics/snow/run_era5_snow_timestep_check.jl` (one run per `Δt`), with `tabulate_era5_snow_timestep_check.jl` for the tables.
Each run took under 2 minutes on the login node, so no Slurm job was needed.

Phase 3 results (Phase 2 implementation, revision `54a71bcac`; outputs, logs, and tables in the main checkout's `scratch/era5_snow_timestep_check/`, with the tables in `era5_snow_timestep_check.md`):

- Setup: `LandModel` without vegetation, `SingleLayerSnow`, 30 soil layers with `Δz_min` = 5 cm, `Float32`, hourly ERA5-Land forcing from 1 January 2024 for 31 days, at the nearest N72 land cells to 12 sites (9 with snow: Scandinavia, Alaska, W-Siberia, Yakutia, N-Canada, C-Europe, Mongolia, NE-US, and Tibet; 3 without: Sahara, Congo, and Amazon).
  The site selection is ad hoc and not that of revision 21 of the IMEX plan, whose script was not found.
- Outputs are recorded hourly after `update_state!`, so that the surface energy balance diagnostics (ground heat flux, skin temperature) belong to the recorded time and not to the start of the preceding step.
- No run blew up, and no run alternates step to step (the alternation rate of the ground heat flux changes by at most +0.06 from the 60 s reference).
- At 3600 s, the minimum snow temperature is within 0.9 K of the reference at all snow sites, the hourly RMS snow temperature error is 0.38–2.0 K (largest at Mongolia and Tibet), and the final SWE is within 0.2 mm.
- At 3600 s, the hourly RMS ground heat flux error is 0.4–13.7 W/m² at the snow sites (Tibet 13.7, Mongolia 7.7), and 9.9, 29.3, and 47.2 W/m² at Amazon, Sahara, and Congo, where the snow-free surface energy balance dominates.
- At 3 h, the thin packs degrade: Tibet melts out (final SWE 0.06 mm against 3.94 mm), Mongolia ends at 3.85 mm against 6.22 mm, and the RMS snow temperature error reaches 8.6 K.

Enzyme and Reactant: the change touches `src/solvers/` and snow kernels but not the extensions or their tests, so these suites are left to CI.
New kernel functions use `ifelse`/`min` only and no throw paths.

## Documentation changes

- `docs/src/processes/snow/snow_energy.md`: a section on the implicit conduction step under IMEX (formulation of section 1, the soil correction of section 2), with non-canonical docstrings of the new hook methods and kernel functions.
- `docs/src/running/time_stepping.md`: the list of implicitly routed variables (line 104 currently states that the snow energy always remains explicit), the default `LandModel` step (line 91), and the limitations.
- `docs/src/processes/snow/snow_mass.md`: the implicit drainage as a member of the snow block, sweeping after the energy.
- `docs/src/solvers/solvers.md`: `BlockOperator`, its `Picard` method, and the explicit stages passed to the hooks of block members.
- `docs/src/models/land_model.md`: the solve order of the implicit split and the default step.
- `src/timesteppers/abstract_timestepper.jl` (docstring of `default_timestepper`): the default `LandModel` step.
- `experiments/diagnostics/snow/README.md` and `experiments/README.md`: the ERA5-Land time step check.

## Known limitations

- The soil temperature is lagged at `tⁿ`; the snow–soil system is not solved jointly.
- The snow-top flux is explicit (revision 3), so the top path keeps an explicit stability limit. In the scalar IMEX analysis, the step is stable for `Δt (a − b) < 2`, with `a = ∂Q_top/∂Ū` of the explicit top path (the snow half-layer and the atmosphere-side sensitivity of the skin balance in series) and `b = f g_base ∂T/∂Ū` of the implicit basal path, i.e. unconditionally if `a ≤ b`.
  Measured on a `LandModel` column (30-layer exponential soil grid, `NoFlow` hydrology, cold clear-sky forcing, snow water of 3, 10, and 50 mm, wind of 1, 3, and 10 m/s, 3 days at `Δt` from 300 s to 4 h against 60 s), no case was unstable; `a < b` at 10 mm (`a = 1.08·10⁻⁴ 1/s`, `b = 1.85·10⁻⁴ 1/s`) and 50 mm (`a = 1.11·10⁻⁵ 1/s`, `b = 1.30·10⁻⁵ 1/s`).
  Untested: diurnal and solar forcing, other soil grids, and a weak basal path (thick top soil cell or low soil conductivity) with a strong top path, where `a > b` would give a finite limit `2/(a − b)`.
  `cell_diffusion_timescale` of the snow stays `Inf` under implicit integration and does not report this limit.
  Script and logs: session scratchpad `explicit_top/` (`stability.jl`, `stability.log`, `diagnose.jl`, `diagnose.log`), with the explicit top flux emulated by forcing the melting-point branch of the Phase 2 coupling.
  Revision 3 validation (implemented code, session scratchpad `rev3_stability/stability.jl` and `stability.log`): 40 `LandModel` column cases (snow depth 0.01, 0.05, 0.2, 0.5, and 1 m; weak, strong cold, strong warm, and diurnal surface forcing; the default soil and a weak basal path with a 0.5 m top cell at saturation 0.05), 3 days at `Δt` from 900 s to 1 day against 60 s.
  No run blew up, and none oscillated at `Δt ≤ 3 h`.
  At 6 h and 12 h, eight runs show step-to-step sign alternations: the diurnal cases at 12 h (sampling the diurnal forcing at its Nyquist period, bounded within 1–3 K of the reference for depths of 0.2–1 m) and the 1 cm and 5 cm packs under strong cold forcing, which overshoot below the air temperature (minimum −49 °C at 12 h and −64 °C at 1 day for 1 cm, against −32 °C at 60 s).
  The measured `a ≤ b` in all cases with a frozen initial state, except the weak basal path at 0.5 m and 1 m, where `a` exceeds `b` by 2–4 %, giving `2/(a − b)` of 41 days or longer.
- Packs thinner than the conduction floor `d_min` (half the uppermost soil cell) are initialized inconsistently and sit at 0 °C: `temperature_to_energy!` integrates the volumetric energy over the depth `d`, whereas `energy_to_temperature!` divides by `max(d, d_min)`, so a pack initialized below 0 °C reads back at 0 °C without liquid water, and a thin pack cools below 0 °C only after losing `(d_eff − d) ρ_snow L_f` beyond its latent heat.
  This is the behavior of the base revision (the closures are unchanged here), but it limits the stability validation of packs below `d_min` (1 cm on the default grid, up to 0.2 m on the weak basal grid) to the periods after they have cooled.
  A separate sweep of packs below `d_min`, initialized with the energy of the frozen branch of the closure (`Ū = d_eff (C_i T₀ − ρ_snow L_f)`, so that they start at `T₀`), covered 32 cases (depths 1, 5, 10, and 20 mm on the default grid and 1, 5, 10, and 20 cm on the weak basal grid, with the four forcings above) at `Δt` from 900 s to 1 day (session scratchpad `rev3_thin/stability_thin.jl` and `stability_thin.log`).
  No run oscillated or blew up at `Δt ≤ 3 h`; `a ≤ b` on the default grid, and `a` exceeds `b` by up to 8 % on the weak basal grid (`2/(a − b)` of 41 days or longer).
  At 6 h and 12 h, the packs below 2 cm under strong cold forcing overshoot below the air temperature (minimum −46 °C at 12 h), and the weak basal cases under diurnal forcing alternate at 12 h within 1–3 K of the reference.
  Two runs blew up, both the 1 mm pack at 12 h (strong warm and diurnal forcing); stable at all other steps including 1 day.
- The two blow-ups are caused by the explicit ground heat flux of the snow-free surface into the uppermost soil cell, not by the snow scheme (session scratchpad `rev3_thin/trace.jl`, `trace.log`, `bare_soil.jl`, and `bare_soil.log`): the 1 mm pack covers 2.5 % of the cell, and the top soil cell temperature alternates (+62, −485, +361 °C) with the snow temperature following through the basal flux.
  A `LandModel` without snow (`snow = nothing`), and one with snow but `W₀ = 0`, show the identical alternation at 12 h (+64, −524, +395, −789 °C under the strong warm forcing), and swings of +13 to −27 °C at 6 h under the diurnal forcing.
  This branch changes no soil or surface energy balance code, so the limit is that of the base revision; removing it requires the implicit treatment of the ground heat flux ([#247](https://github.com/NumericalEarth/Terrarium.jl/issues/247); see Future work), which is outside the scope of this plan.

## Future work

- An implicit snow-top flux that keeps the skin energy balance, e.g. the skin temperature solved jointly with the snow temperature, or an effective snow-top conductance `g_eff = (2κ/d) λ / (2κ/d + λ)` with `λ = ∂G₀/∂Tₛ` from the skin temperature solve with the turbulent and radiative fluxes corrected consistently, shared with the deferred `IMEXFluxBoundaryCondition` for the ground heat flux ([#247](https://github.com/NumericalEarth/Terrarium.jl/issues/247)).
- The implicit ground heat flux of the snow-free surface, tracked in [#247](https://github.com/NumericalEarth/Terrarium.jl/issues/247): an `IMEXFluxBoundaryCondition` linearized as `G(Tⁿ⁺¹) ≈ G(Tⁿ) + λ (Tⁿ⁺¹ − Tⁿ)` with `λ = ∂G/∂T_ground` from the skin temperature solve.
  Step 1 of the issue (measuring whether the explicit ground heat flux limits `Δt` of a `LandModel`) is answered by the sweeps of this plan (Known limitations): a `LandModel` without snow alternates in the uppermost soil cell at `Δt` = 12 h (+64, −524, +395, −789 °C under strong warm forcing) and swings by +13 to −27 °C at 6 h under diurnal forcing, with no instability at `Δt ≤ 3 h`.
  The same flux drives the two blow-ups of the 1 mm snowpack at 12 h, where the snow-free fraction (97.5 %) dominates the top soil cell.
- The snow as an extra row of the soil tridiagonal system, coupling `T_snow` and the soil top cell implicitly.
- Multi-layer snow, which would use a `TridiagonalOperator` on a snow grid in place of the `DiagonalOperator`.

## Reviewer decisions

1. **Decided: joint solve of the snow variables with a `BlockOperator`** (section 3). A sequential solve (drainage first, with the ice content lagged one step) was considered and rejected, since the drainage would see the snow mass after the explicit stage but the energy at `tⁿ`.
2. **Decided: `g_top = 2κ_snow / d_eff` with `Tₛⁿ`**, as proposed in #250. The alternatives were `g_top = 0` (only the basal conduction implicit) and the effective conductance of Future work.
   **Revised in revision 3: `g_top = 0`**, the snow-top flux being the explicit demand of the surface energy balance, since the implicit top conduction at the lagged `Tₛⁿ` violates the skin energy balance by `f g_top (Tⁿ − Tⁿ⁺¹)` after the step.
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

> **Revision 1, 2026-12-24 (Claude Opus 5.5). Approved.** Initial draft with the reviewer decisions: joint solve of the snow variables with a `BlockOperator`, `g_top = 2κ_snow / d_eff`, default step 3600 s or 1800 s after the ERA5-Land check, and three phases.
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

> Go ahead with phase 2

> Phase 2 implementation notes (2026-12-25, Claude Opus 5.5):
> `implicit_operator(::SingleLayerSnow, …, ::Val{:snow_energy})` returns a `DiagonalOperator` in `snow_temperature` (`varname(::SnowEnergyTemperatureClosure)`), with the hooks and the kernel functions `compute_implicit_snow_heat_conduction_coefficients`, `compute_implicit_snow_energy_coefficients!`, `compute_implicit_snow_energy_update!`, and `compute_implicit_snow_basal_flux_correction!` in `src/processes/snow/snow_implicit.jl`; `compute_soil_top_thermal_resistance` is factored out of `compute_snow_basal_heat_flux`.
> Deviation from section 1: `f`, the gate `Wⁿ > 0`, and `κ_soil` are read from the stored `snow_cover_fraction` and `snow_depth` and the soil state, which hold the values of `tⁿ` during the whole snow block, rather than from the `snow_water_equivalent` field, which holds the drainage iterate from the second sweep on; this keeps the energy step independent of the number of sweeps.
> The skin temperature and melting-point indicator of the snow top are dispatched on the surface energy balance (`snow_top_fields` and `compute_snow_top_coupling` in `src/processes/surface/surface_energy_balance.jl`): the snow-covered tile with `ImplicitSkinTemperature`, the prescribed skin temperature with `PrescribedSurfaceEnergyBalance`, and a fixed (explicit) snow-top flux otherwise.
> The soil correction is applied in the final iteration only, by a separate kernel after the energy update, and the non-final iterations leave the stored fluxes unchanged.
> Addition to section 2: the final iteration also stores the snow-top flux applied by the step, `Q_baseⁿ⁺¹ − (A − Λ Tⁿ⁺¹)`, in `snow_surface_heat_flux`, so that the stored snow fluxes close the energy budget of the pack; the budget tests of `test/snow/snow_melt_tests.jl`, `test/coupled_models/land_model_tests.jl`, and `test/soil/soil_hydrology_implicit_tests.jl` now read the fluxes stored after the step (and, for the soil, the change of `soil_heat_flux` by the correction).
> `LandModel` routes `snow_energy` implicitly, forwards its hooks with the surface energy balance and the soil, and places the snow block before the soil; `cell_diffusion_timescale` of the snow is `Inf` when `snow_energy` is implicit.
> The default `LandModel` step stays at 900 s until Phase 3.
> Tests: `test/snow/snow_implicit_energy_tests.jl` (exact step on both branches and at the kink, soil correction, independence of the Picard iterations, fresh snowfall, thin-pack bounds at 1 h, 3 h, and 1 day, column energy conservation at 1 h and 3 h for a cold and a melting pack, agreement with `ForwardEuler` at 60 s and decreasing error from 3 h to 15 min, and `Float32` type stability and zero allocations); the `LandModel` routing test in `test/timestepping/imex.jl` is updated.

> ok let's get rid of the defautls and also pass a single timesteping argument rather than splitting them for water and energy

> no my point was to use a single `Timestepping` trait and disallow the explicit/implicit split between water and energy

> **Revision 2, 2026-12-25 (Claude Opus 5.5). Approved.** The snow variables share one `Timestepping` class, resolved and checked on the host by `snow_timestepping`, and the snow kernel functions take it as a single required argument (section 4).
> `SnowModel` therefore integrates `snow_energy` implicitly under IMEX, with the prescribed fluxes as an energy member with `Λ = 0`, which reproduces its explicit result to round-off.
> Tests: the `SnowModel` routing test of `test/timestepping/imex.jl` expects `snow_energy` implicit and the two-member block; a new check that `snow_timestepping` throws for mismatched classes; the final states of the `SnowModel` IMEX runs agree with those before the revision to round-off.
> Docs: the statements that `SnowModel` keeps `snow_energy` explicit (`snow_energy.md`, `time_stepping.md`) are updated.

> approved

> Revision 2 implementation notes (2026-12-25, Claude Opus 5.5):
> `snow_timestepping` and `common_snow_timestepping` are in `src/processes/snow/snow_single_layer.jl`; the kernel functions take the class as `timestepping_class::Timestepping`.
> The prescribed-flux coefficients are a `compute_implicit_snow_heat_conduction_coefficients` method for `seb::Nothing` and `soil::Nothing`; the conduction thickness is factored out into `compute_implicit_snow_heat_conduction_thickness`.
> The non-final `implicit_update!` method of `Iteration{:snow_energy}` became a method for any iteration with `Optional` surface energy balance and soil, and the final-iteration method with the soil correction stays restricted to `AbstractSurfaceEnergyBalance` and `AbstractSoil`.
> Behavior preservation: final states of three `SnowModel` IMEX runs with nonzero prescribed fluxes (cold pack, warming pack, and snowfall onto bare ground; 96 steps of 900 s) are bitwise identical to those before the revision.

> ok let's revise the current changeset to apply the top flux from the SEB explicitly

> **Revision 3, 2026-12-25 (Claude Opus 5.5). Approved.** The snow-top flux is the stored demand of the surface energy balance, applied explicitly (decision 2 revised to `g_top = 0`); only the basal conduction is implicit (sections 1, 2, and 4).
> Why: with the implicit top conduction at the lagged skin temperature `Tₛⁿ`, the snow receives `f g_top (Tₛⁿ − Tⁿ⁺¹)` while the radiative and turbulent fluxes deliver `f g_top (Tₛⁿ − Tⁿ)`, so the skin energy balance of the snow-covered tile is violated by `f g_top (Tⁿ − Tⁿ⁺¹)` after each step, and land and atmosphere exchange inconsistent energy; the Phase 2 overwrite of `snow_surface_heat_flux` only hid this.
> The measured stability of the explicit top flux (Known limitations) showed no limit up to 4 h in the cases tested; the reviewer's requirement is a limit above 3600 s.
> Code: `compute_snow_energy_tendency` keeps `−Q_top` under implicit integration and omits only `Q_base`; `compute_implicit_snow_heat_conduction_coefficients` has `Λ = f g_base` and `A = f g_base T_soilⁿ` (soil) or `Λ = 0` and `A = Q_baseⁿ` (no soil); the hooks take the soil but no longer the surface energy balance; `snow_top_fields` and `compute_snow_top_coupling` are removed from `src/processes/surface/surface_energy_balance.jl`, and the final iteration no longer overwrites `snow_surface_heat_flux`.
> Tests: `test/snow/snow_implicit_energy_tests.jl` is updated to the new coefficients (the melting-point branch of the coupling disappears), with a check that `snow_surface_heat_flux` is unchanged by the step; the budget tests of `test/snow/snow_melt_tests.jl` and `test/coupled_models/land_model_tests.jl` keep reading the fluxes after the step, which now equal the stored demand at the top.
> Docs: the implicit heat conduction section of `snow_energy.md` and the corresponding statements in `time_stepping.md` and `land_model.md`.

> The revision is approved. Make sure to validate stability for thin and thick snowpacks (up to 1 m) and for both strong and weak conductive surface energy fluxes

> Revision 3 implementation notes (2026-12-25, Claude Opus 5.5):
> `compute_snow_energy_tendency` keeps `−Q_top` via `explicit_snow_conduction(Q_base, Q_top, ::Implicit) = −Q_top`; `compute_implicit_snow_heat_conduction_coefficients` returns `(Λ, A, d_eff)` (with soil: `Λ = f g_base`, `A = Λ T_soilⁿ`; without: `Λ = 0`, `A = Q_baseⁿ`); the hooks and kernel functions take `soil::Optional{AbstractSoil}` and no surface energy balance; `src/processes/surface/surface_energy_balance.jl` and `test/coupled_models/land_model_tests.jl` are identical to the base revision.
> The thin-pack test runs 5 days at 1 h, 3 h, and 1 day and checks `T_air − 10 ≤ T ≤ 0`; the column conservation test checks that `snow_surface_heat_flux` is unchanged by the step and that the column budget closes with it.
> The full test suite passes on Julia 1.13.4; the stability validation is summarized in Known limitations.

> ok then rewrite all of the existing snow energy and water implicit code to directly compute the coefficients in the Fourier form to be consistent with the soil code, except keeping the harmonic mean

> move it up and pass only `timestepping` (don't call it `timestepping_class`) though to the process, but only apply this change to snow for now.

> I simplified this code a bit, can you make this work?

> fold that into revision 4 in the plan

> **Revision 4, 2026-12-25 (Claude Opus 5.5). Approved (directly instructed by the reviewer).** The snow–soil conduction is written in the Fourier form of the soil code, a conductivity times a temperature difference over a distance, instead of a series resistance (sections 1 and 2); the flux and the coefficients are algebraically unchanged.
> Code: `compute_snow_basal_heat_flux` computes `κ_base (T_soil − T_snow) / Δz_base` with the harmonic mean `compute_snow_basal_thermal_conductivity` and `Δz_base = (Δz_soil + d_snow) / 2`; `compute_soil_top_thermal_resistance` is replaced by `compute_soil_top_thermal_conductivity`; `compute_implicit_snow_heat_conduction_coefficients` returns `Λ = f κ_base / Δz_base` and `A = Λ T_soilⁿ`.
> The meltwater drainage has no conduction terms and is unchanged.
> Notation, in the same revision: the conductances are written `g` and the resistances `r`, the coefficient functions are renamed `compute_implicit_snow_heat_conduction_*`, and the docstrings of the snow implicit code and of `BlockOperator` are reduced to the minimum, with the extended explanations moved to `snow_energy.md`, `snow_mass.md`, and `solvers.md`.
> The reference formula of `test/snow/snow_energy_tests.jl` keeps the series-resistance form as an independent check.
> Timestepping, in the same revision: the snow timestepping class is resolved by the models instead of the snow process (section 4); the soil is unchanged.
> `snow_timestepping` and `common_snow_timestepping` are replaced by a method `timestepping(timestepper::AbstractTimeStepper, state, snow)` of the generic `timestepping`, which checks that the two snow classes agree with an `@assert`, with a method for `snow::Nothing` returning `Explicit()`; the mismatch test of `test/timestepping/imex.jl` uses a test-local timestepper that routes only `snow_energy` implicitly; `LandModel` and `SnowModel` call it and pass the trait to the snow `compute_auxiliary!`, `compute_tendencies!`, and `cell_diffusion_timescale`, which take `timestepping::Timestepping = Explicit()` instead of the timestepper; the argument is named `timestepping` throughout the snow code (previously `timestepping_class`).

> once the tests pass, you can commit the changes (commit the docs and code separately) and then phase 2 is approved. You can move on to phase 3.

> Revision 4 implementation notes (2026-12-25, Claude Opus 5.5):
> The full test suite passes on Julia 1.13.4 (3 broken tests in the surface energy balance, as on the base revision); Phase 2 is approved.

> You should leave the current examples and tests at the new default unless the time step is being explicitly set for reasons documented in the code

> Change that test to 1800 s with a TODO comment explaining that it currently fails at the default

> Phase 3 implementation notes (2026-12-26, Claude Opus 5.5). Reviewed 2026-12-26:
> The ERA5-Land check is stable at 3600 s (Testing and verification), so the default `LandModel` step is 3600 s (decision 3).
> Tests that pinned the previous default of 900 s use the new default, except the thin-pack melt-out test, which runs at 1800 s with a TODO (section 4).
> The full test suite passes on Julia 1.13.4 (3 broken tests in the surface energy balance, as on the base revision).
