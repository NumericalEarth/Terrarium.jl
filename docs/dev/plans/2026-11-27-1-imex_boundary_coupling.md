# Implicit boundary coupling of the soil operators: value conditions on the closure variables and the linearized ground heat flux

> Status: **in progress**. Approved at revision 3 on 2026-12-06; Phase 1 (measurement) and Phase 2 (value conditions on the closure variables, issue #248) are complete and await review; Phase 3 (linearized ground heat flux, per-step linearization only) is next.

Date of initial draft: 2026-11-27

Author: Claude Fable 5.1 (claude-fable-5-1), Claude Code (VS Code extension)

Reviewer: Brian Groenke (brian.groenke@pik-potsdam.de)

Base revision: 3d883cbe9fcf8968ffcb6ae89176919e365d0c39 (`main` as of 2026-12-04, Terrarium 0.2.0+DEV with Oceananigans compat `0.118, 0.119`)

## Originating prompt

> Create a new worktree and draft a new implementation plan addressing the following two issues:
>
> https://github.com/NumericalEarth/Terrarium.jl/issues/248
> https://github.com/NumericalEarth/Terrarium.jl/issues/247
>
> Make sure to review the original IMEX plan for context.

Issue #248, "Handle value boundary conditions on closure variables in implicit solvers", and issue #247, "Handle ground heat flux in implicit solve for soil thermodynamics", are both follow-ups to PR #196.
They were deferred from Phase 3 of the IMEX plan (`docs/dev/plans/archive/2026-09-20-1-implicit_explicit_timestepping.md`) by its revision 18 and are listed under its Future work.

## Problem description

Since PR #196, the soil heat conduction and the Richards-equation water flow are integrated with backward Euler by the `IMEX(ForwardEuler, BackwardEuler)` timestepper, which is now the default of `LandModel` and of `SoilModel` with Richards flow.
The implicit `TridiagonalOperator` carries only the diffusive and advective fluxes through the *interior* faces of a column.
Everything that crosses the two boundary faces is explicit: it is evaluated at `tⁿ` and enters the right-hand side through the explicit stage `u⁺ = uⁿ + Δt G_exp`.
Two consequences of this split are the subject of this plan.

1. **Value (Dirichlet) conditions on the closure variables are rejected** (issue #248).
   A `ValueBoundaryCondition` on `temperature` (e.g. `PrescribedSurfaceTemperature`, `PrescribedBottomTemperature`) or on `pressure_head` reaches the explicit operator through the halo of the closure field, which the implicit operator does not read.
   Treating the implied boundary flux `κ (T_Nz − T_bc) / (Δz_Nz / 2)` explicitly would reintroduce the diffusive stability limit at the boundary cell, so `implicit_operator` currently throws an `ArgumentError` at `initialize` whenever such a condition is present and the corresponding prognostic variable (`internal_energy`, `saturation_water_ice`) is routed implicitly.
   This forces every example, test, and benchmark that prescribes a surface temperature (quick start, `soil_heat_column`, `soil_global`, `soil_global_era5`, `speedy_dry_land`, the Reactant `soil_heat_column*` and `soil_heat_global` configurations, the `:soil_heat` benchmark) onto `ForwardEuler`, and it prevents a Dirichlet variant of the Stefan benchmark under IMEX.
2. **The ground heat flux of a `LandModel` is explicit** (issue #247).
   The surface energy balance (SEB) solves for the skin temperature `T_s` at `tⁿ` and the `DiagnosedGroundHeatFlux` stores `G = 2 κ_s (T_g − T_s) / Δz_g` with the top-cell temperature `T_g` at `tⁿ`.
   `G` is passed to the soil as the `SoilHeatFlux` flux condition on `internal_energy` and held over the step.
   Since `G` depends on `T_g`, this is a forward Euler treatment of the coupling term `λ (T_g − …)` with `λ = ∂G/∂T_g`, and its stability limit `Δt ≲ 2 C Δz_g / λ` shrinks with the top cell thickness.
   Revision 18 of the IMEX plan estimated the limit at the order of 10 min for a 2 cm top cell but noted that it "remains to be measured".
   Revision 19 found bare ground stable at 30 min with `Δz_min = 5 cm`, and the default `LandModel` step of 15 min is set by the explicit snow heat conduction, not by `G`; whether `G` binds for thinner top cells is unknown.

Both issues require the same ingredient: a boundary flux that is affine in the boundary-cell value of the operator's target field, `F = F_e + λ φ_b`, whose linear coefficient `λ = ∂F/∂φ_b` is folded into the diagonal of the boundary row and whose explicit part `F_e` stays in the right-hand side.
Throughout this plan `F` is a boundary flux (positive upward), `F_e` its explicit part, and `λ` the coefficient of its implicit part.
Issue #248 asks for the value conditions, issue #247 for the ground heat flux, and both ask for the boundary-diagonal code to be shared.

## Background

### B1. Boundary handling of the implicit soil operators today

| Element | File | Behavior |
|---|---|---|
| `TridiagonalOperator` | `src/solvers/linear_operators.jl` | Rows `C_k ϕ_k − Δt [∂z(κ ∂z ϕ)]_k + Δt [∂z(u ϕ_up)]_k − Δt L_k ϕ_k = rhs_k`; the diffusive off-diagonals are masked to zero at `k = 1` and `k = Nz` (`compute_implicit_diffusion_{lower,upper}_diagonal`), so the operator has no diffusive flux through the boundary faces; advective *outflow* through the boundary faces is on the diagonal (`compute_implicit_advection_diagonal`), inflow is explicit. `compute_implicit_linear_coefficient(i, j, k, grid, args...)` is a documented hook for "a linear sink or a linearized boundary flux", zero by default, reached through the trailing `args` of `solve!`; nothing uses it yet. |
| Conservative updates | same file | `compute_implicit_diffusion_tendency` and `compute_implicit_advection_tendency` sum the implicit fluxes of the interior faces (plus advective boundary outflow) for the update `u = u⁺ + Δt (…)`. |
| Heat hooks | `src/processes/soil/energy/soil_energy_implicit.jl` | `implicit_operator(energy, hydrology, state, grid)` rejects `BoundaryCondition{<:Value}` on `temperature` at either side. `linearize!` fills `face_conductivity` at faces `k = 1, …, Nz` (the top face `Nz + 1` is never written), the regularized `C_app`, the advective velocity, and `rhs = C_app Tᵐ − Uᵐ + U⁺`. `implicit_update!` applies the interior fluxes. |
| Richards hooks | `src/processes/soil/hydrology/soil_hydrology_implicit.jl` | Same structure in the total head `Ψ`; `implicit_operator` rejects value conditions on `pressure_head`; `compute_implicit_water_flux` overwrites the *interior* faces of `water_flux` and keeps the bottom face from `tⁿ`; the top face is not written. |
| Explicit boundary tendencies under `Implicit()` | `src/processes/thermodynamics/heat_conduction.jl`, `src/processes/soil/hydrology/soil_hydrology_rre.jl` | `compute_boundary_energy_tendency` and `compute_boundary_darcy_flux_divergence` evaluate the diffusive (Darcy) flux through the two boundary faces *from the halo of the closure field*: zero for flux and no-flux conditions (zero-gradient halo), the prescribed flux for a gradient condition, and, if value conditions were allowed, the explicit value flux `κ (T_bc − T_Nz) 2 / Δz_Nz`. Flux conditions on the prognostic variable are added separately by `compute_z_bcs!` in `compute_boundary_conditions!`. |
| Energy–water coupling | `soil_energy.jl` | `compute_boundary_advective_energy_tendency` adds the heat of water *entering* through the boundary faces with the `water_flux` at `tⁿ`; outflow is in the operator. `compute_boundary_advected_heat!` adds the heat of water crossing through flux conditions on `saturation_water_ice`. |
| Halo of a value condition | Oceananigans `fill_halo_regions_value_gradient.jl` | The halo cell is set to `2 φ_bc − φ_Nz`, so `∂zᵃᵃᶠ` at the boundary face gives `2 (φ_bc − φ_Nz) / Δz_Nz` (the halo spacing equals the boundary cell spacing). The explicit value flux therefore has the coefficient `λ_b = 2 κ_b / Δz_Nz` with `κ_b` the face-interpolated conductivity (`ℑzᵃᵃᶠ`, which reads the halo cell's composition). |
| Ground heat flux | `src/processes/surface/ground_heat_flux.jl`, `skin_temperature.jl`, `src/processes/snow/snow_interfaces.jl`, `src/models/coupled/land_model.jl` | `DiagnosedGroundHeatFlux` with `ImplicitSkinTemperature` stores `G = 2 κ_s (T_g − T_s) / Δz_g` after the per-column Newton solve of `T_s` (`RootSolver`, finite-difference derivative). `κ_s` is the SEB parameter `κₛ` (default 1 W/m/K), not the soil conductivity. Without snow, `soil_heat_flux` *is* the `ground_heat_flux` field; with snow, `compute_snow_interface_fluxes!` blends `soil_heat_flux = f Q_base + (1 − f) G`, where `Q_base = (T_soil − T_snow) / (R_soil + R_snow)` also depends on `T_g`, and the snow receives `f Q_base` explicitly in its own energy tendency. `LandModel`'s `StateVariables` attaches `SoilHeatFlux(soil_heat_flux)` as a flux condition on `internal_energy`. `PrescribedSkinTemperature` stores the demand `R_net + H_s + H_l`, which does not depend on `T_g`; `PrescribedGroundHeatFlux` is an input. |
| Routing | `land_model.jl`, `soil_model.jl` | `timestepping(var, model, ::AbstractIMEX)` is the single source of truth; the `Timestepping` trait is passed into `compute_tendencies!` and the processes dispatch on it (R1 of the IMEX plan). |

Relevant decisions of the IMEX plan that this plan builds on: operators are queried from processes and owned by the `BackwardEulerCache` (revision 12); one `SplitOperator` per model with water solved before energy (revisions 14 and 15); the explicit increment `Δt G_exp` lives in the `ImplicitSolverWorkspace` (revision 16); `implicit_closure!` reuses the regular closure (revision 34); the explicit partner takes its full step before the implicit step (revision 32), so a `Heun` partner averages `F_e` over its two stages while the implicit part is applied once.

### B2. What Oceananigans 0.119 provides

`IMEXFluxBoundaryCondition` (`src/BoundaryConditions/implicit_explicit_flux_boundary_condition.jl`, exported) is a `FluxBoundaryCondition` with an `IMEXTimeDiscretization` (named `IMEXFluxTimeDiscretization` in 0.118; the constructor, the `IMEXFlux` condition, and the `IEFBC` alias are unchanged between the two versions, and the file is otherwise identical).
Terrarium only refers to the `IEFBC` alias and the `implicit_flux_coefficient` and `needs_implicit_solver` accessors, never to the discretization type by name, so both compat entries keep working; see decision 8 on raising the lower bound to 0.119.

- `IMEXFluxBoundaryCondition(Fₑ, λ; kwargs...)` stores the pair as an `IMEXFlux(explicit_flux, implicit_coefficient)` condition; both parts are materialized and regularized like ordinary flux conditions (numbers, functions, fields), so a `Field` for each part works as it does for `SoilHeatFlux(field)`.
- `getbc(::IMEXFlux, args...)` returns the *explicit* part only, so Oceananigans' own `compute_z_bcs!`, which Terrarium calls in `compute_boundary_conditions!`, adds exactly `Fₑ` to the tendency.
- `implicit_flux_coefficient(bc, ::Top/Bottom, i, j, k, grid, ϕ, clock, fields)` returns `λ` for an `IMEXFlux` and zero for every other condition or `nothing`; `explicit_flux` and `total_boundary_flux` are the companions; `needs_implicit_solver(bc)` is `true` only for the IMEX type.
- `IMEXFluxBoundaryCondition(F)` *without* a coefficient uses a Patankar split `λ = max(F / φ_b, 0)` (top) at evaluation time. For a temperature in °C this is meaningless (`φ_b` crosses zero), so Terrarium must only accept the two-argument form.
- Sign convention: a top flux enters the tendency as `−F/Δz`, a bottom flux as `+F/Δz`; the vertically implicit diffusion solver adds `Δt λᵗ / Δz` to the diagonal of row `Nz` and `−Δt λᵇ / Δz` to row 1 (`boundary_flux_diagonal` in `vertically_implicit_diffusion_solver.jl`), i.e. a dissipative coefficient is `λ ≥ 0` at the top and `λ ≤ 0` at the bottom.
- The halo fill of an IMEX flux condition is that of a flux condition (zero gradient), so nothing changes for the explicit paths that read the halo.

`boundary_flux_diagonal` itself is tied to Oceananigans' closure conventions (`ℓx, ℓy, ℓz`, immersed boundaries) and is not reused; its structure is copied, as the `ivd_*` coefficients were in the IMEX plan.

### B3. Stiffness of the explicit ground heat flux

With all fluxes positive upward, the top-cell energy equation under IMEX is `C Δz_g dT_g/dt = −G(T_g) + (implicit interior conduction)`, and `G` enters at `tⁿ`.
Let `D_g = 2 κ_s / Δz_g` (W/m²/K) be the skin–ground conductance and `a = ∂(R_net + H_s + H_l)/∂T_s > 0` the sensitivity of the atmosphere-side demand to the skin temperature (about 5 W/m²/K from longwave emission alone, 10 to 50 W/m²/K with turbulent exchange).
The SEB residual `r(T_s; T_g) = T_s − T_g + G₀(T_s) / D_g` gives, by the implicit function theorem, `dT_s/dT_g = D_g / (D_g + a)`, hence

    λ = ∂G/∂T_g = D_g (1 − dT_s/dT_g) = D_g a / (D_g + a).

So `λ` is the *series* combination of the conductance `D_g` and the atmospheric sensitivity `a`, and the estimate `λ ≈ 2 κ / Δz` of the issue is its upper bound (reached for `a → ∞`, i.e. a skin temperature pinned by the atmosphere).
For `Δz_g = 2 cm`, `κ_s = 1` (`D_g = 100`), `C = 2×10⁶ J/m³/K`, and `a = 10 … 50`, this gives `λ ≈ 9 … 33` and a forward Euler limit `Δt < 2 C Δz_g / λ ≈ 40 … 150 min`; for `Δz_g = 5 cm` (`D_g = 40`), `λ ≈ 8 … 22` and `Δt < 2.5 … 7 h`, consistent with the 30 min bare-ground stability of revision 19.
The limit is therefore less severe than the issue's estimate but can still bind for top cells of a centimeter or two, for strongly unstable stratification (large `a`), and for a 1 cm top layer such as the quick start grid.
Snow lowers the coefficient further: `Q_base` has `λ_Q = 1 / (R_soil + R_snow)`, about 15 W/m²/K at the snow conduction floor, so the snow-covered share is not the stiff one.

Issue #247 asks to measure this before building anything; Phase 1 below does so.

*Correction after Phase 1 (revision 4).* The isolated-cell limit above ignores that the conduction into the cell below is implicit.
The relevant bound is that of an explicit flux `λ T_g` applied to a backward Euler half-space: the oscillatory mode `g = (1 − √(1 + 4μ²)) / 2` with `μ = λ √Δt / √(C κ_soil)` is unstable for `μ > √2`, i.e. for `Δt > 2 C κ_soil / λ²`, independent of `Δz_g` while the top cell is thinner than the diffusion length `√(κ Δt / C)`.
With `λ ≤ a` of 10 to 40 W/m²/K and the model's `κ_soil` of 3 to 4 W/m/K this is 3 to 35 h, so the explicit flux binds only at multi-hour steps in dry, windy, low-capacity conditions; a poorly conducting organic top layer (`κ ≈ 0.3`) would lower it about tenfold.

### B4. Linearization of the ground heat flux

With the SEB solved at `tⁿ`, the backward Euler treatment of the coupling is

    G(T_gⁿ⁺¹) ≈ Gⁿ + λ (T_gⁿ⁺¹ − T_gⁿ) = F_e + λ T_gⁿ⁺¹,    F_e = Gⁿ − λ T_gⁿ,

which is exactly Oceananigans' `IMEXFlux` form with `φ_b = T_g` (the top-cell temperature, the target of the heat operator).
`Gⁿ` is still the flux the SEB balanced against the atmosphere at `tⁿ`; the soil receives `Gⁿ + λ ΔT_g`, and the difference is the first-order splitting error of a lagged skin, which is what CLM, JSBACH, and the other land surface models that solve the soil column implicitly with a linearized surface flux accept [bonanClimateChangeTEMSoilMoisture2019](@cite).
The skin has no heat capacity, so no energy is created or destroyed by the mismatch: the column energy change equals `Δt` times the realized flux, and the realized flux is what the soil budget must be checked against.

### B5. Boundary conditions by type and timestepping class

Terrarium attaches boundary conditions either to a *prognostic* variable (`internal_energy`, `saturation_water_ice`) or to its *closure* variable (`temperature`, `pressure_head`), and the two kinds are applied differently: conditions on the prognostic variable are `Flux` conditions that `compute_z_bcs!` adds to the tendency, conditions on the closure variable (`Value`, `Gradient`) are applied by the halo fill of the closure field and reach the operators through the stencil.
The table states, for every combination, what the condition means and how it is integrated after this plan; the "today" column is the behavior at the base revision.

| Condition | On | Meaning | `Explicit()` (today and after) | `Implicit()` today | `Implicit()` after this plan |
|---|---|---|---|---|---|
| `FluxBoundaryCondition` (`SoilHeatFlux`, `GeothermalHeatFlux`, `InfiltrationFlux`, `NoFluxBoundaryCondition`) | prognostic | Prescribed flux `F` through the face | `F(tⁿ)` added to the tendency by `compute_z_bcs!` | Same, in `G_exp` (the operator has no flux through the face) | Unchanged |
| `GradientBoundaryCondition` (`FreeDrainage`) | closure | Prescribed gradient `∂ϕ/∂z` at the face, i.e. the flux `−κ ∂ϕ/∂z` with the conductivity of the step | Halo filled with the gradient; the stencil flux through the face is part of the full tendency | Halo filled; the boundary-face flux is evaluated from the halo at `tⁿ` and added to `G_exp` (`compute_boundary_energy_tendency`, `compute_boundary_darcy_flux_divergence`) | Unchanged |
| `ValueBoundaryCondition` (`PrescribedSurfaceTemperature`, `PrescribedBottomTemperature`, a value on `pressure_head`) | closure | Prescribed value `ϕ_bc` at the face, i.e. the flux `λ_b (ϕ_b − ϕ_bc)` with `λ_b = 2 κ_b / Δz_b` | Halo filled with `2 ϕ_bc − ϕ_b`; the stencil flux through the face is part of the full tendency | **Rejected** at `initialize` | **Supported**: `λ_b` on the diagonal of the boundary row, `λ_b ϕ_bc` in the right-hand side, the realized flux in the conservative update; the explicit boundary tendency skips the face. The halo is still filled (other readers of the closure field, e.g. `ground_temperature`, are unaffected) but the implicit operator does not read it. |
| `IMEXFluxBoundaryCondition(F_e, λ)` (new, Oceananigans) | prognostic | Affine flux `F = F_e + λ ϕ_b` in the boundary-cell value of the closure variable, e.g. a linearized surface flux | `F_e(tⁿ)` added by `compute_z_bcs!`; `λ` ignored, so the user must put the whole flux in `F_e` (the condition degenerates to a plain flux and is only attached by `LandModel` under implicit routing) | n/a | `F_e(tⁿ)` added by `compute_z_bcs!` as for a flux condition; `λ` on the diagonal of the boundary row, nothing in the right-hand side, `λ ϕ_bⁿ⁺¹` in the conservative update |
| `MixedCondition` (Robin, Oceananigans) | closure | `∂ϕ/∂z = a ϕ + b` at the face | Halo filled by Oceananigans | Rejected (not listed today; falls through to the halo path) | Rejected at `initialize`; Future work |

Which to use:

- A user who wants to prescribe a temperature or a pressure head at a boundary uses a `ValueBoundaryCondition` on the closure variable, exactly as today under explicit stepping; nothing else is required, and the condition is integrated implicitly when the variable is.
- `IMEXFluxBoundaryCondition` is for a flux that is *computed by another process* as a function of the boundary-cell state and must therefore be linearized to be integrated implicitly: the ground heat flux of the surface energy balance in this plan, and in future a coupler-supplied flux with its own sensitivity (e.g. an atmosphere model that returns `∂G/∂T_g`). It is the Oceananigans type that this role already has (used there for bulk drag and, in 0.119, relaxation terms), so Terrarium gains no type of its own; `LandModel` constructs it internally, and users do not normally write one.
- Both implicit forms share the boundary-row code: a value condition is the affine flux with `λ = λ_b` and the inhomogeneity `−λ_b ϕ_bc` kept inside the operator (right-hand side), an IMEX flux is the affine flux with the inhomogeneity `F_e` kept in `G_exp`.

## Summary of changes

The work is organized in three phases.
Phase 1 is the measurement that issue #247 asks for and is a gate for Phase 3.
Phase 2 implements issue #248 and the shared boundary terms of the operator.
Phase 3 implements issue #247 on top of Phase 2, if Phase 1 shows that the explicit ground heat flux limits the step.

### Phase 1: measure whether the explicit ground heat flux limits `Δt`

A scratch script (under `scratch/`, not committed) runs a bare-ground `LandModel` (no snow, no vegetation, Richards hydrology, default IMEX routing) for a few days under the synthetic weather of experiment 3 of `examples/simulations/soil_timestepping.jl` (a `FunctionInputSource` with a diurnal cycle of air temperature and shortwave radiation), for a grid sweep `Δz_min ∈ {1, 2, 5} cm` and a step sweep `Δt ∈ {60 s, 5, 10, 15, 30 min, 1, 2 h}`, against IMEX at 60 s as the reference.
For each run it records the maximum and RMS error of the top-cell and skin temperatures and of `ground_heat_flux`, the first diverged step, and the empirical `λ = ΔG / ΔT_g` between consecutive steps, and compares the observed stability boundary with `2 C Δz_g / λ` and with `2 C Δz_g / D_g`.
Optionally a second forcing with strong daytime instability (large `a`) and a frozen column are added.
The results are recorded in the revision log of this plan with the configurations, and the reviewer decides whether Phase 3 is in scope.
No source code changes.

### Phase 2: implicit boundary terms of the `TridiagonalOperator` and value conditions on the closure variables (issue #248)

**P2.1 Affine boundary fluxes through the existing linear-coefficient hook of `TridiagonalOperator`.**
The operator already has the hook `compute_implicit_linear_coefficient(i, j, k, grid, args...)`, documented for "a linear sink or a linearized boundary flux", which enters the diagonal as `−Δt L_k` and whose `args` are the trailing arguments of `solve!` after `Δt`.
Reviewer decision 2: this hook is reused rather than adding a parallel set of boundary kernel functions.
A new unexported type `ImplicitBoundaryFlux` holds the per-face data, `coefficient` and `value`, each a `NamedTuple` `(top, bottom)` of `Field{Center, Center, Nothing}` on the ground grid, and is allocated by the process `implicit_operator` methods (P2.2) when a face needs it; the operator stores it in a new field `boundary` (`nothing` otherwise), since the data must live somewhere between `linearize!` and `implicit_update!`, and `solve!` passes `operator.boundary` as the trailing argument to `Oceananigans.Solvers.solve!`, so that it reaches `compute_implicit_linear_coefficient` through `args` exactly as the hook was designed.
For each boundary face the implicit part of the flux *out of the column* is `F_imp = λ (ϕ_b − ϕ_bc)`, with `λ ≥ 0` the `coefficient` (flux per unit of the target, e.g. W/m²/K for heat and 1/s for Richards flow), `ϕ_b` the boundary-cell value of the target, and `ϕ_bc` the reference `value` (the prescribed value for a value condition, zero for an IMEX flux whose inhomogeneity is already in the explicit stage).
The methods, all zero by dispatch for `nothing`:

- `compute_implicit_linear_coefficient(i, j, k, grid, boundary::ImplicitBoundaryFlux)`: `L_k = −λ_top / Δz_Nz` in row `Nz`, `−λ_bottom / Δz_1` in row 1, zero elsewhere, so the diagonal gains `Δt λ / Δz ≥ 0` at both boundary rows and the system stays an M-matrix.
- `compute_implicit_linear_rhs(i, j, k, grid, boundary, Δt)`: `Δt λ_top ϕ_bc,top / Δz_Nz` in row `Nz` and `Δt λ_bottom ϕ_bc,bottom / Δz_1` in row 1, the inhomogeneity that accompanies `L`; added by the process right-hand-side kernel functions.
- `compute_implicit_linear_tendency(i, j, k, grid, boundary, ϕ)`: `L_k ϕ_k` plus the inhomogeneity, i.e. `−λ_top (ϕ_Nz − ϕ_bc,top) / Δz_Nz` for `k = Nz` and `−λ_bottom (ϕ_1 − ϕ_bc,bottom) / Δz_1` for `k = 1`, which the hook's docstring already requires ("a nonzero `L` must also enter the conservative update as `Δt L ϕ`"); added to the conservative updates next to `compute_implicit_diffusion_tendency`.
- `compute_implicit_boundary_flux(i, j, grid, boundary, ::Top/Bottom, ϕ)`: the realized flux `λ (ϕ_b − ϕ_bc)` (positive upward at the top; at the bottom `λ_bottom (ϕ_bc − ϕ_1)`, positive upward *into* the column), for recording boundary fluxes (`water_flux`) and for tests.

The docstring of the operator, of the hook, and the "Tridiagonal operator" section of `solvers.md` gain the two boundary rows.

**P2.2 Boundary coefficients from the boundary conditions, shared by both operators.**
A generic kernel function `compute_implicit_boundary_coefficient!(boundary, i, j, grid, fields, clock, side::Union{Top, Bottom}, target_bc, prognostic_bc, conductance)` fills `coefficient[side]` and `value[side]` by dispatch on the two boundary condition objects of the face (the condition on the closure variable, e.g. `temperature`, and the condition on the prognostic variable, e.g. `internal_energy`), both taken from `state.<field>.boundary_conditions` on the host and passed to the kernel like Oceananigans passes them to `compute_z_bcs!`:

- `target_bc::BoundaryCondition{<:Value}`: `coefficient = conductance`, `value = getbc(target_bc, i, j, grid, clock, fields)`, where `conductance = 2 κ_b / Δz_b` is supplied by the process with `κ_b` the lagged conductivity *of the boundary cell* (reviewer decision 4: the halo cell's composition is not well defined, so the face interpolation `ℑzᵃᵃᶠ` of the explicit path is not used), so the implicit flux is the value flux of the halo formula in B1 with the boundary cell's conductivity at the current iterate.
- `prognostic_bc` an Oceananigans IMEX flux condition (the `IEFBC` alias, `BoundaryCondition{<:Flux{<:IMEXTimeDiscretization}}` in 0.119): `coefficient = max(λ, 0)` with `λ = implicit_flux_coefficient(prognostic_bc, side, …)` (negated at the bottom to match Terrarium's "flux out of the column" convention), `value = 0`, since the explicit part `F_e` already entered `u⁺` through `compute_z_bcs!`. The clamp mirrors Oceananigans' `dissipative_part` and keeps the M-matrix property for a coefficient that is nonpositive by accident.
- Any other pair: `coefficient = 0`, `value = 0`.

Host-side validation moves into the two `implicit_operator` methods: the value-condition rejection is removed; a value condition on the target and an IMEX flux on the prognostic at the *same* face are rejected (two implicit fluxes through one face); an IMEX flux condition without an explicit coefficient (Patankar form, B2) and a `MixedCondition` on the target are rejected; and an `ImplicitBoundaryFlux` is allocated only if at least one face has a value or IMEX flux condition, so operators without implicit boundary terms carry `nothing` and compile to the same code as now.
Value conditions are evaluated at `tⁿ` (the clock of the step), consistent with every other boundary forcing under IMEX (R7 of the IMEX plan); reviewer decision 3 accepts the one-step lag, recorded under Known limitations and Future work.

**P2.3 Explicit boundary tendencies skip the faces that the operator carries, by dispatch on the condition type.**
Under `Implicit()`, `compute_energy_tendencies!` and `compute_volumetric_water_content_tendency` receive the top and bottom conditions of the closure variable (passed from the host `compute_tendencies!` methods through the kernel arguments, after the `Timestepping` trait).
`compute_boundary_energy_tendency` and `compute_boundary_darcy_flux_divergence` gain the two conditions as arguments and compute each boundary-face flux with a kernel function `explicit_boundary_flux(i, j, k, grid, fields, side, bc, …)` that returns zero for `bc::BoundaryCondition{<:Value}` and the halo-based flux (gradient conditions, and zero for flux and default conditions) otherwise.
No flags are threaded: the only new kernel arguments are the condition objects themselves, which Oceananigans already passes to its own boundary kernels.
The `Explicit()` methods are unchanged and keep reading the halo for all condition types.
`water_outflow_timescale` and `cell_advection_timescale`, which reuse `compute_volumetric_water_content_tendency` with the resolved trait (revision 18), pass the same conditions.

**P2.4 Soil heat conduction.**
`linearize!` fills the boundary coefficients with `conductance = 2 κ_b / Δz_b` (P2.2), where `κ_b` is `compute_thermal_conductivity` of the boundary cell (`k = 1` or `k = Nz`) at the current iterate, in the same kernel that fills the face conductivities, and the right-hand side gains `compute_implicit_linear_rhs`.
`implicit_update!` adds `compute_implicit_linear_tendency` with the temperature of the iterate.
The explicit value flux uses the face-interpolated `ℑzᵃᵃᶠ` conductivity, which averages in the halo cell; the explicit and implicit value fluxes therefore agree only to the extent that the halo composition equals the boundary cell's, which the small-`Δt` comparison test accounts for.
The docstring of `implicit_operator(energy, …)` and the "Implicit vertical heat conduction" section of `soil_energy.md` describe the boundary rows.

**P2.5 Richards equation.**
Same pattern in the total head: `conductance = 2 K_b / Δz_b` with `K_b` the hydraulic conductivity of the boundary cell (which is also what `compute_face_hydraulic_conductivity` gives at the boundary faces, so explicit and implicit value fluxes agree here), the right-hand side gains `compute_implicit_linear_rhs`, and `compute_implicit_saturation_update` adds `compute_implicit_linear_tendency` divided by the porosity.
`compute_implicit_water_flux` additionally writes the realized boundary Darcy flux (`compute_implicit_boundary_flux`) into `water_flux` at a boundary face with a value condition, so that the heat step (solved after the water step) advects heat with the flux that moved the water, as revision 15 requires; faces with other conditions keep their `tⁿ` flux as now.
A value condition on `pressure_head` prescribes the *total* head `Ψ` (matric plus gravitational plus hydrostatic), as the field does; the docs say so, since the ponded-surface (`Ψ = 0` at the top) and water-table (`Ψ = z_wt` at the bottom) cases are the intended uses.

**P2.6 Removal of the explicit-only workarounds.**
The `ForwardEuler` overrides introduced by revision 19 solely because of the value-condition rejection are reverted where the value condition was the only reason: the "explicit, since value conditions are rejected" comments in `test/soil/soil_energy_tests.jl`, the Reactant configurations `soil_heat_column`, `soil_heat_column_stretched`, `soil_heat_column_input_bc` (added since the base revision; a time-varying input-valued surface temperature, which then exercises `getbc` of a `Variable` inside the implicit boundary kernel under Reactant), and `soil_heat_global`, and the `:soil_heat` benchmark configuration.
Reviewer decision 7: every example that is not about time stepping itself reverts to the default timestepper, i.e. `soil_heat_column`, `soil_global`, `soil_global_era5`, `speedy_dry_land`, the quick start, the Reactant page, and the three autodiff examples drop their `ForwardEuler` argument; `soil_timestepping.jl`, whose subject is the choice of timestepper, keeps its explicit schemes.
Tests whose purpose is explicit stepping (`adaptive_timestep.jl`, the explicit halves of the rejection tests, which become acceptance tests) keep `ForwardEuler`; the analytical heat conduction tests are run with both schemes where the tolerance allows.

### Phase 3: linearized ground heat flux (issue #247)

Phase 1 showed that the explicit flux does not limit the default step; the reviewer kept Phase 3 for robustness and accuracy at multi-hour steps and in strongly coupled, low-capacity soils, with the per-step linearization only (revision 5).

**P3.0 Investigation: the skin temperature as part of the implicit solve (reviewer decision 6).**
The skin has no heat capacity, so including it in the implicit heat solve means adding one algebraic row to each column: with the SEB linearized at an iterate `T_sᵐ`, `a (T_s − T_sᵐ) + G₀(T_sᵐ) = D_g (T_g − T_s)`, i.e. `(a + D_g) T_s − D_g T_g = a T_sᵐ − G₀(T_sᵐ)`.
Eliminating `T_s` from this row (its Schur complement) gives exactly the boundary row of P3.1, `λ = D_g a / (D_g + a)` on the diagonal and `F_e = Gᵐ − λ T_gᵐ` in the explicit part, so the linearized flux *is* the joint solve with the SEB linearized once per step at `tⁿ`.
A genuinely joint solve differs only in re-linearizing the SEB at every Picard iteration (re-solving the skin temperature at the current `T_g` iterate inside the heat `linearize!`, which gives `λᵐ` and `F_eᵐ`), which the `IMEXFluxBoundaryCondition` cannot express since its parts are evaluated by `compute_z_bcs!` at `tⁿ`, and which would require the soil hooks to reach the SEB, atmosphere, and snow processes.
Phase 1 adds to its sweep the IMEX run with the SEB re-solved after the step at `T_gⁿ⁺¹` (the result of a second Picard iteration of the skin), and reports the difference to the single linearization; if it is of the order of the error of the 60 s reference, the per-step linearization of P3.1 is kept, otherwise the per-iteration re-linearization is drafted as a revision of this plan (an `IMEXFluxBoundaryCondition` whose parts are discrete-form functions of the fields, evaluated inside `linearize!` rather than by `compute_z_bcs!`).
An extra tridiagonal row per column (a grid with `Nz + 1` levels for the heat operator) is not pursued: the Schur complement is exact and avoids a second field layout.


**P3.1 Sensitivity of the ground heat flux.**
`DiagnosedGroundHeatFlux` declares a new auxiliary `ground_heat_flux_coefficient` (`Ground(Top())`, W/m²/K).
A kernel function `compute_ground_heat_flux_coefficient(i, j, grid, fields, ghf, skinT, seb, constants, atmos, hydrology, snow)` returns `λ = D_g a / (D_g + a)` (B3) for `DiagnosedGroundHeatFlux` with `ImplicitSkinTemperature`, where `a` is a one-sided finite difference of the atmosphere-side demand `compute_ground_heat_flux_demand` with respect to the skin temperature at the converged `T_s` (step `h = √eps (1 + |T_s|)`, the same rule as `build_residual` of the `RootSolver`), evaluated once per column at the end of `solve_surface_energy_balance_kernel!` after the fluxes have been recomputed at the final `T_s`, at the cost of one extra evaluation of the radiative and turbulent fluxes.
With snow, the skin temperature solves `A T_s + G₀(T_s) = B` with the area-weighted conductance `A = (1 − f) D_g + f D_s` of `compute_skin_temperature`, so `dT_s/dT_g = (1 − f) D_g / (A + a)` and the sensitivity of the *bare-ground* flux `G` is `λ = D_g (a + f D_s) / (A + a)`, which reduces to the snow-free formula for `f = 0`; the derivation goes into the docstring.
`λ = 0` for `PrescribedSkinTemperature` (the demand does not depend on `T_g`) and for `PrescribedGroundHeatFlux`, by dispatch.
`λ` is clamped to `[0, D_g]`, which it satisfies analytically for `a ≥ 0`; `a < 0` (a demand that decreases with the skin temperature) is unphysical for the implemented flux schemes and is clamped away rather than allowed to destabilize the operator.
The coefficient is computed on every step regardless of the timestepper, so that explicit and implicit runs see the same SEB code path.

**P3.2 Explicit part and the IMEX flux condition.**
`DiagnosedGroundHeatFlux` also declares `ground_heat_flux_explicit` (`Ground(Top())`, W/m²), `F_e = G − λ T_g`, written in the same kernel.
With snow, `compute_snow_interface_fluxes!` writes two further interface auxiliaries of `LandModel`, `soil_heat_flux_coefficient = (1 − f) λ` and `soil_heat_flux_explicit = f Q_base + (1 − f) F_e`; without snow the soil fields are the SEB fields, as `soil_heat_flux` is today.
The snow share `f Q_base` stays explicit (reviewer decision 5): the snow energy tendency receives `f Q_base(tⁿ)` in the explicit step, and linearizing `Q_base` on the soil side only would break the snow–soil energy balance that `test/coupled_models/land_model_tests.jl` checks; a joint implicit treatment belongs to the implicit snow heat conduction of the IMEX plan's Future work.
`LandModel`'s `StateVariables` attaches `IMEXFluxBoundaryCondition(soil_heat_flux_explicit, soil_heat_flux_coefficient)` on `internal_energy` when `timestepping(internal_energy, model, get_timestepper(model))` is `Implicit()`, and the plain `SoilHeatFlux(soil_heat_flux)` otherwise, so explicit runs are bitwise unchanged and `soil_heat_flux` keeps its meaning (the total flux diagnosed at `tⁿ`) for output.
`compute_z_bcs!` then adds `F_e` to the energy tendency, and the heat `linearize!` picks up `λ` through the `IEFBC` dispatch of P2.2 with no heat-specific code.
`IMEXFluxBoundaryCondition` is imported from `Oceananigans.BoundaryConditions` and re-exported, so users and couplers can attach their own linearized fluxes (a coupler-side `λ`) to `internal_energy` or `saturation_water_ice`; see B5 for when it applies.
The constructor name exists in both 0.118 and 0.119, so the compat entry stays `0.118, 0.119` (reviewer decision 8).

**P3.3 Diagnostics.**
The realized soil heat flux of a step is `soil_heat_flux_explicit + soil_heat_flux_coefficient · T_gⁿ⁺¹`.
The fields hold their `tⁿ` values until the next `update_state!`, so the soil energy budget of an IMEX step closes against the realized flux, not against `soil_heat_flux`; the test in P3 and the docs state this.
The `ground_heat_flux` and `soil_heat_flux` diagnostics keep their `tⁿ` values; the realized flux is documented and reconstructed in the tests.

**P3.4 Wizard.**
The `TimeStepWizard` has no time scale for the explicit surface coupling today, and under Phase 3 none is needed for the bare-ground share.
If Phase 1 shows that `G` binds and Phase 3 is *not* implemented, a `surface_coupling_timescale = C Δz_g / λ` diagnostic (from the P3.1 coefficient) is the fallback, listed under Future work.

## Testing and verification

Phase 2 (`test/soil/soil_energy_tests.jl`, `test/soil/soil_hydrology_implicit_tests.jl`, `test/solvers/test_solvers.jl`):

- **Operator rows**: one implicit step on a small column with constant coefficients and a value condition at each boundary matches a dense backward Euler solve of the tridiagonal system with the boundary rows of P2.1 to roundoff (extension of the "linear consistency" test).
- **Explicit reproduction**: a column with a fixed surface temperature (and separately a fixed bottom temperature) stepped with `IMEX(ForwardEuler, BackwardEuler)` at a small `Δt` agrees with `ForwardEuler` at the same `Δt` to first order, and at large `Δt` with the fine explicit reference within a tolerance proportional to `Δt`; the same for a prescribed total head at the bottom (water table) and at the top (ponded infiltration, `Ψ = 0`) with Richards flow.
- **Conservation**: the column energy change per step equals `Δt` times the net boundary flux, with the value-condition face contributing the realized implicit flux `λ (T_Nz − T_bc)` of the final iterate, for `iterations ∈ {1, 2}`, with `FreeWater` phase change at the boundary, and with `Heun` as the explicit partner; the same for water, including the `water_flux` at the value-condition face.
- **Unconditional stability**: a value condition at 100 times the explicit limit of the boundary cell stays bounded and within the initial range (discrete maximum principle).
- **Time-dependent value**: the periodic surface temperature test (`heat_conduction_linear_periodic_ub`) runs under IMEX at the step sizes of the explicit test with a tolerance that accounts for first-order accuracy and the `tⁿ` evaluation of the boundary value.
- **Stefan benchmark**: `test/soil/soil_freeze_thaw_tests.jl` gains the Dirichlet variant of the Neumann problem (step in the surface temperature on a thawed column), which revision 15 could not run under implicit energy, with the same 1 cm front tolerance.
- **Explicit tendency dispatch**: under `Implicit()`, the explicit boundary tendency is zero at a value-condition face and unchanged at gradient and flux faces (direct kernel-function tests), and `water_outflow_timescale` ignores the value face.
- **Validation**: value conditions are accepted by `implicit_operator`; a value condition and an IMEX flux on the same face, and an IMEX flux without coefficient, are rejected with an `ArgumentError`; the routing tests in `test/timestepping/imex.jl` are updated.
- **Reactant and Enzyme**: the `soil_heat_*` Reactant configurations run under IMEX (CI); `test/differentiability/soil_energy_diff.jl` gains a value-condition case under IMEX, cross-checked with finite differences.

Phase 3 (`test/coupled_models/land_model_tests.jl`, `test/surface/`):

- **Coefficient**: `compute_ground_heat_flux_coefficient` matches a central finite difference of `G` with respect to `T_g` through a full SEB solve (perturb `ground_temperature`, re-solve, difference) to within the solver tolerance, with and without snow, and is zero for `PrescribedSkinTemperature` and `PrescribedGroundHeatFlux`.
- **Consistency**: at small `Δt`, a bare-ground `LandModel` with the IMEX flux condition agrees with the explicit flux condition to first order in `Δt`; the realized flux converges to `G` as `Δt → 0`.
- **Conservation**: the soil column energy change equals `Δt` times the realized flux `F_e + λ T_gⁿ⁺¹` plus the geothermal flux, with and without snow; the existing "soil + snow column energy balance closes against the atmosphere-side flux" test keeps its explicit configuration and gains an IMEX variant that closes against the realized flux.
- **Stability**: the Phase 1 sweep is rerun with Phase 3 and recorded in the revision log; the configuration that diverged first under the explicit flux becomes a regression test (bounded, within tolerance of the 60 s reference).
- **Routing**: `StateVariables` attaches the IMEX condition only under implicit routing of `internal_energy`; explicit `LandModel` snapshots are bitwise unchanged.
- **Reactant and Enzyme**: `land_default` and `land_soil_snow` exercise the IMEX condition under Reactant (CI); `test/differentiability/` gains a `LandModel` gradient through the linearized flux.

Each phase ends with the full test suite and a draft doc build; the Enzyme and Reactant suites are run locally only for the files this plan changes in their extensions or tests, otherwise left to CI.

## Documentation changes

- `docs/src/running/time_stepping.md`: the limitations on value conditions are removed; the "Structure of an IMEX step" and "Process hooks" sections mention the affine boundary flux and, with Phase 3, the linearized ground heat flux and the realized-flux budget; the statement "Boundary fluxes are evaluated at `tⁿ` and held fixed" is qualified.
- `docs/src/solvers/solvers.md`: the "Tridiagonal operator" derivation gains the boundary rows, the definition of the boundary coefficient and value, and the M-matrix argument with them; the `TridiagonalOperator` docstring and the new kernel functions are listed.
- `docs/src/processes/soil/soil_energy.md` ("Implicit vertical heat conduction") and `docs/src/processes/soil/soil_hydrology.md` ("Implicit Richards equation"): value conditions, the boundary coefficient `2 κ_b / Δz_b` (`2 K_b / Δz_b`), the recorded boundary `water_flux`, and the meaning of a value condition on the total head.
- `docs/src/processes/surface_energy/ground_heat_flux.md` and `skin_temperature.md` (Phase 3): the sensitivity `λ`, its derivation, the new auxiliaries, and the IMEX flux condition; `docs/src/models/` for the `LandModel` boundary condition.
- `docs/src/extending/implementing_processes.md` ("Enabling implicit timestepping"): how a process supplies the boundary conductance and reads IMEX flux conditions.
- Docstrings for every new or changed type, method, and kernel function, with `jldoctest` blocks where a short example is possible (the operator constructor with `boundary = true`).
- `docs/src/references.bib`: no new entries are required; Bonan (2019) is already cited for the linearly implicit land surface schemes.

## Known limitations

- The boundary value of a value condition and the explicit part `F_e` of a linearized flux are evaluated at `tⁿ`, so a time-dependent boundary value lags by one step (accepted by reviewer decision 3); the scheme stays first order.
- A `MixedCondition` on a closure variable is rejected under implicit routing.
- The boundary coefficient of a value condition uses the lagged conductivity of the iterate, so with one Picard iteration and phase change at the boundary cell the realized flux is that of the lagged `κ_b`; conservation holds for any iteration count.
- The heat of water *entering* through a boundary face with a value condition on `pressure_head` is still added explicitly with the Darcy flux at `tⁿ` (`compute_boundary_advective_energy_tendency`), while the water itself moves with the realized implicit flux; energy and water are each conserved, but the entering heat corresponds to the `tⁿ` flux. Outflow is implicit.
- Phase 3 linearizes only the bare-ground share of the soil heat flux; the snow-covered share `f Q_base` stays explicit, and the snow heat conduction remains the limit of the `LandModel` step (15 min).
- The realized soil heat flux differs from the SEB's `G` at `tⁿ` by `λ (T_gⁿ⁺¹ − T_gⁿ)`; the atmosphere-side budget is closed at `tⁿ` and the soil budget against the realized flux.
- The finite-difference sensitivity `a` costs one extra evaluation of the surface fluxes per column and step and is only as smooth as the flux parameterizations; stability functions with kinks give a piecewise `λ`, which affects accuracy, not stability (any `λ ∈ [0, D_g]` keeps the operator an M-matrix).
- A user-supplied `IMEXFluxBoundaryCondition` without an explicit coefficient (Patankar split) is rejected.

## Future work

- Implicit snow heat conduction with a joint linearization of `Q_base` on both sides (IMEX plan, Future work), which would make the snow-covered share of the soil heat flux implicit as well.
- A `surface_coupling_timescale` diagnostic for the `TimeStepWizard` from the Phase 3 coefficient, if the explicit flux is kept in some configuration.
- Evaluating value conditions and `F_e` at `tⁿ⁺¹` once the IMEX driver can advance the clock before the implicit step (R7 of the IMEX plan), which removes the one-step lag of decision 3.
- Treating the heat of water entering through value-condition faces with the realized flux (requires the water step to record the entering heat for the heat step).
- A mixed (Robin) condition on the closure variables, which Oceananigans' `MixedCondition` halo fill already supports explicitly, as a third affine case of P2.2.

## Reviewer decisions

Decided on 2026-12-05 (revision 3):

1. **Phasing**: Phase 1 (measurement) before Phase 2, Phase 3 gated on its result. Accepted.
2. **Operator representation** (P2.1): reuse the existing `compute_implicit_linear_coefficient` hook with the boundary data threaded through the `args` of `solve!`.
3. **Evaluation time of value conditions** (P2.2): `tⁿ`; the lag is recorded as a limitation and under Future work.
4. **Boundary conductivity** (P2.4): the boundary cell's own conductivity, since the halo is not necessarily well defined.
5. **Snow share** (P3.2): stays explicit.
6. **Skin temperature** (P3.0): investigate including the skin temperature in the implicit solve; the plan shows that the linearized flux is its Schur complement and makes the per-iteration re-linearization a Phase 1 measurement.
7. **Scope of P2.6**: all examples that are not about time stepping revert to the default timestepper.
8. **Oceananigans compat**: unchanged (`0.118, 0.119`), since the PR relies on no name that only exists in 0.119.

## Revision log

> **Revision 1, 2026-11-27 (Claude Fable 5.1).** Initial draft.
>
> **Revision 2, 2026-12-05 (Claude Fable 5.1).** Rebased on `main` at 3d883cbe9 (2026-12-04).
> No file that this plan changes was modified in the meantime; the plan was updated for Oceananigans 0.119 (CompatHelper bump in PR #341; `IMEXFluxTimeDiscretization` is now `IMEXTimeDiscretization`, with the constructor and `IEFBC` alias unchanged), for the renamed global soil examples (`soil_heat_global*` became `soil_global` and `soil_global_era5`, PR #331), and for the new Reactant configuration `soil_heat_column_input_bc` (PR #332), which P2.6 adds to the configurations that switch to IMEX.
> Decision 8 on the compat lower bound was added.
>
> **Revision 3, 2026-12-06 (Claude Fable 5.1).** Reviewer feedback: the plan did not state how each boundary condition type behaves under each timestepping class, what an `IMEXFluxBoundaryCondition` is, and when it is meant to be used; the new section B5 answers this with a table.
> The eight decisions were recorded (see Reviewer decisions): the boundary terms reuse the `compute_implicit_linear_coefficient` hook (P2.1 rewritten, with an unexported `ImplicitBoundaryFlux` holder passed through the `args` of `solve!`), the boundary conductivity is that of the boundary cell (P2.2, P2.4, P2.5), the `tⁿ` evaluation is a recorded limitation, the snow share stays explicit, all non-timestepping examples revert to the default timestepper (P2.6), the compat entry is unchanged, and a new item P3.0 investigates the skin temperature as part of the implicit solve and adds the per-iteration re-linearization to the Phase 1 measurement.
> **Approved 2026-12-06** (Brian Groenke).
> Notation: the boundary flux is `F` (explicit part `F_e`, implicit coefficient `λ`) instead of `J`, at the reviewer's request.
>
> **Revision 4, 2026-12-06 (Claude Opus 5.5 subagent, recorded by Claude Fable 5.1).** Phase 1 results (scratch scripts `scratch/imex_boundary_coupling/ground_heat_flux_sweep.jl` and `dry_divergence.jl`, logs under `scratch/imex_boundary_coupling/results/`, not committed).
> A bare-ground `LandModel` with the Richards soil and initial state of experiment 3 of `soil_timestepping.jl` was run for 4 days under its synthetic weather, under a strongly unstable variant (900 W/m², 1 m/s), a frozen variant (−5 °C), and three stress variants (10 m/s wind, 10 m/s wind with `κₛ = 10`, and a dry column at saturation 0.05 with 10 m/s wind), for `Δz_min ∈ {1, 2, 5} cm` and `Δt ∈ {5, 10, 15, 30 min, 1, 2 h}` against IMEX at 60 s.
> No run with the default wet soil diverged up to 2 h, for any `Δz_min`, and the errors grow linearly with `Δt` with nearly the same magnitude for all grids (standard forcing at 15 min: top-cell temperature RMS error 0.18 to 0.22 K, ground heat flux RMS error 2.0 to 3.0 W/m²), so they are set by the `tⁿ` evaluation of the surface energy balance, not by the top cell.
> The fixed-forcing sensitivity `λ = ∂G/∂T_g` (finite difference through the SEB) is 6 to 17 W/m²/K for the realistic forcings and at most 42 W/m²/K under the stress forcings, consistent with `λ = D_g a / (D_g + a) ≤ a`; the consecutive-step ratio `ΔG/ΔT_g` is dominated by the forcing change and is not a usable sensitivity.
> The isolated-cell limit `2 C Δz_g / λ` of B3 (42 min for 1 cm) is too pessimistic because the neighboring conduction is implicit; the relevant bound is that of an explicit flux on a backward Euler half-space, `Δt ≲ 2 C κ_soil / λ²`, which does not depend on `Δz_g` for thin top cells and is 3 to 35 h in these runs (B3 corrected).
> It binds only for the dry column under strong wind, which diverged at 2 h with a 1 cm top cell (predicted limit 2.2 h) and oscillated at 1 h.
> P3.0: the ground heat flux re-solved at `T_gⁿ⁺¹` differs from the per-step linearization `Gⁿ + λ (T_gⁿ⁺¹ − T_gⁿ)` by 0.005 to 0.09 W/m² RMS at 15 min and 0.02 to 0.38 W/m² at 30 min, i.e. 1 to 5% of the ground heat flux error of the run and at or below the error of the 60 s reference, so the per-step linearization of P3.1 is sufficient and the per-iteration re-linearization is not pursued.
> Conclusion: the explicit ground heat flux does not limit the default `LandModel` step for any tested `Δz_min`; Phase 3 would improve robustness and accuracy at multi-hour steps and in strongly coupled, low-capacity soils, and the reviewer decides whether it stays in scope.
> Deviations: the worktree had no `Manifest.toml`, so instantiation resolved a git-ignored one; `C` is the sensible top-cell capacity only; the half-space bound is a constant-coefficient estimate that matched the observed thresholds to about 10%.
>
> **Revision 5, 2026-12-06 (Claude Fable 5.1). Approved.** Reviewer decision on the Phase 1 results: Phase 3 stays in scope, with the per-step linearization of P3.1 only; the per-iteration re-linearization investigated in P3.0 is dropped (not even as future work), since its effect is 1 to 5% of the time-stepping error.
> Phase 2 starts next.
>
> **Revision 6, 2026-12-06 (Claude Opus 5.5 subagent, recorded by Claude Fable 5.1). Phase 2 implementation notes.**
> Phase 2 (P2.1 to P2.6) was implemented as planned, with the following deviations.
> The boundary coefficients are filled by a separate XY kernel rather than in the kernel of the face conductivities, since writing per-column fields from a three-dimensional kernel would race.
> `compute_implicit_boundary_coefficient!` takes separate fields for the two boundary conditions, because a value condition is evaluated with the fields of the halo fill and an IMEX flux condition on the saturation with those of `compute_z_bcs!`.
> The explicit value flux interpolates the conductivity with the halo cell, whose saturation is never filled and is zero, so for a wet column the explicit and implicit value fluxes differ by about 13% in conductance; the explicit reproduction test of the heat operator therefore uses a dry column.
> The ponded-surface case (`Ψ = 0`) saturates the top cell, where an explicit reference is unusable, so a wet-surface case (`Ψ = -0.3`) was added for the explicit reproduction, and the ponded case checks boundedness, the recorded `water_flux`, and that the column gains at most the realized inflow.
> The maximum error of the step heat test under IMEX is 0.11, against 0.06 explicitly, and its tolerance was raised to 0.15; the profile error of the Dirichlet Stefan variant excludes the two cells next to the front (front error 2.8 mm at 1 h, 4.7 mm at 3 h).
> `cell_advection_timescale` for explicit heat still reads the halo Darcy flux; only the water-outflow path skips value faces.
> The `:soil_heat` benchmark now uses the IMEX timestepper, so its committed results describe the earlier explicit runs until the benchmarks are rerun.
> The examples with `NoFlow` soil dropped their `ForwardEuler` argument but remain explicit, since that is the default timestepper of a `NoFlow` `SoilModel`; the Reactant `soil_heat_*` configurations pass `IMEX(ForwardEuler, BackwardEuler)` explicitly for the same reason.
> The full test suite (10017 tests), the Enzyme tests of `soil_energy_diff.jl` (the value-condition adjoint matches finite differences to about 1e-11), and the docstring doctests pass, and the draft doc build fails only on InterLinks inventories that cannot be fetched without network access.
> Under `Implicit()`, the boundary conditions of the closure variable are a required argument of the explicit Richards tendency, so that a missing argument fails with a `MethodError` instead of double counting a value-condition flux.
> The conservation tests obtain the realized boundary flux by re-solving the final linear system with the stored right-hand side.
> Open for the reviewer: whether re-solving with the stored right-hand side is acceptable for the tests; whether a `NoFlow` `SoilModel` should now default to IMEX; whether the `:soil_heat` benchmark change and the stale README numbers are acceptable until the next run; and whether the explicit value-flux path should stop reading the halo composition so that both schemes agree for wet columns.
>
> **Revision 7, 2026-12-06 (Claude Opus 5.5).** Reviewer decision: the explicit diffusive heat flux through the boundary faces uses the thermal conductivity of the adjacent boundary cell, not the average with the halo cell, whose composition is undefined.
> A new kernel function `compute_face_thermal_conductivity` averages the conductivities of cells `k − 1` and `k` with the indices clamped to `1, …, Nz`, so interior faces are unchanged and the boundary faces take the boundary cell's value, as in `compute_face_hydraulic_conductivity`.
> It replaces the `ℑzᵃᵃᶠ` interpolation in both `diffusive_heat_flux` and `compute_implicit_conductivity!`, so the explicit and implicit value fluxes now agree, and the unused `ℑzᵃᵃᶠ` import was removed.
> The explicit reproduction test of the heat operator now uses a wet column (saturation 0.8); with the previous interpolation, this column gave a small-step difference of 0.013 K and a convergence ratio outside the bounds.
> Its small step was reduced from `τ / 2` to `τ / 3`, because at `τ / 2` (here `Δt / τ = 0.499995`) forward Euler is at the margin of stability and its undamped odd-even mode at the boundary gives a difference of 0.072 K; below the margin the difference is first order in `Δt` (0.0020, 0.0015, 0.0011, and 0.00074 K at `τ / 2.2`, `τ / 3`, `τ / 4`, and `τ / 6`), and the 0.01 K bound is unchanged.
> The periodic and step heat diffusion errors are unchanged to all printed digits, and the gradient-condition conservation test passes with the boundary-cell conductivity.
> The full test suite (10017 tests) passes.
