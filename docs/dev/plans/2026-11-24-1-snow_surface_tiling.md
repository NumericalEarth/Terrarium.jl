# Snow and snow-free surface tiles with a melting-point-limited snow skin

> Status: **completed** Phases 1 to 5 and the follow-up canopy masking of the snow-tile albedo and lower default snow albedo (Rev 6) are implemented on branch `bg/snow-surface-tiling`.

Date of initial draft: 2026-11-24

Author: Claude Opus 5.5 (claude-opus-5-5) and Claude Fable 5.1 (claude-fable-5-1), Claude Code

Reviewer: Brian Groenke (brian.groenke@pik-potsdam.de)

Base revision: 7368cf643bcaf962668082124f1f1a367b4f2f83

## Originating prompt

> Create a new worktree for the snow issue and draft a plan

Approach chosen by the user: separate snow and snow-free tiles with a 0 °C cap on the snow skin temperature based on current `main`.

Revision 1 fixes the code design: the tiles are variable namespaces of the single `SurfaceEnergyBalance`, selected by dispatch on the snow argument (see the revision log).

## Problem description

Snow in a `LandModel` melts far too slowly, and in multi-year coupled runs it accumulates from year to year at high latitudes.
The issue draft `scratch/issues/13-snowmelt-limited-by-snow-conduction.md` records the evidence:

- A standalone column with `SingleLayerSnow` under warm forcing (15 °C air, 250 W/m² daily-mean shortwave) melts at about 1 mm/day, where the energy budget of a 0 °C snow surface under that forcing allows an order of magnitude more.
  The skin temperature settles at about +8 °C over a 97 % snow-covered surface.
  Lowering the snow albedo from 0.8 to 0.5 raises melt only to about 1.4 mm/day.
- In a 5-year coupled SpeedyWeather–Terrarium run (T64), SWE grows by about 0.16–0.21 m per year across Siberia, northern Canada, and Alaska, and about 1950 Northern Hemisphere land points keep snow through September.

The cause is structural.
`ImplicitSkinTemperature` solves one skin temperature $T_s$ per grid cell from

```math
R_{\text{net}}(T_s) + H(T_s) + LE(T_s) - (1 - f_{\text{snow}})\, G^{sf}(T_s, T_g) - f_{\text{snow}}\, G^{sn}(T_s, T_{\text{snow}}) = 0,
```

where the snow-top flux $G^{sn} = 2 \kappa_{\text{snow}} (T_{\text{snow}} - T_s) / d_{\text{snow}}$ conducts through half the bulk snow depth.
Nothing limits $T_s$ to the melting point over snow.
When the atmosphere supplies more energy than the conduction path can take, $T_s$ rises above 0 °C, the surplus returns to the atmosphere through longwave emission and weaker sensible heating, and only the small conductive flux reaches the pack.
For a 1 m deep pack and an 8 K difference, $G^{sn}$ is about 5 W/m², which matches the simulated melt rates.

## Background

Relevant code at the base revision:

- `src/processes/surface/skin_temperature.jl`: `ImplicitSkinTemperature`, the ground-only inverse `compute_skin_temperature(..., seb)`, the blended inverse `compute_skin_temperature(..., seb, constants, snow::AbstractSnow)`, and the Newton solve `solve_skin_temperature!` on the residual `Ts_prev − Ts_implicit`.
- `src/processes/surface/surface_energy_balance.jl`: the fused `solve_surface_energy_balance_kernel!`, which solves $T_s$, recomputes evapotranspiration, and then recomputes all fluxes at the final $T_s$; and the standalone `compute_surface_energy_fluxes!` entry point, which does not take `snow`.
- `src/processes/surface/radiative_fluxes.jl`: upwelling shortwave and longwave from the blended `albedo` and `emissivity` at the single $T_s$; `DiagnosedRadiativeFluxes` also has its own standalone `compute_auxiliary!` launch.
- `src/processes/surface/turbulent_fluxes.jl`: sensible heat at $T_s$; latent heat partitioned as $(1 - f)\, LE^{sf} + f\, LE^{sn}$, both at $T_s$; `DiagnosedTurbulentFluxes` also has its own standalone `compute_auxiliary!` launch.
- `src/processes/surface/ground_heat_flux.jl`: `compute_ground_heat_flux` for `ImplicitSkinTemperature` reads `fields.skin_temperature` directly.
- `src/processes/surface/albedo.jl`: `DiagnosticAlbedo` blends ground, vegetation, and snow albedo and emissivity by `f_snow` and `f_veg`, with the ground albedo depending on top-layer soil moisture.
- `src/processes/surface/evapotranspiration/*.jl`: bare-ground evaporation and canopy evapotranspiration declare `input(:skin_temperature)`, read it as the snow-free surface (and canopy) temperature, and scale their stored fluxes by `1 − f_snow` inside `compute_evapotranspiration_fluxes!`.
- `src/processes/surface/surface_hydrology.jl`: `compute_auxiliary!` passes `snow` to the evapotranspiration scheme for that scaling and runs before the surface energy balance in `LandModel`.
- `src/processes/snow/snow_interfaces.jl`: `compute_snow_surface_heat_flux` ($G^{sn}$) and `compute_snow_interface_fluxes!`, which store `snow_surface_heat_flux` $= f\, G^{sn}$, `snow_basal_heat_flux = f·Q_base`, `soil_heat_flux` $= f\, Q_{\text{base}} + (1 - f)\, G^{sf}$, and the sublimation $f\, E^{sn}$.
- `src/processes/snow/mass/snow_mass.jl`: `compute_snow_sublimation_flux`, evaluated at $T_s$ as a saturated surface.
- `src/processes/snow/energy/snow_energy.jl`: `dŪ_snow/dt = Q_base − Q_top + Q_precip + Q_subl`, with `Q_top = snow_surface_heat_flux`, gated by `W > 0`.
- `src/processes/snow/energy/snow_energy_closures.jl`: the `FreeWater` closure clips `snow_temperature` at 0 °C and keeps any energy above the fully melted reference in `snow_energy`.
- `src/models/coupled/land_model.jl`: `compute_auxiliary!` runs surface hydrology (evapotranspiration), then the albedo, then `solve_surface_energy_balance!`, then `compute_snow_interface_fluxes!`.
- `src/abstract_model.jl`: `variables(model)` maps the one-argument `variables` over `processes(model)`.
- `src/abstract_variables.jl` and `src/state_variables.jl`: variable `Namespace`s; namespaces are merged by name, a namespace of the state is itself a `StateVariables`, explicit timesteppers and the Heun cache recurse into namespaces, IMEX does not route namespaced variables, and input sources, the Rasters output, and the Reactant correctness test address namespaced paths.
- `src/diagnostics/surface_fluxes.jl`: `diagnose_skin_temperature_residual` and `diagnose_evaporation_flux` assume the single root solve and the `1 − f_snow` scaling.
- SpeedyWeather's `SpeedyWeatherTerrariumExt` copies `skin_temperature` (as the land surface temperature used for SpeedyWeather's own longwave), `sensible_heat_flux`, `latent_heat_flux / L_vap` (as the humidity flux), `snow_water_equivalent`, and `albedo`.

Established land models treat the problem in two ways.
Noah-MP [niuCommunityNoahLand2011](@cite) solves separate energy balances for its vegetated and bare fractions, each by Newton iteration, and then resets a snow-covered ground temperature above freezing to the freezing point and recomputes the fluxes at that temperature, with the resulting imbalance melting snow in the phase change step.
JULES [bestJointUKLand2011](@cite) solves one surface temperature per tile with a single linearized implicit increment, resets a snow or ice tile above the melting point to the melting point, and turns the excess energy over the step into melt, limited by the available snow.
CLM keeps one ground temperature per column with a thin top snow layer and resets layers above 0 °C to 0 °C in its phase change step.
Terrarium's single bulk snow layer cannot use the CLM approach without becoming multi-layer, so tiling with the Noah-MP sequence (solve, clamp, recompute the fluxes at the clamped temperature) is the smaller structural change.
Single-temperature alternatives were considered during review (a post-solve melt correction, and a pinned snow part inside the blended solve); both need the same per-tile flux evaluation, and both either violate energy conservation or need a three-way branch with an approximation in patchy snow, so tiling was retained.

## Summary of changes

### Physics

Each grid cell is split into a snow tile (area fraction `f = f_snow`) and a snow-free tile (`1 − f`), each with its own skin temperature and energy balance.
Both tiles share the atmospheric forcing and the aerodynamic resistance.
As in the current albedo blend, snow covers the vegetation, so vegetation and canopy evapotranspiration belong to the snow-free tile only.

Snow-free tile, skin temperature $T_s^{sf}$, solved as now but without the snow terms:

```math
R_{\text{net}}^{sf}(T_s^{sf}) + H^{sf}(T_s^{sf}) + LE^{sf}(T_s^{sf}) = G^{sf}(T_s^{sf}, T_g), \qquad G^{sf} = \frac{2 \kappa_s (T_g - T_s^{sf})}{\Delta z_g},
```

with the snow-free albedo and emissivity (ground and vegetation blend) and the evapotranspiration latent flux.

Snow tile, skin temperature $T_s^{sn}$:

```math
R_{\text{net}}^{sn}(T_s^{sn}) + H^{sn}(T_s^{sn}) + LE^{sn}(T_s^{sn}) = G^{sn}(T_s^{sn}, T_{\text{snow}}), \qquad G^{sn} = \frac{2 \kappa_{\text{snow}} (T_{\text{snow}} - T_s^{sn})}{d_{\text{snow}}},
```

with the snow albedo and emissivity and the sublimation latent flux.
The unconstrained root $T_s^{sn*}$ is limited to the melting point, $T_s^{sn} = \min(T_s^{sn*}, 0\,°\text{C})$, written with `ifelse`.
The energy delivered to the snowpack top is the snow tile's demand evaluated at the limited temperature,

```math
Q_{\text{top}}^{sn} = R_{\text{net}}^{sn}(T_s^{sn}) + H^{sn}(T_s^{sn}) + LE^{sn}(T_s^{sn}),
```

which equals the conductive flux $G^{sn}(T_s^{sn})$ whenever the limit is inactive (that is the root condition), and otherwise includes the surface-melt surplus that conduction alone could not carry.
The surplus

```math
Q_{\text{melt}} = Q_{\text{top}}^{sn} - G^{sn}(T_s^{sn}) \le 0
```

is stored as a diagnostic.
`snow_surface_heat_flux` becomes $f\, Q_{\text{top}}^{sn}$, so the existing snow energy tendency and `FreeWater` closure turn the surplus into liquid water and the existing drainage removes it.
Surface energy is conserved by construction: the atmosphere sees exactly the fluxes whose sum enters the snowpack.

Evapotranspiration is split the same way.
The snow-free tile evaporates and transpires at $T_s^{sf}$ with the existing schemes, unscaled.
The snow tile sublimates at $T_s^{sn}$ with `compute_snow_sublimation_flux`, unscaled.
The grid-cell-mean water fluxes consumed by the soil, the canopy interception, and the snow mass balance are the area-weighted sums applied afterwards, $(1 - f)\, E^{sf}$ and $f\, E^{sn}$.

Grid-cell outputs are area-weighted tile sums:

- `surface_shortwave_up`, `surface_longwave_up`, `surface_net_radiation`, `sensible_heat_flux`, and `latent_heat_flux` as $f\, X^{sn} + (1 - f)\, X^{sf}$;
- `evaporation_ground`, `transpiration`, and `evaporation_canopy` as $(1 - f)\, X^{sf}$, and `sublimation` as $f\, E^{sn}$;
- `albedo` and `emissivity` keep their current blended meaning;
- `ground_heat_flux` is the snow-free tile's $G^{sf}(T_s^{sf})$, as now the per-unit-area flux into the bare ground, and `soil_heat_flux` $= f\, Q_{\text{base}} + (1 - f)\, G^{sf}$ is unchanged in form;
- a grid-cell radiative skin temperature $T_{\text{rad}}$ from the aggregated longwave with the blended emissivity $\varepsilon$,
  ```math
  \varepsilon \sigma T_{\text{rad}}^4 = L_{\uparrow} - (1 - \varepsilon)\, L_{\downarrow},
  ```
  so that the coupled atmosphere, which only sees one surface temperature, emits the same longwave as Terrarium.

Without snow, or with a snow component and `f = 0`, the snow-free tile and the grid cell coincide and every output reduces to the base revision.

### Code

The implementation is split into phases, each leaving the test suite green, so that the tiling can be reviewed and merged incrementally.
The tiles are variable namespaces of the existing processes, not new process types.
Which tile a kernel function serves is carried by the `out` and `fields` the launch passes (the root state or a tile namespace) and by dispatch on the snow argument: the snow-free tile calls the existing no-snow methods with `snow = nothing`, and the snow tile calls the methods taking `snow::AbstractSnow`, which change meaning from "area-weighted blend" to "over snow".

#### Phase 1: `skin_temperature` becomes an auxiliary variable

`ImplicitSkinTemperature` declares `skin_temperature` as `prognostic`, which dates from the first draft of the energy balance and is not relied on anywhere: no extension, initializer, checkpoint, or test reads its prognostic status, and auxiliary fields persist across steps just as well, so the field still serves as the Newton initial guess.
The prognostic status costs a zero tendency field stepped every step, violates the rule that prognostic fields are mutated only by the timestepper, and under `Heun` the corrector restores the solved value to its start-of-step value while the stored fluxes were computed at the predictor-stage solve, leaving the state inconsistent until the next `compute_auxiliary!`.

1. Declare `skin_temperature` as `auxiliary` in `variables(::ImplicitSkinTemperature)`.
2. Drop the explicit `skin_temperature = state.skin_temperature` entry from the `out` tuples in `solve_surface_energy_balance!` and `compute_surface_energy_fluxes!`, since `auxiliary_fields(state, seb)` then includes it.
3. Reword the `initialize!` docstring and the sentence in `docs/src/processes/surface_energy/skin_temperature.md` that call the field prognostic: it persists as the initial guess of the solve.
4. Confirm that the existing surface, snow, coupled-model, and `Heun` tests pass unchanged, and that the Heun step now leaves `skin_temperature` at the value the stored fluxes were computed with.

This phase is independent of tiling and is merged first.
Everything below treats all skin temperatures, root and tile, as auxiliaries.

#### Phase 2: namespaces and snow-tile methods

1. **Namespaces from a two-argument `variables`.**
   `variables(seb::SurfaceEnergyBalance, ::Nothing) = variables(seb)` keeps every snow-free configuration unchanged.
   `variables(seb::SurfaceEnergyBalance, snow::AbstractSnow)` returns the root variables plus `namespace(:snow_free, tile_vars)` and `namespace(:snow, tile_vars)`.
   `tile_vars` are the variables the surface energy balance *owns*: the auxiliary `skin_temperature` (the solve target, persisted as the next step's initial guess), the auxiliary fluxes, `albedo`, and `emissivity`.
   Inputs such as `ground_temperature` are excluded by a kind filter and stay at root; tile kernels receive them through `merge(root_fields, tile_fields)`, with tile fields shadowing on name collisions such as `albedo`.
   The root variables with snow are the aggregated auxiliaries listed under Physics, the root `skin_temperature` holding $T_{\text{rad}}$, the root `ground_heat_flux`, and the diagnostic `snow_melt_energy_flux`.
   `variables(model::LandModel)` is overridden to call `variables(model.surface_energy_balance, model.snow)` and `variables(model.surface_hydrology, model.snow)` in place of the one-argument defaults.
   `variables(seb::PrescribedSurfaceEnergyBalance, snow::AbstractSnow)` returns the plain root set: with the coupler owning the fluxes there is nothing to tile, and the snow surface flux keeps its current conductive form.
2. **Snow methods become snow-tile methods.**
   `compute_skin_temperature(..., seb, constants, snow)` inverts the snow conduction only, $T_s^{sn} = T_{\text{snow}} - G_0\, d_{\text{snow}} / (2 \kappa_{\text{snow}})$, and must never be evaluated with the `nothing` placeholder of `snow_thermal_interface`, whose zero conductivity would divide by zero.
   `compute_latent_heat_flux(..., snow)` returns the sublimation latent flux alone.
   `compute_albedo(..., vegetation, snow, soil)` returns the snow albedo and emissivity alone; the no-snow method keeps the ground and vegetation blend for the snow-free tile.
   The `f_snow` weights leave these three functions and move to the aggregation.
   `compute_ground_heat_flux` for `ImplicitSkinTemperature` keeps reading `fields.skin_temperature`, which in the snow-free namespace is $T_s^{sf}$.

#### Phase 3: tile kernels and aggregation

3. **Two tile kernels and one aggregation kernel.**
   The existing `solve_surface_energy_balance_kernel!` becomes the snow-free tile kernel: it solves $T_s^{sf}$ with the no-snow methods, recomputes the evapotranspiration fluxes at $T_s^{sf}$ into the snow-free namespace (unscaled, so the recompute no longer takes `snow`), and recomputes the tile fluxes.
   A new `solve_snow_tile_kernel!` solves $T_s^{sn*}$ with the snow methods, applies $T_s^{sn} = \min(T_s^{sn*}, 0)$ with `ifelse`, recomputes the sublimation at $T_s^{sn}$ into the snow namespace, recomputes the tile fluxes at $T_s^{sn}$, and stores the tile demand $Q_{\text{top}}^{sn}$ and the conductive flux $G^{sn}(T_s^{sn})$.
   The snow tile solve is seeded from the previous $\min(T_s^{sn}, 0)$; the residual has a derivative kink at exactly 0 °C where the saturation humidity switches between ice and water, with both branches agreeing in value.
   A new `aggregate_surface_tiles_kernel!` (launched with `snow`, the only place that needs `f_snow`) writes the root area-weighted fluxes, the root `evaporation_ground`, `transpiration`, `evaporation_canopy`, and `sublimation` means, `snow_surface_heat_flux` $= f\, Q_{\text{top}}^{sn}$, `snow_melt_energy_flux` $= f\, Q_{\text{melt}}$, and $T_{\text{rad}}$ into the root `skin_temperature`.
   `solve_surface_energy_balance!(state, grid, seb, constants, atmos, hydrology, snow::AbstractSnow)` launches the three kernels in that order; the `nothing` method launches the first kernel alone on the root state, as now.
4. **Standalone flux launches.**
   The standalone `compute_auxiliary!` launches of `DiagnosedRadiativeFluxes` and `DiagnosedTurbulentFluxes` and the top-level `compute_surface_energy_fluxes!` operate on the root state and are therefore valid only without snow; with snow they are restricted at dispatch so they cannot silently disagree with the tiled solve.

#### Phase 4: evapotranspiration and snow interface

5. **Evapotranspiration per tile.**
   `variables(evtr::AbstractEvapotranspiration, snow::AbstractSnow)` moves the evapotranspiration auxiliaries and conductances into the `snow_free` namespace, declares `sublimation` in the `snow` namespace, and keeps the root grid-cell means under their current names, so the soil hydrology forcing, the canopy interception, and the snow mass balance keep reading what they read now.
   The evapotranspiration `input(:skin_temperature)` resolves inside the `snow_free` namespace to $T_s^{sf}$, so the evapotranspiration schemes need no code change to read the right temperature.
   `compute_auxiliary!` of `SurfaceHydrology` with snow launches the evapotranspiration kernel on the `snow_free` namespace with merged root fields and drops the `1 − f_snow` scaling from `compute_evapotranspiration_fluxes!`; the scaling happens once, in the aggregation.
   Without snow the evapotranspiration variables stay at root and the launch is unchanged.
6. **Snow interface kernel.**
   `compute_snow_interface_fluxes!` no longer computes the sublimation or the snow-top conductive flux; both come from the snow tile and the aggregation.
   It keeps `Q_base`, `snow_basal_heat_flux = f·Q_base`, and `soil_heat_flux = f·Q_base + (1 − f)·G`.
   `compute_snow_surface_heat_flux` stays as the kernel function used by the snow tile and the tests.

#### Phase 5: initialization, diagnostics, coupling, and documentation

7. **Initialization and diagnostics.**
   `initialize!(state, grid, seb, snow)` seeds the snow-free tile from the ground temperature, the snow tile from `min(snow_temperature, 0 °C)`, and the root `skin_temperature` from the ground temperature; the `nothing` method is unchanged.
   `diagnose_skin_temperature_residual` and `diagnose_evaporation_flux` in `src/diagnostics/surface_fluxes.jl` take a namespace argument and report per tile; the evaporation diagnostic reads the root mean instead of scaling.
8. **Coupling.**
   The SpeedyWeather extension needs no change: it keeps copying the root `skin_temperature` (now $T_{\text{rad}}$), the aggregated turbulent fluxes, and the blended `albedo`.
9. **Documentation and verification.**
   The documentation changes listed below, the column and coupled runs, and the benchmark close the plan.

All new code follows the kernel rules: `ifelse` for the limit, no throw paths, `NF`-typed constants, and no allocations.
The melting-point limit has a kink at 0 °C; Enzyme returns the one-sided derivative of the active branch, as for the existing phase-change closures.
The tile flux at the snowpack top is continuous through the limit, because $Q_{\text{top}}^{sn} = G^{sn}(T_s^{sn})$ at the root whenever the limit is inactive.
Two Newton solves per cell roughly double the cost of the surface energy balance kernel; the benchmark suite is rerun once at the end to record the change.

### Field names (resolved)

The root `skin_temperature` keeps its documented meaning, the longwave emission temperature of the land surface, and holds $T_{\text{rad}}$ with snow.
The tile skin temperatures live at `snow_free => skin_temperature` and `snow => skin_temperature`, so no field is renamed and outputs, diagnostics, and the coupling keep their meaning.
Without snow all three coincide and only the root field exists.

## Testing and verification

New and updated tests in `test/surface/` and `test/snow/`:

- **No-snow regression:** with `snow = nothing`, and with a snow component but zero SWE (`f = 0`), the root skin temperature and all root fluxes match the base revision to round-off, and the state carries the tile namespaces only in the second case.
- **Namespaces:** `variables(seb, snow)` declares no input inside a tile namespace, the merged tile fields shadow the root on `albedo` and `emissivity`, and the tile `skin_temperature` fields persist across steps as initial guesses.
- **Melting-point limit:** for any forcing with $f > 0$, $T_s^{sn} \le 0\,°\text{C}$; when the limit is inactive, $Q_{\text{top}}^{sn}$ equals the conductive flux $G^{sn}(T_s^{sn})$ to solver tolerance and `snow_melt_energy_flux` is zero.
- **Energy closure:** per cell, $f\,(R_{\text{net}} + H + LE)^{sn} + (1 - f)\,(R_{\text{net}} + H + LE)^{sf} = f\, Q_{\text{top}}^{sn} + (1 - f)\, G^{sf}$, and the aggregated outputs equal the tile-weighted sums.
- **Water closure:** the root `evaporation_ground`, `transpiration`, `evaporation_canopy`, and `sublimation` equal the tile values weighted by `1 − f` and `f`, and the latent heat flux equals $\rho_w \left[(1 - f)\, L_{lv}\, E^{sf} + f\, L_{sg}\, E^{sn}\right]$.
- **Radiative temperature:** $\varepsilon \sigma T_{\text{rad}}^4 + (1 - \varepsilon)\, L_{\downarrow}$ reproduces the aggregated `surface_longwave_up`.
- **Patchy snow:** with `f ≈ 0.5`, dark wet ground, and cold dry air, the snow-free tile settles above 0 °C while the snow tile settles below it, with no melt; this is the regime where a shared temperature fails.
- **Column melt test:** the idealized column of the issue (15 °C air, 250 W/m² daily-mean shortwave, 0.3 m SWE, 30 days) as a new unit test file `test/snow/snow_melt_tests.jl`, registered in `test/runtests.jl` next to the other snow tests.
  The run uses a `LandModel` with `SingleLayerSnow` on a single column with the default IMEX timestepper, kept short enough for the CPU test suite (a 15-minute step gives under 3000 steps for 30 days).
  The snow skin stays at or below 0 °C.
  The melt is measured as liquid production plus drainage, not as SWE loss alone, because the first melt is held below the capillary retention; its rate is bounded below by a threshold derived from the energy budget at 0 °C and documented in the test.
  The snowpack energy change over the run equals the time-integrated $f\, Q_{\text{top}}^{sn} + f\, Q_{\text{base}}$ plus precipitation and sublimation terms.
  The time-integrated `meltwater_flux` equals the time-integrated `infiltration` plus `surface_runoff` minus the rain reaching the ground, allowing for the one-step lag between drainage and the surface water input, which pins the connection from melt to runoff.
  The forcing and the melt-rate threshold are kept in the test file; the `scratch/` script of the issue is superseded by the test and not committed.
- **Melt-out:** a thin pack under the same forcing melts out completely; the test records the energy carried by `snow_energy` above the fully melted reference at the step the pack vanishes and checks it against the documented handling (see Known limitations).
- **Cold conditions:** under sub-freezing forcing, the limit is inactive and results stay close to the base revision (only the tile split changes the fluxes).
- **Differentiability:** extend `test/differentiability/snow_model_diff.jl` (or `prescribed_seb_diff.jl`) with an Enzyme reverse-mode check through `solve_surface_energy_balance!` with snow, on both sides of the limit, checked against finite differences away from the kink.
  Run locally because it touches the differentiability tests.
- **Reactant:** the change touches kernels used under Reactant; leave `test/reactant/` to CI unless the Reactant tests fail there.
- **GPU:** run the snow and surface test files on a GPU node (the user submits the job).

Results of the column melt test (Phase 5): with the snow albedo of 0.8, the 0.3 m pack melts at 42.8 mm/day over the first 4 days (liquid production plus drainage), against an energy-budget lower bound of 13.0 mm/day from the absorbed radiation at 0 °C, and melts out after about 7.5 days.
With a snow albedo of 0.5, it melts at 60.7 mm/day over the same window and melts out after about 5.5 days.
Before the tiling, the same column melted at about 1 mm/day (0.8) and 1.4 mm/day (0.5).
The snowpack energy budget closes to a relative error of 10⁻¹⁵, and the time-integrated drainage equals the surface water input (infiltration plus surface runoff) to round-off.

Comparison with the untiled solve, run on the Phase 1 commit `b0f9b8e71` in the warm column of the issue (15 °C air, 250 W/m² shortwave, 0.3 m SWE, 2 days at a 15-minute step):

| Quantity | Blended solve | Blended solve + 0 °C clamp | Tiled solve |
|---|---|---|---|
| Skin temperature | +11.5 °C | 0 °C | 0 °C (snow tile) |
| Mean energy into the pack top | 3.1 W/m² | 180 W/m² | 167 W/m² |
| Change in SWE | −0.13 mm/day | −33.1 mm/day | −29.7 mm/day |
| Drained meltwater | 0 | 34.7 mm/day | 31 mm/day |

The blended solve confirms the bug, worse than the issue states: at 97 % snow cover the skin settles above 11 °C, the pack receives only enough energy to warm to 0 °C, and the surplus goes into the 3 % snow-free patch (about 340 W/m² per unit snow-free area).
The clamp experiment limited the blended skin temperature to 0 °C after the solve wherever snow is present and routed the remaining energy balance residual into the pack top.
It brings the melt rate within about 11 % of the tiled solve but pins the snow-free fraction to 0 °C as well, crediting its share of the absorbed energy to melt and reversing its ground heat flux.
It also defines the melt energy as whatever residual is left, so a nonconverged solve passes unnoticed, and the Newton solve stalls when seeded at exactly 0 °C (the step bound of `RootSolver` near zero), which sent about 100 W/m² of spurious cooling into the pack for two to three steps after each warm-to-cold transition.

Verification beyond the tests:

- Run the column melt test configuration with snow albedo 0.8 and 0.5 and record the melt rates in the PR.
- Rerun the coupled `docs/joss` simulation for at least two years on the GPU and compare the September Northern Hemisphere snow-covered points and the SWE trend against `run_0002`.
- Run the full test suite, a draft doc build, and the CPU benchmark once to record the cost of the second solve.

## Documentation changes

- `docs/src/processes/surface_energy/skin_temperature.md`: the tiled energy balance, the melting-point limit, and the radiative temperature, with the equations above.
- `docs/src/processes/surface_energy/surface_energy_balance.md`: the tile namespaces, the aggregation of tile fluxes, which fields belong to which tile, and the restriction of the standalone flux launches to the no-snow case.
- `docs/src/processes/surface_energy/albedo.md`: the snow-tile and snow-free albedo and emissivity.
- `docs/src/processes/surface_hydrology/evapotranspiration.md`: the per-tile evaporation and the aggregation.
- `docs/src/processes/snow/snow_energy.md`: `Q_top` now includes the surface-melt surplus, and `snow_melt_energy_flux`.
- Notation: the existing surface energy balance pages and docstrings use `H_s`, `H_l`, and `S` for the sensible heat, latent heat, and snow-top flux; revisit them to adopt the notation of this plan ($H$, $LE$, and $G$ with the `sn` and `sf` superscripts for the snow-covered and snow-free tiles on the skin temperature and fluxes).
- `docs/src/running/`: the namespaced output paths `snow_free => skin_temperature` and `snow => skin_temperature`.
- Docstrings of all changed kernel functions, the two-argument `variables` methods, and the new fields.
- `docs/src/references.bib`: entries for Noah-MP [niuCommunityNoahLand2011](@cite) and JULES [bestJointUKLand2011](@cite).

## Known limitations

- Both tiles share one aerodynamic resistance; snow and snow-free roughness lengths are not distinguished.
- Snow fully buries the vegetation in the snow tile for evapotranspiration; there is no canopy snow or snow under a canopy.
  For the albedo, the canopy masks the snow over the vegetated fraction since Rev 6, an interim measure: short vegetation that snow would bury also masks it, and the shortwave absorbed by the canopy over snow enters the energy balance of the snow-covered tile (and thus the snowmelt) rather than a canopy energy balance (`TODO` in `compute_albedo` for `SnowCovered`).
- The snow albedo stays constant (`ConstantSnowAlbedo`); albedo aging is separate future work and would further increase melt.
  Since Rev 6 the default is 0.7, an effective value for aged and melting snow rather than the fresh-snow value 0.8.
- Snow still persists through the summer in the high Arctic of the coupled SpeedyWeather runs (Rev 6): with the canopy masking and a snow albedo of 0.7, 524 of 2456 seasonal land points north of 40° N keep more than 10 mm SWE on 31 August of the first year, 347 of them north of 70° N, where the June to August air at these points averages −4.9 °C; the mean SWE north of 40° N on 31 August still grows by about 13 mm from the first year to the second.
- The tile skin temperatures are diagnostic roots, not prognostic states, so a newly snow-covered area has no thermal memory of its own; this matches the current single skin temperature.
- Energy at melt-out: when the surplus over a step exceeds the pack's remaining latent content, `snow_energy` rises above the fully melted reference, the closure clips the temperature at 0 °C, drainage leaves the energy untouched, and it is discarded once the pack is gone.
  This is pre-existing behavior, but the plan makes it happen at every melt-out with larger fluxes.
  JULES avoids it by capping melt at the snow available in the step, which is a discrete-time rule Terrarium does not allow.
  The fractional cover damps it (`f` is small when the pack is thin), and the melt-out test quantifies it; routing the surplus of a fully liquid pack into `soil_heat_flux` is left to a follow-up.
  Measured (Phase 5, `test/snow/snow_melt_tests.jl`): a 0.02 m pack under the column melt forcing is below 1 μm of SWE after 112 steps (28 h), fully liquid, with `snow_energy` = 2.45·10⁴ J/m² above the fully melted reference, 0.37 % of the latent heat of the initial pack.
  Since the implicit drainage empties the pack only asymptotically, the SWE never reaches exactly zero, so `enforce_snow_constraints!` does not discard this energy: it stays with the vanishing pack, which with `f → 0` essentially no longer exchanges it (it grows by about 0.6 % over the following day), and the snowpack energy budget keeps closing to round-off.
- The prescribed surface energy balance does not tile; the coupler owns the fluxes and the snow surface flux keeps its conductive form.
- Two solves in every cell: with a snow component in the model, the snow tile solve runs in every grid cell on every step, including cells that are snow-free (`f = 0`).
  The kernel rules leave no clean way to skip it per cell: a data-dependent early return is control flow the Reactant raise cannot handle, a mask cannot skip Newton iterations, and launching over snow-covered cells only would need an allocated index list.
  The marginal cost is one additional solve's worth of flux evaluations per cell, since the current blended solve already evaluates the snow conduction and sublimation terms everywhere; the soil, Richards, and drainage kernels are unaffected.
  The CPU and GPU benchmarks on the branch are the acceptance gate.
  Measured in Phase 5 with a timing script (not the benchmark suite) on one CPU thread with Julia 1.10, `Float64`, 30 soil layers, and the default `LandModel` with `SingleLayerSnow`, Richards-equation soil hydrology, the IMEX timestepper, and the default `RootSolver`, timing `timestep!` after 10 warm-up steps (best of three repetitions): a full step costs 0.82 ms on the branch versus 0.61 ms at the base revision on a single column (2000 steps, ratio 1.35), 222 ms versus 206 ms on a 2048-column global grid (`FullGaussianGrid(16)`) without vegetation (300 steps, ratio 1.08), and 693 ms versus 650 ms on the same grid with prognostic vegetation (300 steps, ratio 1.07).
  The node was shared with other jobs, so the ratios carry a few percent of noise; the base revision does not run on Julia 1.12 or later (fixed on this branch in `d52870eea`), hence Julia 1.10.
  The second solve thus adds about a third to the step of a single column, where the surface kernels dominate, and well under a tenth on a global grid, where the soil, Richards, and vegetation kernels dominate.
  If the overhead is unacceptable, the fallback is the pinned single-solve scheme considered during review (one Newton solve with the snow part clamped at 0 °C inside the residual, plus two flux evaluations at 0 °C to select the branch), which shares the per-tile flux code and namespaces of this plan but approximates patchy snow.
- The standalone flux launches of the diagnosed radiative and turbulent fluxes are not available with snow.
- SpeedyWeather converts the aggregated latent heat flux to a humidity flux with the latent heat of vaporization only, so the sublimation part is slightly misconverted (about 13 %).
  Passing the water vapor mass flux instead belongs in the SpeedyWeather extension (to be recorded in `docs/dev/upstream`).
- Snow at temperatures above 0 °C remains possible inside the bulk pack only through the energy closure, as now; the limit applies to the surface.
- Reverse-mode differentiation differentiates the executed Newton iterations of the skin temperature solves, not the implicit function of the root, so a solve seeded at its own root yields the derivative at a fixed skin temperature (found in Phase 5; documented in the `ImplicitSkinTemperature` docstring).
  Reverse-mode compilation of the launch-level tiled solve with Enzyme did not finish within 1.5 h on Julia 1.10, so the adjoint is tested at the kernel-function level.
  A rerun with Adapt restricted to 4.7 (4.7.4, avoiding the Adapt 4.8 compile regression on Julia 1.10) was still compiling after 10 minutes at 1.7 GB, so the regression is not the cause.
  No test differentiated the untiled implicit solve at the launch level before this plan either, so the gap predates the tiling, which roughly doubles the work in the solve.

## Future work

- Snow albedo aging and a lower albedo for melting snow.
- Routing the melt-out energy surplus into the soil.
- Separate roughness lengths per tile once the atmosphere scheme supports them.
- Canopy snow interception and a vegetation tile that can protrude through the snowpack.
- A burial fraction of the vegetation from the snow depth and the canopy height, so that only vegetation protruding from the snow masks it, and a canopy energy balance for the shortwave absorbed by the canopy over snow (replacing the interim canopy masking of Rev 6).
- Cover tiles (bare, vegetated, or per plant functional type) as sibling or enclosing namespaces, with the snow split applied inside each; the tile weights then become `f_cover · f_snow|cover`.
- Pass tile-aware fluxes (water vapor mass flux, radiative temperature) explicitly to SpeedyWeather.
- A `PrognosticSkinTemperature` that integrates the skin temperature with the ODE form of the surface energy balance, `c_s ∂T_s/∂t = R_net(T_s) + H(T_s) + LE(T_s) − G(T_s)`, implicitly in the timestepper as part of the coupled system rather than as a diagnostic root solve (too stiff for explicit time stepping; raised in the review of #330).
- Define `ground_heat_flux` only in the tile namespaces and form the grid-cell soil-top flux lazily (e.g. as a field operation used as the soil boundary condition), which would also remove the root `soil_heat_flux` field; this needs a check that operations work as boundary conditions of fields (raised in the review of #330).
- An implicit-function adjoint rule (`EnzymeRules`) for the skin temperature root solve, `dT*/dp = −(∂R/∂T)⁻¹ ∂R/∂p` at the converged root, applying to both tiles and the untiled solve; it would remove the Newton iterations from the reverse pass and give the implicit derivative regardless of the seed (separate plan and pull request).

## Revision log

- Rev 1 (2026-11-26, Claude Fable 5.1, Claude Code): code design revised after review; physics unchanged.
  The tiles are namespaces created by a two-argument `variables(seb, snow)` of the single `SurfaceEnergyBalance`, not a new process type, a tile tag, or renamed fields.
  Tile behavior is selected by dispatch on `snow = nothing` (snow-free tile, existing methods) versus `snow::AbstractSnow` (snow tile), with the `f_snow` blends moved from the kernel functions into one aggregation kernel.
  Evapotranspiration is split per tile with the fractional blending applied afterwards.
  The field-naming decision is resolved (root `skin_temperature` keeps its meaning and holds $T_{\text{rad}}$).
  The implementation is phased, with `skin_temperature` changing from prognostic to auxiliary as a standalone first phase.
  Added: the Noah-MP and JULES precedents, the restriction of the standalone flux launches and of the prescribed path, the solver seeding and the 0 °C kink, the stored tile demand and the `snow_melt_energy_flux` diagnostic, the melt-out energy and two-solve cost limitations, the patchy-snow and water-closure tests, and the column melt test as a unit test with a melt-to-runoff check.

  > Ok write this up as revision 1. However, for ET, I would suggest trying to rewrite it so that it is also separated between snow-covered and snow-free with the fractional blending applied afterwards.
- Rev 2 (2026-11-27, Claude Opus 5.5 (claude-opus-5-5), Claude Code): deviations found while implementing Phase 3; physics unchanged.
  The Newton iteration of the default `RootSolver` (RootSolvers.jl) bounds its steps by `20·(|x| + √eps)` about the iterate, so a skin temperature solved in °C cannot leave a seed at or near exactly 0 °C, where a melting snow tile sits.
  `ObjectiveFunction` gains an `offset` (default `false`, the additive identity) by which the `RootSolver` shifts its iteration variable, and both tile solves iterate in Kelvin (`offset = 273.15 K`, see `skin_temperature_objective`); the snow tile is still seeded from `min(Tₛˢⁿ_prev, 0 °C)` as planned.
  The seeding of the tile skin temperatures from the ground temperature in `initialize!` (item 7) is moved forward from Phase 5 to Phase 3, so that the first tile solves start from a physical guess instead of 0 °C.
  The sublimation `f·E_subl(Tₛˢⁿ)` and the snow-top flux `f·Q_topˢⁿ` are written by the aggregation in Phase 3 (item 6 of Phase 4 is thereby partly done); `compute_snow_interface_fluxes!` keeps computing them, in their conductive form, only for the untiled `PrescribedSurfaceEnergyBalance`.
  `snow_melt_energy_flux` is set to exactly zero while the snow tile is below the melting point, rather than to the solver-tolerance difference `Q_topˢⁿ − Gˢⁿ`.
- Rev 3 (2026-11-27, Claude Opus 5.5 (claude-opus-5-5), Claude Code): deviations found while implementing Phase 4; physics unchanged.
  The evapotranspiration conductances are replicated in the `snow_free` namespace but also kept at the root, because the canopy interception, the Richards-equation soil hydrology, and the soil diffusion timescales retrieve all variables of the evapotranspiration scheme from the root; the aggregation copies the snow-free conductances to the root, so that the root conductances are those of the snow-free tile rather than stale.
  The evapotranspiration `compute_auxiliary!` launches gain methods taking a surface tile marker, which store into and read from the tile namespace through the tile methods of `auxiliary_fields` and `get_fields`; the surface hydrology launches them on the snow-free tile when a snow component is present.
  The evapotranspiration namespaces are declared by the surface hydrology, which does not know the surface energy balance, so the evapotranspiration is split whenever a snow component is present, also with a `PrescribedSurfaceEnergyBalance`.
  There, the snow-free tile is evaluated at the prescribed grid-cell skin temperature, so the root means `(1 − f)·Eˢᶠ` equal the scaled fluxes of the base revision, and the prescribed solve launches a separate aggregation of the root means.
  In that configuration the root `sublimation` is still computed by `compute_snow_interface_fluxes!` at the prescribed skin temperature, and `snow => sublimation` is not written.
- Rev 4 (2026-11-28, Claude Fable 5.1 (claude-fable-5-1), Claude Code): the sublimation moves from the snow code into the evapotranspiration on the snow-covered tile; physics unchanged.
  `compute_snow_sublimation_flux` (snow mass balance) becomes `compute_sublimation_flux` of the evapotranspiration, which reads the `skin_temperature` in `fields` like the other evapotranspiration flux functions.
  The surface hydrology launches the evapotranspiration `compute_auxiliary!` on both tiles: the snow-free tile computes the evapotranspiration and the snow-covered tile stores `snow => sublimation` (`compute_sublimation!`), independently of the evapotranspiration scheme.
  The snow-covered tile solve recomputes `snow => sublimation` at the solved skin temperature, as the snow-free tile solve recomputes the evapotranspiration fluxes, and the aggregation forms the root `sublimation = f·E_subl` from the stored tile value alongside the evapotranspiration means, also for the `PrescribedSurfaceEnergyBalance`.
  `compute_snow_interface_fluxes!` no longer writes the sublimation nor needs the atmosphere, so the root `sublimation` requires a surface hydrology, as the evapotranspiration fluxes do.
  The tile evapotranspiration launches do not take the snow component (the tile marker already implies it): each scheme has a `SnowFree` method with only the soil optional, and one scheme-independent `SnowCovered` method computes the sublimation.
  The marker base type is named `AbstractSnowTile` rather than `AbstractSurfaceTile`, since the markers split by snow cover only; a land-cover level of tiling (bare versus vegetated, each snow-free or snow-covered) would need nested namespaces, a tree-shaped aggregation, and a decision on a shared versus per-tile snowpack, and is left to future work.
  The aggregation kernel functions run at the grid-cell level: they take the root `fields` with the tile namespaces as nested tuples (`fields.snow_free`, `fields.snow`), which `get_fields` now builds by merging namespaces of the same name declared by several components (as the state constructor does), and they read the snow-covered area fraction through the snow accessor rather than as an argument.
  The evapotranspiration conductances are no longer replicated in the `snow_free` namespace nor copied back to the root (superseding the conductance deviation of Rev 3): they depend on neither the snow cover nor the skin temperature, so they are declared at the root only (`conductance_variables`) and read from there by the snow-free tile, whose namespace holds only the flux variables (`flux_variables`).
  The snow-covered tile stores its own vapor conductance `sublimation_conductance = 1/rₐ` alongside the `sublimation`, so that both tiles follow the same pattern of conductances held fixed during the skin temperature solve and fluxes recomputed at the solved temperature.

  > Refactor sublimation out of the snow code and into ET on the snow-covered path. Commit this separately.
- Rev 5 (2026-11-28, Claude Opus 5.5 (claude-opus-5-5), Claude Code): Phase 5 (initialization, diagnostics, tests, documentation, and the cost of the second solve); physics unchanged.
  The `initialize!` seeding moved forward to Phase 3 (Rev 2) had seeded the snow-covered tile from the ground temperature; it now seeds it from `min(T_snow, 0 °C)` as planned, through a small kernel (`compute_initial_skin_temperature!`), since the snow temperature is a field.
  The per-tile diagnostics take a tile marker (`SnowFree()` or `SnowCovered()`) rather than a namespace name, and the methods without a tile are unchanged.
  `diagnose_skin_temperature_residual(state, model, tile)` evaluates the new kernel function `compute_skin_temperature_residual` on the stored tile state; on the snow-covered tile it equals `Q_melt·d_snow/(2κ_snow) ≤ 0` while the limit is active, which the tests check.
  `diagnose_evaporation_flux(state, model, tile)` reports the evapotranspiration per unit tile area, the sublimation on the snow-covered tile through a new `SnowCovered` method of `total_evapotranspiration_flux`.
  The column melt test (`test/snow/snow_melt_tests.jl`) runs the full 30 days (2880 steps, about 1.5 min on the CPU including compilation); since the 0.3 m pack melts out after about 7.5 days, the melt-rate bound is evaluated over the first 4 days, and the albedo comparison (0.8 versus 0.5) is part of the test (see the results under Testing and verification).
  The rain term of the melt-to-runoff check is zero, since the column has no precipitation.
  The melt-out test showed that the implicit drainage empties the pack only asymptotically, so the energy above the fully melted reference is not discarded at melt-out but stays with the vanishing pack (Known limitations updated with the measured value).
  The no-snow regression against the base revision and the cold-conditions comparison are covered by the existing tests that compare the tiled solve at zero snow cover with the untiled solve and check the inactive limit under cold forcing; a direct comparison with the base revision inside the suite is not possible.
  The notation of the documentation pages and docstrings follows the plan (`H`, `LE`, and `Q_topˢⁿ` in place of `H_s`, `H_l`, and `S`), including the argument names of `compute_ground_heat_flux_demand`.
  The Enzyme check (`test/differentiability/snow_model_diff.jl`) differentiates the kernel functions of the snow-covered tile solve and the aggregation at a grid cell rather than the launch-level `solve_surface_energy_balance!`: the reverse-mode compilation of the launch-level solve with Enzyme on Julia 1.10 had not finished after about 1.5 h (6 GB, in Enzyme's attributor pass) and was abandoned, while the kernel-function form compiles in about 4 min.
  It checks the gradient of `f·Q_topˢⁿ` with respect to the air temperature and the downwelling shortwave radiation against central finite differences (relative tolerance 10⁻⁴) on both sides of the melting-point limit, and against the analytic `−f·(1 − α_snow)` while the limit is active.
  It also showed that the derivative is that of the executed Newton iterations: seeded at its own root, the solve takes no iteration and Enzyme returns the derivative at a fixed skin temperature (−4.27 instead of −0.32 W/m²/K under the cold forcing), so the test seeds the tile at 0 °C, and the limitation is documented in the `ImplicitSkinTemperature` docstring and on the skin temperature page.
  The cost of the second solve was measured with a timing script on a single column and a 2048-column global grid on Julia 1.10, since the base revision does not run on Julia 1.12 or later; the ratios are recorded in the Known limitations (1.35 on a column, 1.07 to 1.08 on the global grid).
  The draft doc build was not run, since the docs environment cannot be instantiated in the sandbox (it refreshes a git dependency over SSH); every `@docs` entry of the edited pages was checked by hand against the docstrings with a script mimicking Documenter's signature lookup.
  The coupled SpeedyWeather run and the GPU test run remain for the user.

  > Implement phase 5
- Rev 6 (2026-12-03, Claude Opus 5.5 (claude-opus-5-5), Claude Code): follow-up change after the validation; the snow-covered tile albedo masks the snow by the canopy, and the default snow albedo is lowered to 0.7.
  The column and coupled SpeedyWeather validation runs of the branch (scripts in `scratch/validation`, not committed) first exposed a separate bug on main, rain on snow carrying sensible heat relative to 273.16 °C, fixed in #336 and merged into the branch.
  With that fix, the branch melts out the column packs (temperate 31 May, arctic 14 July) with a closed snowpack energy budget, while the untiled baseline does not melt out at all.
  In the coupled runs, snow still persists through the summer over nearly all land north of 60° N and accumulates year over year, also on the branch (1490 of 2456 seasonal land points north of 40° N with more than 10 mm SWE on 31 August of the first year).
  A run with the snow albedo set to the dry bare-ground albedo (0.3) removes it (37 points, June to August air at the persistent points +5.3 °C instead of −8.8 °C), so the persistence is a snow–albedo feedback rather than a cold bias of the atmosphere alone; a snow albedo of 0.7 halves it (946 points) but does not remove it.
  Since `DiagnosticAlbedo` let the snow bury the vegetation, snow-covered forest took the albedo of open snow; the `SnowCovered` method of `compute_albedo` now blends snow and vegetation by the vegetated area fraction, `αˢⁿ = (1 − f_veg)·α_snow + f_veg·α_veg` (and likewise for the emissivity), with a `TODO` that short vegetation should be buried and that the canopy shortwave should not enter the snowmelt.
  The `DiagnosticAlbedo` docstring, the albedo and surface energy balance doc pages, and the snow tile albedo test follow the new blend; Known limitations and Future work are updated.
  The canopy masking alone (snow albedo 0.8) leaves 823 persistent points, mostly north of 60° N, so the default snow albedo of `ConstantSnowAlbedo` is also lowered from 0.8 to 0.7, with a note in its docstring that it is an effective value for aged and melting snow and an interim measure against the snow–albedo feedback.
  Results of the coupled runs on 31 August, for the 2456 seasonal land points north of 40° N:

  | Run | Points with SWE > 10 mm, 2025 | 2026 | Mean SWE, 2025 (mm) | 2026 (mm) |
  |---|---|---|---|---|
  | Snow albedo 0.8, no masking | 1490 | 1521 | 107.8 | 214.5 |
  | Snow albedo 0.7, no masking | 946 | 1048 | 47.5 | 108.0 |
  | Snow albedo 0.8, canopy masking | 823 | 867 | 38.1 | 77.7 |
  | Snow albedo 0.7, canopy masking (new default) | 524 | 468 | 15.1 | 28.0 |
  | Snow albedo 0.3 (dry bare ground), no masking | 37 | 33 | 0.4 | 0.4 |

  The remaining persistence is mostly north of 70° N (Known limitations).

  > no it's a small change and willl hopefully fix the drift. implement it with a TODO comment noting that it needs to be changed later to account for short vegetation and SEB consistency, and update the current plan to note that this was a follow-up change.
