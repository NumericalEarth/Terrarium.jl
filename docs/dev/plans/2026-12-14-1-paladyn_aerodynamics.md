# Prescribed and stability-dependent aerodynamic resistance following PALADYN

> Status: **in progress**. Phase 1 and Revisions 1–12 implemented (latest: Revision 9, blended ground humidity difference of `PALADYNCanopyEvapotranspiration`; Revision 10, quadratic-cutoff convergence cases marked broken; Revision 11, review comments on CLIMBER-X `f_s` and a guard on prescribed roughness lengths); Revision 12 (displacement height and virtual potential temperature in $Ri$) implemented; Revision 13 (regularized square root of `SquareRootUnstableFunction`) proposed; the non-convergence of the skin temperature solve with the quadratic cutoff is open (see Future work).

Date of initial draft: 2026-12-14

Author: Claude Opus 5.5 (claude-opus-5-5), Claude Code

Reviewer: Brian Groenke (brian.groenke@pik-potsdam.de)

Base revision: 6c8910a61983532324c5b28dfa9af762bf1bb7a0

## Originating prompt

> Draft an implementation plan for a stability-dependent aerodynamic resistance scheme in the Terrarium.jl land model, following the scheme of the PALADYN land model as implemented in CLIMBER-X. Plan only: do not implement the scheme.

The prompt supplied the following context (paraphrased):

- Terrarium uses `ConstantAerodynamics` with a constant heat exchange coefficient, so the aerodynamic resistance depends on neither stability nor roughness.
- In the user's coupled SpeedyWeather–Terrarium model, the bulk-Richardson boundary-layer diffusion of SpeedyWeather warms the lowest atmospheric level under stable conditions, and with a constant $C_h$ the land receives a large downward sensible heat flux.
  In a one-year T31 run, land-mean sensible heat drops by 4.9 W m⁻² annually and by 6.6–6.8 W m⁻² in northern winter.
  These numbers are quoted from the prompt; the run output they come from, and the coupling it used, are not referenced here and should be added by the reviewer.
- The scheme matters for the user's downscaling study because it makes land fluxes respond nonlinearly to fine-scale wind and stratification and adds roughness heterogeneity.
- Phase 1 should reproduce PALADYN as configured in CLIMBER-X (no stable-side correction); Phase 2, conditional on a test, adds a stable-side correction.

Prompts given while drafting:

> Rewrite the plan based on the published Speedy-Terrarium coupling, not OnlineDownscaling. Also add the PrescribedAerodynamicResistance type as part of this work.

Answers to the open questions of the earlier draft (numbered as in that draft):

> 1. Use the current wind floor in Terrarium's atmosphere type
> 2. Thread it
> 3. Use the existing reference height in Terrarium
> 4. Do not modify plant parameters. Ignore influence of vegetation for now.
> 5. See 4
> 6. Please clarify the question
> 7. Please clarify
> 8. Check the CLIMBER-X code, and if you can't find it, check SpeedyWeather.jl
> 9. Defer the CLIMBER-X reproduction test for now
> 10. The threshold is fine
> 11. Keep Eq. 30 for now
> 12. Create a new `AbstractSurfaceRoughness` type hierarchy with both a constant and prescribed option

In that draft, these were: (1) the wind offset in $Ri$, (2) threading `constants`, (3) the reference heights, (4) vegetation height and roughness traits in `PlantTraits`, (5) blending vegetated and bare parts, (6) the snow depth in the burial blend, (7) the paper's square-root unstable form, (8) the clamp defaults, (9) reference values for the CLIMBER-X reproduction test, (10) the Phase 2 threshold, (11) the ground–canopy resistance, and (12) prescribed roughness lengths.
Question 6 no longer applies (see the next prompt); question 7 is restated with more detail as open question 3 of the following draft.

> Do not implement PALADYN surface roughness for now, just constant and prescribed. Also, try to keep added state variables to a minimum. Recompute quantities lazily wherever possible unless there is a good reason not to.

Answers to the open questions of the following draft (numbered as in that draft):

> 1. (a) add the adiabatic correction to the coupling. Look for existing methods in SpeedyWeather to compute it and, if necessary, add a new public method in the Speedy development branch that the coupler then calls.
> 2. I honestly don't have a good intuition for this. I would suggest not adding any further clamps beyond the exissting wind floor until we see numerical evidence that suggests we need it.
> 3. Implement both, default to the PALADYN one
> 4. Just don't export `ConstantSurfaceRoughness` for now

In that draft, these were: (1) the temperature in $Ri$ for the published coupling, (2) the defaults of the resistance floor and of the input field of `PrescribedAerodynamicResistance`, (3) offering the paper's square-root unstable form (Eq. 28) alongside the CLIMBER-X linear form, and (4) the name clash of `ConstantSurfaceRoughness` with SpeedyWeather.

> Let's try to use more desciptive names based on what PALADYN and CLIMBER-X actually implement rather than just the model names. The references to the models should then be mentioned in the docstrings.

> ok... let's implement both options 1 and 3.

Options 1 and 3 were the stable-side corrections of the then conditional Phase 2: the inverse-linear factor $1/(1 + f_s Ri)$ of the CLIMBER-X code with nonzero $f_s$, and the quadratic cutoff of SpeedyWeather's `BulkRichardsonDrag` (Frierson et al., 2006).
Answers to the follow-up questions: both move into Phase 1 ("Move into Phase 1"), and the unstable and stable sides become separate components of `BulkRichardsonAerodynamics` ("Separate fields").

> I think ideally we should not handle momentum in Terrarium, unless there is a very good physical reason to. None of our processes couple with it.

Answers to the open questions of the following draft (numbered as in that draft):

> 1. Yes that is acceaptable. Defer the coupled runs for this configuration. We will need to find a reference for that parameter.
> 2. Yes

In that draft, these were: (1) whether a required `stable_factor` without default is acceptable for `InverseLinearStableFunction`, and which values of $f_s$ the coupled runs should use, and (2) whether the confirmed threshold (recovering at least half of the winter drop) should serve as the criterion for choosing a default stable correction.

## Problem description

`ConstantAerodynamics` (`src/processes/atmosphere/aerodynamics.jl:6-9`) has a single parameter `Cₕ = 1.2e-3`, returned by `drag_coefficient` regardless of location or state (`aerodynamics.jl:18`).
`aerodynamic_resistance` returns `rₐ = 1/(Cₕ Vₐ)` (`src/processes/atmosphere/prescribed_atmosphere.jl:120-126`).
The exchange is therefore as strong in a strong surface inversion as in neutral conditions, and identical over all surfaces.

When the atmosphere above a cold land surface warms, the constant coefficient converts the larger air–skin temperature difference linearly into a larger downward sensible heat flux.
A stability-dependent coefficient would reduce the exchange as the stratification becomes stable.

Two complementary ways to obtain one are planned:

- **`PrescribedAerodynamicResistance`**: the aerodynamic resistance is an input field, set by a coupler or read from data.
  In the published SpeedyWeather–Terrarium coupling, SpeedyWeather already computes a stability- and roughness-dependent land drag coefficient before the land step (see Background), so the coupler can hand the corresponding resistance to Terrarium.
  This reuses the atmosphere's surface-layer scheme without duplicating it in Terrarium, but the resistance is per grid cell, lagged by one atmospheric step with respect to the skin temperature, and not available in offline runs.
- **`BulkRichardsonAerodynamics`**: Terrarium computes the exchange coefficient itself, following the stability dependence of PALADYN (Willeit and Ganopolski, 2016), the land component of CLIMBER-X, from a neutral exchange coefficient based on roughness lengths.
  Two unstable stability functions are offered, the square-root form of the PALADYN paper (default) and the linear form of the CLIMBER-X code, and three stable ones: none (default, as in PALADYN and CLIMBER-X), an inverse-linear reduction, and SpeedyWeather's quadratic cutoff.
  The roughness lengths come from a new `AbstractSurfaceRoughness` hierarchy with constant and prescribed options; PALADYN's own roughness (from vegetation height, with snow blending) is not implemented for now.
  This works offline and at any land resolution, and responds to the skin temperature of each snow tile within the solve.
  Terrarium already follows PALADYN for evapotranspiration (`PALADYNCanopyEvapotranspiration`, `src/processes/surface/evapotranspiration/canopy_evapotranspiration.jl:24-30`), canopy interception, and vegetation dynamics, so the scheme fits the existing process family.

Note that the PALADYN paper has no stable-side factor (Eq. 28 is for unstable conditions only), and in CLIMBER-X as configured the stable-side factor is switched off (`f_Ri_stab = 0.`, `climber-x/nml/lnd_par.nml:49`).
`BulkRichardsonAerodynamics` with its defaults therefore changes the stable regime only through the neutral coefficient, not through stability, and cannot by itself be expected to remove the downward sensible heat bias.
This is why the plan also includes two stable-side corrections.
The plan makes no prediction of the sign or magnitude of the change in sensible heat flux caused by any of the configurations; the coupled comparison runs measure it (see "Coupled comparison runs").
`PrescribedAerodynamicResistance` fed with SpeedyWeather's drag includes SpeedyWeather's stable-side reduction and can be compared against in the same runs.

## Background

### The PALADYN scheme as implemented in CLIMBER-X

Source: `climber-x` at commit `8914c70`, `src/lnd/surface_par_lnd.f90`, subroutine `resist_aer` (lines 738–855).
Parameters: `nml/lnd_par.nml` lines 28–49 and 264–265, read in `src/lnd/lnd_params.f90:700-712` and `:848`.

For each surface type $n$ with a nonzero area fraction:

1. Momentum roughness of the snow-free surface: for PFTs, $z_{0m} = s_{\text{PFT}}\, h_v$ with `hveg_z0_scale` $s = (0.06, 0.06, 0.12, 0.12, 0.12)$ (lines 772–774; `lnd_par.nml:265`) and a vegetation height from the balanced LAI (`src/lnd/dyn_veg.f90:215-216`).
   For bare soil, lake, and ice, $z_{0m}$ is set at initialization: `z0m_bare = 0.01` m, `z0m_lake = 0.001` m, `z0m_ice = 0.002` m (`src/lnd/lnd_model.f90:1528-1531`; `lnd_par.nml:38-41`).
2. Snow blending (lines 775–777): $f_{\text{snow}} = h_{\text{snow}}/(h_{\text{snow}} + 10\, z_{0m})$ and $z_m = f_{\text{snow}}\, z_{0,\text{snow}} + (1 - f_{\text{snow}})\, z_{0m}$ with `z0m_snow = 0.0024` m (`lnd_params.f90:177`).
3. Heat roughness $z_h$ by option `i_z0h` (lines 782–810; default `i_z0h = 4`, `lnd_par.nml:42-46`):
   1. constant ratio $z_h = r\, z_m$ with `zm_to_zh_const = 0.1353353` $\approx e^{-2}$;
   2. $z_h = z_m \exp(-(1.29\, Re^{1/4} - 2))$, attributed in the code comment to Brutsaert (1982) and Kanda (2007) (not verified);
   3. $z_h = z_m \exp(-0.1\, \kappa \sqrt{Re})$, attributed in the code comment to Zilitinkevich (1995) (not verified);
   4. option 3 for PFTs and $z_h = z_m e^{-2}$ otherwise (bare soil, lake, ice), the latter attributed in the code comment to Yang et al. (2008) (not verified).
4. Neutral exchange coefficient (lines 779, 812–815): $C_{hn} = \kappa^2 / (\ln(z_{\text{sfl}}/z_m) \ln(z_{\text{sfl}}/z_h))$ with $\kappa = 0.4$ (`src/main/constants.f90:62`) and `z_sfl = 50.` m (`lnd_par.nml:32`, imported from `lnd_params`, `surface_par_lnd.f90:33`).
   No displacement height is used.
5. Bulk Richardson number (line 818): $Ri = g \cdot 100 \cdot (1 - T_{\text{skin}}/T_{\text{atm}}) / V_a^2$ with $g = 9.81$ m s⁻² (`constants.f90:64`).
   The height 100 m is hard-coded and differs from `z_sfl = 50` m used in $C_{hn}$.
6. Stability factor (lines 820–831), labeled "following BATS" in the code: $C_h = C_{hn} (1 - f_u Ri)$ for $Ri < 0$ and $C_h = C_{hn}/(1 + f_s Ri)$ for $Ri \ge 0$, with `f_Ri_unstab = 2.` and `f_Ri_stab = 0.` (`lnd_par.nml:48-49`); `l_neutral = F` (`lnd_par.nml:31`).
7. Aerodynamic resistance (line 833): $r_a = 1/(C_h V_a)$.
8. Ground-below-canopy resistance (lines 836–851): with the default `i_racan = 3` (`lnd_par.nml:33`) it equals the bare-soil $r_a$; options 1 and 2 use `p_cdense = 0.002`.

Items 1–3 (PALADYN's roughness) are not implemented in this plan; items 4–7 are.

Limits: `resist_aer` applies no clamp to $Ri$, $C_h$, or $r_a$ (lines 738–855).
The wind it receives is bounded from below in the atmosphere model: the land surface wind is $\sqrt{u_s^2 + v_s^2 + w_{\text{syn}}^2} + c\, z_s$ with the synoptic component $w_{\text{syn}}$ floored at `synsurmin = 1` m/s and `c_wind_ele = 0` (`src/atm/synop.f90:232-236`; `nml/atm_par.nml:154-155`), so $V_a \ge 1$ m/s over land.
The separate `windmin = 5` m/s applies over the ocean only (`synop.f90:237-239`; `atm_par.nml:153`).
The land model receives this wind unchanged (`src/main/coupler.f90:691`, `:1359`; `lnd_model.f90:475-476`).

In CLIMBER-X, `T_atm` and the wind are the 2 m air temperature and the surface wind of the statistical-dynamical atmosphere (`coupler.f90:1357-1359`).
`resist_aer` is called before the energy balance of the time step (`lnd_model.f90:475` versus `ebal_veg` at `:534`), so $Ri$ uses the skin temperature of the previous time step (lagged).

### The PALADYN paper

Willeit and Ganopolski (2016), Sect. 3.3, Eqs. (21)–(30) (text extracted from the GMD PDF; `willeitPALADYNV10Comprehensive2016` is already in `docs/src/references.bib:476`).
Differences from the CLIMBER-X code that concern the parts implemented here:

| Item | Paper | CLIMBER-X code |
| --- | --- | --- |
| Heat roughness | $\ln(z_m/z_h) = 2$ (Eq. 26), citing Garratt (1994) and Milly and Shmakin (2002) | default option 4 (see above) |
| Richardson number | $Ri = g z_{\text{ref}} (1 - T_*/T_a)/(V_a^2 + 1)$ (Eq. 27), citing Dickinson et al. (1986) | hard-coded 100 m, no $+1$ |
| Stability factor | unstable only: $C_D = C_{DN}(1 + 24.5 \sqrt{-C_{DN} Ri})$ (Eq. 28), "following BATS (Dickinson et al., 1986)" | linear $1 - f_u Ri$; stable branch present but off |
| Bare soil and ice $z_0$ | 0.005 m and 0.01 m (Table 2) | 0.01 m and 0.002 m |

The paper notes that the stability dependence is based on daily mean temperatures because PALADYN uses a daily time step.
The attribution of the linear form to BATS appears only in a code comment and needs verification; the paper attributes the square-root form of Eq. (28) to BATS.
Eq. (28) is written for the drag coefficient $C_D$; the plan applies it to the heat exchange coefficient, as CLIMBER-X applies its stability factor to $C_h$; whether the paper uses the same coefficient for heat needs verification.
This plan follows the CLIMBER-X code, except that the default unstable stability function is the paper's Eq. (28) (see Originating prompt, answer 3 of the second list).

### Terrarium at the base revision

Aerodynamics:

- `AbstractAerodynamics{NF}` is a type parameter of `AbstractAtmosphere` (`src/processes/atmosphere/abstract_types.jl:41`, `:58`), held by `PrescribedAtmosphere.aerodynamics` (`prescribed_atmosphere.jl:74-75`, default `ConstantAerodynamics(NF)` at `:89`), whose variables are included in those of the atmosphere (`:106`).
- Atmospheric inputs are declared in `variables(atmos::PrescribedAtmosphere)` (`prescribed_atmosphere.jl:99-110`), e.g. `input(:air_temperature, Atmosphere(XY()), ...)` at `:100`.
- `PrescribedAtmosphere.altitude` ("Surface-relative altitude in meters at which the atmospheric forcings are assumed to be applied", default 10 m, `prescribed_atmosphere.jl:56-57`, `:83`) is not used anywhere else in `src/` or `ext/`.
- `windspeed` floors the wind at `min_windspeed`, default 0.01 m/s (`prescribed_atmosphere.jl:84`, `:178`, `:192`).
- `drag_coefficient(i, j, grid, fields, aero)` and `aerodynamic_resistance(i, j, grid, fields, atmos)` take neither the physical constants nor the surface tile.
  `drag_coefficient` is called only by `aerodynamic_resistance` (`prescribed_atmosphere.jl:121`).
- Include order in `src/processes/processes.jl`: `surface/abstract_types.jl` (line 18) before `atmosphere/aerodynamics.jl` (line 35) before `atmosphere/prescribed_atmosphere.jl` (line 39).

Callers of `aerodynamic_resistance(i, j, grid, fields, atmos)`:

- sensible heat flux, `src/processes/surface/turbulent_fluxes.jl:156`, evaluated inside the skin temperature solve;
- latent heat flux without a surface hydrology, `turbulent_fluxes.jl:194`;
- bare-ground evaporation conductance, `src/processes/surface/evapotranspiration/bare_ground_evaporation.jl:145`;
- canopy evapotranspiration conductances, `canopy_evapotranspiration.jl:226`;
- sublimation conductance $1/r_a$ of the snow-covered tile, `src/processes/surface/evapotranspiration/evapotranspiration_base.jl:123-127`;
- the test `test/surface/surface_tiles.jl:226`.

The canopy scheme also has its own ground–canopy resistance, a separate method `aerodynamic_resistance(i, j, grid, fields, atmos, evapotranspiration, vegetation)` with $r_{a,\text{can}} = (1 - e^{-\mathrm{LAI} - \mathrm{SAI}})/(C_{\text{can}} V_a)$ and `C_can = 0.006` (`canopy_evapotranspiration.jl:331-345`, `:34`, called at `:227`), i.e. the paper's Eq. (30) rather than the CLIMBER-X default `i_racan = 3`.
It does not call `drag_coefficient`, and it is kept unchanged (see Originating prompt, answer 11 of the first list).

Evaluation order and the skin temperature solve:

- `LandModel.compute_auxiliary!` runs the atmosphere, soil, snow, vegetation, surface hydrology, and then the surface energy balance auxiliaries (`src/models/coupled/land_model.jl:140-148`); the skin temperature solve follows in `compute_boundary_conditions!` (`land_model.jl:151-154`).
- The evapotranspiration conductances, which contain $r_a$, are computed in the surface hydrology step, before the solve, and are held fixed during it (`evapotranspiration_base.jl:1-16`, `:25`, `:34-40`; `canopy_evapotranspiration.jl:88-93`, `:204-236`; `bare_ground_evaporation.jl:61`).
  With snow, the snow-free tile conductances are computed from a tile launch (`canopy_evapotranspiration.jl:159-171`) and the snow-covered tile stores `sublimation_conductance` (`evapotranspiration_base.jl:135-137`, `:223`).
- The skin temperature is the root of `Tₛ_prev − Tₛ_implicit` (`src/processes/surface/skin_temperature.jl:249-266`), solved per tile by `solve!` with the default `RootSolver(NF; max_iterations = 10)` (`skin_temperature.jl:86-89`, `:301-318`, `:336-359`).
- The candidate skin temperature is written into the target field (`out.skin_temperature`) before each residual evaluation (`src/solvers/root_solvers.jl:87-91`, `:114-118`), and the flux kernel functions read it back through `fields.skin_temperature` (e.g. `turbulent_fluxes.jl:157`), because tile `fields` and `out` hold the same `Field` objects (`src/processes/surface/surface_energy_balance.jl:163-168`).
- Without an analytical derivative, the Newton derivative is a forward finite difference of the residual (`root_solvers.jl:102-128`).
  Any dependence of the fluxes on `fields.skin_temperature`, including a stability-dependent $C_h$, is therefore included in the Newton derivative without further code.

Snow surface tiles:

- With a snow component, `variables(seb, snow)` replicates all auxiliary variables of the surface energy balance in the namespaces `snow_free` and `snow`, while input variables stay at the root and are shared (`surface_energy_balance.jl:120-133`).
- `get_fields(state, tile, ...)` shadows root fields with the auxiliary fields of the tile namespace, so unchanged kernel functions read tile values, including `skin_temperature`, by name (`surface_energy_balance.jl:163-168`).

Constants and conventions:

- $g = 9.80665$ m s⁻², $\kappa = 0.4$ (`src/processes/constants.jl:116-125`), and $c_p = 1004.5$ J kg⁻¹ K⁻¹ for dry air (`constants.jl:20`) are in the physical constants.
- Temperatures are in °C in fields; `celsius_to_kelvin` converts.
- `@parameterized` parameters with bounds `Positive`, `Nonnegative`, `UnitInterval` (`src/Terrarium.jl:56`, `:75`).

### The published SpeedyWeather–Terrarium coupling

Source: SpeedyWeather.jl at `0728c1d07` (`upstream/main`); paths below are relative to the `SpeedyWeather/` package directory.
The latest release, v0.25.0, has the same coupling behavior in the places cited here; the stability cutoff parameter of `BulkRichardsonDrag` is named `critical_Richardson` there and `Richardson_cutoff` on `main`.
SpeedyWeather declares `Terrarium = "0.2"` as a weak dependency (`Project.toml:44`, `:61`, `:102`).

Coupling extension `SpeedyWeatherTerrariumExt` (`ext/SpeedyWeatherTerrariumExt/coupling.jl`):

- SpeedyWeather and Terrarium share one ring grid; data are moved between the full grid and Terrarium's land points with `RingGrids.copy_unmasked!` and `mask_indices`.
- Forcing, every atmospheric step (`coupling.jl:493-519`):
  - `air_temperature` is the temperature of the lowest full model level, converted to °C, *not* lowered to the surface (`:497`, `:508`, `:512`);
  - `windspeed` is SpeedyWeather's `surface_wind_speed` (`:500`, `:517`), the slowed-down lowest-level wind plus sub-grid gusts (`src/parameterizations/surface_fluxes/surface_condition.jl:88-91`);
  - surface pressure, lowest-level humidity, precipitation, and downward radiation (`:498-504`, `:513-519`).
- Terrarium is advanced over the atmospheric step in equal sub-steps no longer than `TerrariumLand.Δt` (`:299-303`, `:294-295`); the default `Δt = nothing` takes a single Terrarium step of the atmospheric step length (`:277-278`, `:326`).
- Back to SpeedyWeather (`:535-555`): the grid-cell skin temperature into the uppermost `soil_temperature` layer (`:535-537`), soil moisture, the snow water equivalent into `snow_depth` (`:549-551`), the albedo, and the sensible heat and humidity fluxes when SpeedyWeather declares them as prognostic land variables (`:542-548`).
- The fluxes are declared by `PrescribedLandHeatFlux` and `PrescribedLandHumidityFlux` (`src/parameterizations/surface_fluxes/heat.jl:251-270`), which SpeedyWeather's own Terrarium tests configure (`test/parameterizations/terrarium_coupling.jl:36-37`).
  Without them, SpeedyWeather computes the land sensible heat flux itself with `SurfaceLandHeatFlux` from its own drag, its `surface_air_temperature`, and the mirrored skin temperature (`heat.jl:152-191`), and Terrarium's fluxes do not reach the atmosphere.

SpeedyWeather surface layer:

- Each atmospheric step runs `parameterization_tendencies!` before `land_timestep!` (`src/time_stepping/time_integration.jl:120`, `:123`), so SpeedyWeather's land drag of the current step exists when Terrarium runs.
  It is computed from the skin temperature that Terrarium returned at the end of the previous step.
- The default boundary layer uses `BulkRichardsonDrag` and `LearnedSurfaceRoughness` (`src/parameterizations/surface_fluxes/boundary_layer.jl:26-33`).
- `BulkRichardsonDrag` (Frierson, 2006) stores land and ocean coefficients separately; the land heat coefficient is `vars.parameterizations.land.boundary_layer_drag_heat` (`drag.jl:8-10`, `:130-134`).
  It computes neutral coefficients $\kappa^2/(\ln(z/z_{0M}) \ln(z/z_{0X}))$ at the height $z$ of the lowest layer, from geopotential minus orography per cell (`drag.jl:91`, `:106-108`, `:161-167`), the bulk Richardson number from virtual dry static energy between the lowest layer and the surface (`drag.jl:176-206`), and the stability factor $(1 - \mathrm{clamp}(Ri, 0, Ri_{\text{cutoff}})/Ri_{\text{cutoff}})^2$ with $Ri_{\text{cutoff}} = 10$, no unstable enhancement, and a floor `drag_min = 1e-5` (`drag.jl:54-63`, `:119-134`).
  It applies no other clamp to $Ri$ and no wind floor in the bulk Richardson number of the drag (`drag.jl:185`, `:204-205`).
- `LearnedLandRoughness` reads vegetation cover and LAI only if such fields exist (`src/parameterizations/surface_fluxes/surface_roughness.jl:265-269`).
  The coupling extension declares none, so they default to zero; its snow-depth predictor receives the snow water equivalent (see above).
- SpeedyWeather also exports its own `ConstantSurfaceRoughness` (`surface_roughness.jl:23-27`) and has an unexported `AbstractSurfaceRoughness` (`:1`).
- `SurfaceCondition` lowers the lowest-level temperature to the surface along a dry adiabat, $T \sigma^{-\kappa}$ with $\sigma$ of the lowest model level, and stores it as `vars.parameterizations.surface_air_temperature` (K) for SpeedyWeather's own surface fluxes (`surface_condition.jl:56-70`).
  It runs as part of the boundary layer in `parameterization_tendencies!`, i.e. before `land_timestep!`.
  The stored value lowers the dry temperature $T$; the virtual temperature is lowered separately for the air density (`:66-71`).
- `BulkRichardsonDiffusion` uses the long-tail Louis et al. (1982) functions for the local gradient Richardson number between layers in the interior diffusivity, $f_h = 1/(1 + 15 Ri \sqrt{1 + 5 Ri})$ (`vertical_diffusion.jl:228-231`, `:427-436`), not for the surface drag; for the surface layer it uses the Frierson (2006) stable correction $(1 - r)/(1 - r + r \ln(z/z_0))$, $r = Ri/Ri_{\text{cutoff}}$ (`vertical_diffusion.jl:282-298`, `:418-421`).
  It floors the wind in the bulk Richardson number at 1 m/s, citing Holtslag and Boville (1993) (`vertical_diffusion.jl:415-416`).

Consequences for this plan:

- The temperature difference that Terrarium sees in the published coupling, $T_a - T_s$, is between the in-situ temperature of the lowest level and the skin.
  A bulk Richardson number needs the potential temperature difference; for a forcing level at height $z$ the two differ by about $g z / c_p$ (about 9.8 K per km, dry adiabatic; from the constants above).
  SpeedyWeather's own surface fluxes use the temperature lowered to the surface, which SpeedyWeather already computes and stores as `surface_air_temperature` before the land step.
  The coupling extension can therefore pass that value instead, without a new SpeedyWeather method (section 6).
- The gusts in `surface_wind_speed` keep the wind seen by Terrarium above the gust speed (default `BeljaarsWindGust`; `ConstantWindGust` defaults to 0.5 m/s, `surface_condition.jl:25`, `:248-249`), which bounds $Ri$ at low mean wind in the coupled setup; offline forcing has no floor beyond `min_windspeed`.

## Summary of changes

### Design overview

All new quantities are computed lazily inside the existing kernel-function call chain of `aerodynamic_resistance`; the only new state variables are input fields of the prescribed options:

- **`PrescribedAerodynamicResistance <: AbstractAerodynamics`** (atmosphere): $r_a$ is read from an input field.
- **`BulkRichardsonAerodynamics <: AbstractAerodynamics`** (atmosphere): evaluates, inline in `drag_coefficient`, the neutral exchange coefficient $C_{hn}$ from the roughness lengths of its `surface_roughness` component, the bulk Richardson number from `fields.skin_temperature`, and $C_h = C_{hn}\, F(Ri)$ with $F$ from its `stability_function` component (by default a `PiecewiseStabilityFunction` with an `unstable` and a `stable` branch).
- **`AbstractSurfaceRoughness`** (surface), with:
  - `ConstantSurfaceRoughness`: constant momentum and heat roughness lengths;
  - `PrescribedSurfaceRoughness`: momentum and heat roughness lengths as input fields.

Why lazily, and why the roughness is a component of the aerodynamics type:

- Every quantity is a closed-form function of parameters, inputs, and the skin temperature: $C_{hn}$ costs two logarithms, $Ri$ a few arithmetic operations.
  Storing them would add per-tile auxiliary variables, launches, and aggregation in the surface energy balance for no reuse that recomputation cannot provide.
- `aerodynamic_resistance` is called with the atmosphere only; with the roughness held by `BulkRichardsonAerodynamics`, `drag_coefficient` reaches it without new arguments at the call sites, and the roughness inputs are declared through `variables(atmos.aerodynamics)` (`prescribed_atmosphere.jl:106`).
- Stability depends on the skin temperature of the tile, which kernel functions already read by name from tile-shadowed `fields`, so an inline evaluation is automatically per tile and, inside the solve, at the candidate skin temperature.
- Existing call sites of `aerodynamic_resistance` keep working without knowing the tile or the aerodynamics type.

There are no changes to `SurfaceEnergyBalance`, `LandModel`, or `SurfaceEnergyModel` beyond the `constants` argument at the call sites.

### 1. Dispatch on the aerodynamics type and the `constants` argument

`aerodynamic_resistance(i, j, grid, fields, atmos::PrescribedAtmosphere)` currently computes $1/(C_h V_a)$ itself (`prescribed_atmosphere.jl:120-126`).
To let an aerodynamics type supply $r_a$ directly, it delegates to a new kernel function on the aerodynamics type:

- `aerodynamic_resistance(i, j, grid, fields, constants, atmos::PrescribedAtmosphere)` calls `compute_aerodynamic_resistance(i, j, grid, fields, atmos.aerodynamics, constants, atmos)`;
- the generic method `compute_aerodynamic_resistance(i, j, grid, fields, aero::AbstractAerodynamics, constants, atmos)` returns $1/(C_h V_a)$ with $C_h$ from `drag_coefficient(i, j, grid, fields, aero, constants, atmos)`, which keeps the current behavior for `ConstantAerodynamics` and is used by `BulkRichardsonAerodynamics`;
- `PrescribedAerodynamicResistance` overrides `compute_aerodynamic_resistance` (section 2).

A distinct name is used for the inner function because a seven-argument `aerodynamic_resistance` already exists for the ground–canopy resistance (`canopy_evapotranspiration.jl:331`).

Signature change: `drag_coefficient` and `aerodynamic_resistance` gain the argument `constants::PhysicalConstants` (for $g$, $\kappa$, and the Kelvin conversion) so that the constants are not duplicated in the scheme (see Originating prompt, answer 2 of the first list); following the standard argument order, `constants` precedes `atmos` (Revision 3).
`ConstantAerodynamics` and `PrescribedAerodynamicResistance` ignore it.
`constants` is in scope at four of the five call sites listed in the background: `turbulent_fluxes.jl:156` and `:194`, `bare_ground_evaporation.jl:145`, and `canopy_evapotranspiration.jl:226`.
The fifth, `compute_sublimation_conductance` (`evapotranspiration_base.jl:123`), does not take `constants`, and neither do two of its callers, `compute_sublimation_conductance!` (`:135-136`) and `sublimation_conductance(..., ::Nothing, atmos)` (`:148`).
The argument is added to these three functions and to the sibling method `sublimation_conductance(..., ::AbstractSurfaceHydrology, atmos)` (`:147`) for a uniform signature.
Their callers, `compute_sublimation_kernel!` (`:218-224`) and the snow-covered `compute_latent_heat_flux` (`turbulent_fluxes.jl:222-238`), have `constants` in scope.
Other places that use the 5-argument signature and change with it:

- the direct call in `test/surface/surface_tiles.jl:226`;
- the signature lines in the docstrings of `drag_coefficient` (`aerodynamics.jl:14`) and `aerodynamic_resistance` (`prescribed_atmosphere.jl:116`).

The ground–canopy overload keeps its signature; `docs/src/extending/core_interfaces.md:16` refers to this overload and is unchanged.

A new accessor `reference_height(atmos::PrescribedAtmosphere)` returns `atmos.altitude`.

### 2. `PrescribedAerodynamicResistance`

New type in `src/processes/atmosphere/aerodynamics.jl`, without parameters.

Variables: `input(:aerodynamic_resistance, Atmosphere(XY()), default = NF(1 / (1.2e-3 * 0.1)), units = u"s/m", desc = "Aerodynamic resistance to heat and vapor transfer")`, declared like the other atmospheric inputs (`prescribed_atmosphere.jl:99-110`).
The default, about 8333 s/m, is the resistance of `ConstantAerodynamics` with its default $C_h = 1.2 \times 10^{-3}$ at the default `windspeed` input of 0.1 m/s (`prescribed_atmosphere.jl:170`), so that both types give the same fluxes with default inputs.
It is a consistency choice, not a physically motivated value.

Kernel functions:

- `compute_aerodynamic_resistance(i, j, grid, fields, aero::PrescribedAerodynamicResistance, constants, atmos)` returns $r_a$ read from `fields.aerodynamic_resistance` (3D indexing, per `AGENTS.md`).
  There is no floor (see Originating prompt, answer 2 of the second list): a zero input gives infinite fluxes, so a coupler must fill every land point.
  Local variables are named `rₐ`, not `aerodynamic_resistance`, to avoid shadowing the function.
- `drag_coefficient(i, j, grid, fields, aero::PrescribedAerodynamicResistance, constants, atmos)` returns the implied $C_h = 1/(r_a V_a)$, so that `drag_coefficient` is defined for all aerodynamics types.

Behavior:

- $r_a$ is the same for both snow tiles and does not depend on the skin temperature within the solve; any stability dependence is that of whoever sets the input.
- All users of `aerodynamic_resistance` (sensible heat, the evapotranspiration and sublimation conductances, and the latent heat flux without surface hydrology) use the prescribed value; the ground–canopy resistance does not (it does not call `aerodynamic_resistance` on the atmosphere).
- The input field is differentiable like other inputs; no new AD considerations.

Use in the published coupling: the extension sets the input from SpeedyWeather's land drag (section 6).

### 3. Surface roughness: `AbstractSurfaceRoughness`

`AbstractSurfaceRoughness{NF}` in `src/processes/surface/abstract_types.jl`; `ConstantSurfaceRoughness` and `PrescribedSurfaceRoughness` in a new `src/processes/surface/surface_roughness.jl`, included in `src/processes/processes.jl` before `atmosphere/aerodynamics.jl` so that `BulkRichardsonAerodynamics` can default to `ConstantSurfaceRoughness` (see Originating prompt, answers 4 and 12 of the first list, and the prompt after it).

- `ConstantSurfaceRoughness`: parameters `momentum_roughness_length` $z_{0m}$ (m, default 0.01, CLIMBER-X `z0m_bare`, `lnd_par.nml:38`) and `heat_roughness_length` $z_{0h}$ (m, default $0.01\, e^{-2} \approx 1.353 \times 10^{-3}$, from CLIMBER-X's ratio for non-vegetated surfaces, `surface_par_lnd.f90:806-808`), both `Positive`; no variables.
- `PrescribedSurfaceRoughness`: no parameters; `variables` declares `input(:momentum_roughness_length, ...)` and `input(:heat_roughness_length, ...)` (m), with the `ConstantSurfaceRoughness` defaults, e.g. for a fine-scale roughness map or SpeedyWeather's land roughness.

Kernel functions:

- `momentum_roughness_length(i, j, grid, fields, roughness)` and `heat_roughness_length(i, j, grid, fields, roughness)` return the parameter or the input value.
- `compute_neutral_exchange_coefficient(i, j, grid, fields, roughness, constants, z_ref)` returns $C_{hn} = \kappa^2 / (\ln(z_M/z_{0m}) \ln(z_H/z_{0h}))$ with $z_X = \max(z_{\text{ref}}, 10\, z_{0X})$, the cap of SpeedyWeather's `neutral_transfer_coefficient` (`drag.jl:161-167`), so the logarithms stay positive.

The roughness is the same for both snow tiles and does not depend on snow or vegetation (see Known limitations).

### 4. `BulkRichardsonAerodynamics`

New type in `src/processes/atmosphere/aerodynamics.jl`, named for its method, a bulk-Richardson-number stability correction of a log-law neutral exchange coefficient, by analogy with SpeedyWeather's `BulkRichardsonDrag`; its docstring cites PALADYN (Willeit and Ganopolski, 2016) and CLIMBER-X (Willeit et al., 2022) as the models whose scheme it follows (see Documentation changes):

| Field | Default |
| --- | --- |
| `surface_roughness::AbstractSurfaceRoughness` | `ConstantSurfaceRoughness(NF)` |
| `stability_function::AbstractStabilityFunction` | `PiecewiseStabilityFunction(NF)` |

`variables(aero::BulkRichardsonAerodynamics)` returns `variables(aero.surface_roughness)`.

Stability functions (see Originating prompt, answer 3 of the second list; Revision 1): `BulkRichardsonAerodynamics` has a single `stability_function` component.
The only stability function type for now is `PiecewiseStabilityFunction`, with an `unstable` and a `stable` branch, so that any unstable form can be paired with any stable form; a scheme whose two sides are not independent (e.g. Monin–Obukhov, Future work) can later be added as another subtype of `AbstractStabilityFunction`.
New abstract types `AbstractStabilityFunction{NF}`, `AbstractUnstableFunction{NF}`, and `AbstractStableFunction{NF}` in `src/processes/atmosphere/abstract_types.jl`; concrete types in `aerodynamics.jl`.
The names describe the functional form; the docstrings name the models that use them:

| Type | Field or parameter | Symbol | Default | Source | Bounds |
| --- | --- | --- | --- | --- | --- |
| `PiecewiseStabilityFunction` (default) | `unstable::AbstractUnstableFunction` | | `SquareRootUnstableFunction(NF)` | | |
| | `stable::AbstractStableFunction` | | `NoStableCorrection(NF)` | | |
| `SquareRootUnstableFunction` (default) | `unstable_coefficient` | $b$ | 24.5 | PALADYN paper Eq. (28) | `Nonnegative` |
| `LinearUnstableFunction` | `unstable_factor` | $f_u$ | 20 | CLIMBER-X `lnd_par.nml:48` ($f_u = 2$ at 100 m), rescaled to 10 m (Revision 2) | `Nonnegative` |
| `NoStableCorrection` (default) | | | | PALADYN paper; CLIMBER-X with `f_Ri_stab = 0` | |
| `InverseLinearStableFunction` | `stable_factor` | $f_s$ | none (required keyword) | form of CLIMBER-X `surface_par_lnd.f90:827-828` | `Positive` |
| `QuadraticCutoffStableFunction` | `critical_richardson_number` | $Ri_c$ | 10 | SpeedyWeather `BulkRichardsonDrag` (`drag.jl:58-59`) | `Positive` |

```math
F_u^{\text{sqrt}}(x, C_{hn}) = 1 + b \sqrt{-C_{hn}\, x}, \qquad
F_u^{\text{lin}}(x) = 1 - f_u\, x, \qquad (x = \min(Ri, 0))
```
```math
F_s^{\text{none}} = 1, \qquad
F_s^{\text{inv}}(y) = \frac{1}{1 + f_s\, y}, \qquad
F_s^{\text{quad}}(y) = \left(1 - \frac{\min(y, Ri_c)}{Ri_c}\right)^2, \qquad (y = \max(Ri, 0))
```
```math
F(Ri, C_{hn}) = F_u(\min(Ri, 0), C_{hn})\; F_s(\max(Ri, 0)).
```

- `SquareRootUnstableFunction`: the square-root unstable enhancement of the PALADYN paper, Eq. (28), which the paper attributes to BATS (Dickinson et al., 1986).
- `LinearUnstableFunction`: the linear unstable enhancement of the CLIMBER-X code (`surface_par_lnd.f90:824-826`, stable branch at `:827-828`), labeled "following BATS" in a code comment (not verified).
- `NoStableCorrection`: $F_s = 1$, as in the PALADYN paper (no stable branch) and in CLIMBER-X as configured.
- `InverseLinearStableFunction` (option 1 of the earlier draft): the stable branch of the CLIMBER-X code with a nonzero $f_s$.
  No source read for this plan gives a value for $f_s$ (CLIMBER-X ships with 0), so the constructor has no default and the user must choose one; a literature reference for $f_s$ is future work.
  For large $Ri$ the sensible heat flux saturates at $\rho c_p C_{hn} T_a V_a^3/(f_s g z_{\text{ref}})$ instead of decreasing, so the residual of the skin temperature solve stays monotone.
- `QuadraticCutoffStableFunction` (option 3 of the earlier draft): the stable factor of SpeedyWeather's `BulkRichardsonDrag`, which follows Frierson et al. (2006), so that land heat exchange and SpeedyWeather's surface drag weaken with the same functional form.
  $F_s = 0$ for $Ri \ge Ri_c$: then $C_h = 0$, $r_a$ is infinite, and the turbulent fluxes vanish.
  SpeedyWeather adds a floor `drag_min = 1e-5` (`drag.jl:61-62`); per the decision to add clamps only on numerical evidence (see Originating prompt, answer 2 of the second list), no floor is added unless the tests show NaNs or solver failures (section 5 and Testing).
  Beyond some inversion strength the downward flux decreases with increasing $T_a - T_s$, so the residual can have several roots (section 5).
- $f_s$ and $Ri_c$ act on $Ri$, which is proportional to $z_{\text{ref}}$: a value chosen at one reference height is not transferable to another, and SpeedyWeather's $Ri_c = 10$ refers to its own $Ri$ at the height of the lowest model level with virtual temperatures.

Example: for $Ri = -1$ and $C_{hn} = 3 \times 10^{-3}$, $F_u$ is about 2.3 (square root) and 3 (linear with CLIMBER-X's $f_u = 2$); for $Ri = -10$, about 5.2 and 21. With the default $f_u = 20$, the linear values are 21 and 201.

Defaults and the reference height (Revision 2): since $Ri \propto z_{\text{ref}}$, the linear form depends only on $f_u z_{\text{ref}}$. CLIMBER-X uses $f_u = 2$ (`lnd_par.nml:48`) with 100 m hard-coded in $Ri$ (`surface_par_lnd.f90:818`), i.e. $f_u z_{\text{ref}} = 200$ m, so the default is $f_u = 20$ for the default `altitude` of 10 m (`prescribed_atmosphere.jl:83`); for another reference height the equivalent value is $(200\ \text{m})/z_{\text{ref}}$. The defaults $b = 24.5$ and $Ri_c = 10$ are not rescaled: the reference height of the paper's Eq. (27) was not identified, and SpeedyWeather's $Ri_c$ refers to the height of its lowest model level, which varies between grid cells. The docstrings document this.

Kernel functions (all branch-free, `@inline`, `NF`-generic):

```math
Ri = \frac{g\, z_{\text{ref}}\, (T_a - T_s)}{T_a^{K}\, V_a^2}, \qquad
C_h = C_{hn}\, F(Ri, C_{hn}), \qquad
r_a = \frac{1}{C_h V_a}.
```

- $z_{\text{ref}}$ is `reference_height(atmos)`, i.e. `PrescribedAtmosphere.altitude` (default 10 m), used in both $Ri$ and $C_{hn}$ (see Originating prompt, answer 3 of the first list).
  CLIMBER-X uses 100 m in $Ri$ and 50 m in $C_{hn}$ instead; with the default 10 m, $Ri$ is a tenth of the CLIMBER-X value for the same temperature difference and wind.
- $V_a$ is `windspeed(i, j, grid, fields, atmos)`, floored at `min_windspeed` (see Originating prompt, answer 1 of the first list); there is no separate wind offset.
- $T_a - T_s$ is formed in °C and $T_a^K$ is the air temperature in Kelvin, which is algebraically the CLIMBER-X form $(1 - T_s/T_a)$.
  $T_s$ is `fields.skin_temperature`; $T_a$ is the `air_temperature` input as provided, which in the published coupling becomes the surface-lowered temperature (section 6).
- There are no clamps on $Ri$, $C_h$, or $r_a$ beyond the existing wind floor, as in CLIMBER-X (see Background; Originating prompt, answer 8 of the first list and answer 2 of the second list); clamps are added only if the tests or runs show they are needed.
- `compute_bulk_richardson_number(i, j, grid, fields, aero, constants, atmos)`; `stability_factor(stability_function::PiecewiseStabilityFunction, Ri, C_hn)`, which returns $F_u(\min(Ri, 0), C_{hn})\, F_s(\max(Ri, 0))$ from `unstable_factor(stability_function.unstable, x, C_hn)` and `stable_factor(stability_function.stable, y)`; and `drag_coefficient(i, j, grid, fields, aero::BulkRichardsonAerodynamics, constants, atmos)`, which calls `compute_neutral_exchange_coefficient` on `aero.surface_roughness` and `stability_factor` on `aero.stability_function`.
- Evaluating each side at $\min(Ri, 0)$ or $\max(Ri, 0)$ keeps the product branch-free, gives $F_u = 1$ on the stable side and $F_s = 1$ on the unstable side, and avoids evaluating $1/(1 + f_s y)$ at negative $y$, where it could be infinite and give NaN adjoints under Enzyme or Reactant even if not selected.
- `SquareRootUnstableFunction`: the derivative of $\sqrt{x}$ is infinite at $x = 0$, i.e. for all $Ri \ge 0$, which gives NaN adjoints ($\infty \cdot 0$) even though the value is 0.
  The square root is therefore evaluated as `ifelse(x > 0, sqrt(ifelse(x > 0, x, one(x))), zero(x))`, the pattern SpeedyWeather uses for the same problem (`safe_wind_speed`, `src/parameterizations/surface_fluxes/surface_roughness.jl:527-537`).
- Positivity and finiteness: $F_u \ge 1$ for both unstable forms; $0 < F_s \le 1$ for `InverseLinearStableFunction` and $0 \le F_s \le 1$ for `QuadraticCutoffStableFunction`.
  $Ri$ is finite because `windspeed` is floored at `min_windspeed > 0`; $r_a$ is finite except with `QuadraticCutoffStableFunction` for $Ri \ge Ri_c$ (see above).
  The bound is loose at Terrarium's default floor: for $|T_a - T_s| = 60$ K, $T_a = 273.15$ K, $z_{\text{ref}} = 10$ m, and the default roughness ($C_{hn} \approx 2.6 \times 10^{-3}$), $|Ri|$ is about 2.2 × 10⁵ at $V_a = 0.01$ m/s and about 22 at 1 m/s.
  On the unstable side this gives $F_u$ of about 580 and 6.8 with the square-root form, and about 4.3 × 10⁶ and 430 with the linear form ($f_u = 20$).
  CLIMBER-X's land wind does not go below 1 m/s (see Background); in the published coupling, the gusts bound the wind from below; offline, `min_windspeed` can be raised if needed.

No diagnostic variables are added: $Ri$ and $C_h$ can be recomputed from the state with the kernel functions above when needed.

### 5. Coupling to the skin temperature

**Decision for `BulkRichardsonAerodynamics`: implicit in the sensible heat flux, lagged in the vapor conductances.**

- `drag_coefficient` for `BulkRichardsonAerodynamics` reads `fields.skin_temperature`.
  Inside the solve this is the candidate skin temperature of the tile (`root_solvers.jl:87-91`), so $H(T_s)$ includes $C_h(Ri(T_s))$, and the finite-difference Newton derivative (`root_solvers.jl:120-125`) includes $\partial C_h/\partial T_s$ without an analytical derivative.
- The evapotranspiration and sublimation conductances are evaluated before the solve, at the stored skin temperature of the tile from the previous step, and stay fixed during the solve, as all conductances already do (`evapotranspiration_base.jl:34-40`).

Reasons:

- No changes to the solver, the residual, or the callers beyond the `constants` argument.
- The sensible heat flux, which carries the stable-regime problem, is consistent with the solved skin temperature within the step, which avoids the step-to-step flip-flop of explicitly lagged stability under strong forcing; CLIMBER-X lags both, but with a daily step and daily mean forcing.
- Making the vapor conductances implicit too would require recomputing them inside the residual (stomatal and canopy terms included), which is a larger restructuring of the evapotranspiration interface.

Costs and risks:

- Within a step, $H$ uses $C_h(T_s^{n+1})$ while $LE$ uses $C_h(T_s^{n})$; the difference shrinks with the time step.
  In the published coupling with the default `Δt = nothing`, the land step is the atmospheric step.
- The residual is still monotone in $T_s$ with `NoStableCorrection` and with `InverseLinearStableFunction` (whose downward flux saturates but does not decrease, section 4): on the unstable side, $H \propto (T_s - T_a)\, F$ gains a term growing with $(T_s - T_a)^{3/2}$ (square root) or $(T_s - T_a)^2$ (linear).
  Its slope changes at $Ri = 0$ (a kink for the linear forms; a continuous slope with an infinite second derivative for the square-root form), and the default solver has only 10 iterations (`skin_temperature.jl:88`) and returns the last iterate without failing.
- With `QuadraticCutoffStableFunction`, the downward flux decreases with increasing $T_a - T_s$ beyond some inversion strength and vanishes for $Ri \ge Ri_c$, so the residual can have several roots, and the solver may converge to a different one from step to step.
  The convergence tests below are run for all three stable options.
  Without a clamp on $Ri$, the unstable term can be large at low wind (section 4), which steepens the residual.
- Lazy evaluation recomputes $C_{hn}$ and $Ri$ in every residual evaluation of the solve (two logarithms and a few arithmetic operations each time).
- The fully lagged alternative (compute $C_h$ once per step at the stored skin temperature) is kept in reserve if the tests below show convergence problems; it would need one stored per-tile coefficient, which is the only state variable this design could require.

With `PrescribedAerodynamicResistance`, $r_a$ is constant in the solve and the residual is unchanged from `ConstantAerodynamics`.

What to test (offline single column and the existing tile tests):

- solve convergence: final residual and iteration count at the coupled time step across diurnal cycles with strong daytime heating and nighttime inversions, compared with `ConstantAerodynamics`, at the default `min_windspeed` and at low winds;
- absence of 2Δt oscillations in $Ri$ sign, $T_s$, and $H$;
- the magnitude of the $H$/$LE$ inconsistency: $C_h$ at the solved $T_s$ versus the $C_h$ used in the conductances;
- energy closure of the tile aggregation unchanged (existing tests in `test/surface/surface_tiles.jl`).

### 6. Changes to the coupling extension (SpeedyWeather.jl)

These are changes to `SpeedyWeatherTerrariumExt` in SpeedyWeather.jl, not to this repository.
They are described in a note in `docs/dev/upstream/` and made on a SpeedyWeather development branch, then proposed upstream separately.

1. **Surface-lowered air temperature** (see Originating prompt, answer 1 of the second list): `timestep!` copies `vars.parameterizations.surface_air_temperature` (K, `surface_condition.jl:69-70`) into Terrarium's `air_temperature` input instead of the lowest-level `vars.grid.temperature` (`coupling.jl:496-497`, `:508`), followed by the existing conversion to °C (`:512`).
   - No new SpeedyWeather method is needed: the value is already computed by `SurfaceCondition` before `land_timestep!` (Background) and read by SpeedyWeather's own land fluxes (`heat.jl:163`).
   - Terrarium's $T_a - T_s$ then approximates the potential temperature difference referenced to the surface, as the bulk Richardson number requires, with dry temperatures.
   - This changes Terrarium's sensible heat flux and $Ri$ for every aerodynamics type in coupled runs, including `ConstantAerodynamics`, so the coupled comparison runs must all use the changed extension.
   - The extension reads the lowest-level temperature at the step selected by `which_prognostic_step(…, DummyParameterization())` (`coupling.jl:496`), while `SurfaceCondition` uses `get_prognostic_step(…, surface_condition)` (`surface_condition.jl:57`); that both select the same leapfrog step was not checked and is verified with the change.
   - The `timestep!` method for `PrimitiveDryModel` sets `air_temperature` from the lowest level in the same way (`coupling.jl:582-599`) and gets the same change.
2. **Aerodynamic resistance from SpeedyWeather's drag**: when the Terrarium model's atmosphere has `PrescribedAerodynamicResistance`, `timestep!` computes $r_a = 1/(C_{h,\text{land}} V_s)$ from `vars.parameterizations.land.boundary_layer_drag_heat` and `surface_wind_speed` and copies it into Terrarium's `aerodynamic_resistance` input with `copy_unmasked!`, next to the other forcings (`coupling.jl:508-519`).
   `drag_min` (`drag.jl:61-62`) and the gusts keep $r_a$ finite.

Change 1 does not depend on this plan's Terrarium changes; change 2 requires a Terrarium release containing `PrescribedAerodynamicResistance`, within SpeedyWeather's compat bound or with the bound raised.

### 7. Changes per file and order of work

Phase 1, in commit-sized steps:

1. `src/processes/atmosphere/aerodynamics.jl`, `prescribed_atmosphere.jl`, the five callers, the sublimation conductance functions, and `test/surface/surface_tiles.jl:226` (section 1): add `compute_aerodynamic_resistance` and the `constants` argument (before `atmos`) to `drag_coefficient` and `aerodynamic_resistance`, and update their docstring signatures; add `reference_height(atmos)`.
   No behavior change; existing tests must pass with only the updated call in `surface_tiles.jl`.
2. `src/processes/atmosphere/aerodynamics.jl`: `PrescribedAerodynamicResistance`, its kernel functions and `variables`, and tests (section 2); export from `src/processes/processes.jl`.
3. `src/processes/surface/abstract_types.jl`, new `src/processes/surface/surface_roughness.jl`, and its `include` in `src/processes/processes.jl`: `AbstractSurfaceRoughness`, `ConstantSurfaceRoughness`, `PrescribedSurfaceRoughness`, and their kernel functions (section 3); export.
4. `src/processes/atmosphere/abstract_types.jl` and `aerodynamics.jl`: `AbstractStabilityFunction`, `AbstractUnstableFunction`, `AbstractStableFunction`, `PiecewiseStabilityFunction`, `SquareRootUnstableFunction`, `LinearUnstableFunction`, `NoStableCorrection`, `BulkRichardsonAerodynamics`, their kernel functions, and `variables` (section 4); export.
5. `src/processes/atmosphere/aerodynamics.jl`: `InverseLinearStableFunction` and `QuadraticCutoffStableFunction` with their kernel functions and tests; export.
6. Docstrings of the evapotranspiration conductances that state they are independent of the skin temperature (`evapotranspiration_base.jl:1-16`, `:25`, `:34-40`, `:117-122`; `canopy_evapotranspiration.jl:89`, `:209-210`, `:231`; `bare_ground_evaporation.jl:61`, `:136`): reword to "held fixed during the skin temperature solve" since with `BulkRichardsonAerodynamics` they depend on the stored skin temperature.
7. Tests and documentation (below).
8. `docs/dev/upstream/`: a note describing the `SpeedyWeatherTerrariumExt` changes (section 6), to be made on a SpeedyWeather development branch and proposed to SpeedyWeather.jl.

Backwards compatibility: `ConstantAerodynamics` remains the default, so all existing configurations produce identical results after step 1 (checked by the test suite).
Making `BulkRichardsonAerodynamics` the default can be reconsidered after the coupled comparison runs.
The `constants` argument is a breaking change for any external code calling `aerodynamic_resistance` or extending `drag_coefficient`; `SpeedyWeatherTerrariumExt` calls neither (search of `ext/SpeedyWeatherTerrariumExt/` at `0728c1d07`).

### 8. New names and exports

Exported from `src/processes/processes.jl` (proposed):

- `PrescribedAerodynamicResistance` and `BulkRichardsonAerodynamics`, next to `ConstantAerodynamics` (`processes.jl:34`);
- `PiecewiseStabilityFunction`, `SquareRootUnstableFunction`, `LinearUnstableFunction`, `NoStableCorrection`, `InverseLinearStableFunction`, and `QuadraticCutoffStableFunction`;
- `PrescribedSurfaceRoughness`.

Not exported:

- the abstract types `AbstractSurfaceRoughness`, `AbstractStabilityFunction`, `AbstractUnstableFunction`, and `AbstractStableFunction`;
- `ConstantSurfaceRoughness`, which has the same name as a type exported by SpeedyWeather (see Background), so that `using SpeedyWeather, Terrarium` gives no ambiguity (see Originating prompt, answer 4 of the second list); it is the default of `BulkRichardsonAerodynamics` and otherwise reached as `Terrarium.ConstantSurfaceRoughness`;
- the kernel functions and accessors (`compute_aerodynamic_resistance`, `compute_neutral_exchange_coefficient`, `compute_bulk_richardson_number`, `stability_factor`, `unstable_factor`, `stable_factor`, `momentum_roughness_length`, `heat_roughness_length`, `reference_height`), consistent with `drag_coefficient` and `aerodynamic_resistance`, which are not exported.

New state variables: the input `aerodynamic_resistance` (only with `PrescribedAerodynamicResistance`) and the inputs `momentum_roughness_length` and `heat_roughness_length` (only with `PrescribedSurfaceRoughness`); no auxiliary or prognostic variables.

## Testing and verification

Unit tests (new `test/atmosphere/aerodynamics.jl` and `test/surface/surface_roughness.jl`):

- `PrescribedAerodynamicResistance`: `aerodynamic_resistance` returns the input field; the implied `drag_coefficient` times $V_a$ is $1/r_a$; sensible heat, evapotranspiration, and sublimation conductances use the prescribed value; with $r_a = 1/(C_h V_a)$ set from a `ConstantAerodynamics` configuration, fluxes match that configuration, and with default inputs they match without setting anything;
- surface roughness: `ConstantSurfaceRoughness` and `PrescribedSurfaceRoughness` give equal $C_{hn}$ for equal values; $C_{hn} = \kappa^2/(\ln(z/z_{0m})\ln(z/z_{0h}))$; the cap at $10 z_0$ keeps $C_{hn}$ finite for $z_{\text{ref}} \le z_0$;
- neutral limit: $T_s = T_a$ gives $C_h = C_{hn}$;
- stability functions: $F = 1$ at $Ri = 0$ and for $Ri > 0$ (paper; CLIMBER-X with $f_s = 0$); $C_h$ nonincreasing in $Ri$ over a range including both signs, for both functions and for $f_s > 0$; the example values of section 4;
- AD at neutral and stable conditions: Enzyme gradients of $C_h$ with respect to $T_s$, $C_{hn}$, and $b$ are finite (not NaN) for $Ri \ge 0$ with `SquareRootUnstableFunction`, which checks the guarded square root;
- `QuadraticCutoffStableFunction` beyond the cutoff ($Ri \ge Ri_c$): fluxes are zero and finite, and Enzyme gradients of the sensible heat flux are checked for NaN; NaNs here are the numerical evidence on which a floor on $C_h$ would be added (section 4);
- `InverseLinearStableFunction`: the sensible heat flux increases monotonically with $T_a - T_s$ and approaches the saturation value of section 4;
- finiteness and positivity of $Ri$, $C_h$, and $r_a$ at $V_a =$ `min_windspeed`, at $|T_s - T_a| = 60$ K, with `Float32` and `Float64`;
- tile consistency: each tile's $C_h$ uses its own skin temperature; energy closure of the aggregation unchanged;
- `ConstantAerodynamics` results unchanged (existing tests);
- solve convergence and oscillation tests from section 5 in a single column (`test/surface/skin_temperature.jl` has a `ConstantAerodynamics` setup at line 204 to extend).

The reproduction test against CLIMBER-X's `resist_aer` is deferred (see Originating prompt, answer 9 of the first list; Future work).

AD and accelerator smoke tests, following the existing infrastructure:

- Enzyme: add land columns with `PrescribedAerodynamicResistance` and with `BulkRichardsonAerodynamics` to `test/differentiability/model_integrator_diff.jl` (or a new file), checking finite, nonzero gradients with respect to the prescribed resistance, $b$ and $f_u$, and the roughness lengths; run locally only after the change, per `AGENTS.md`.
- Reactant: `build_model(::Val{:land_prescribed_aerodynamic_resistance}, arch, NF)` and `build_model(::Val{:land_bulk_richardson_aerodynamics}, arch, NF)` configurations in `test/reactant/setup.jl` (next to `:land_default`, line 275), checked by `correctness.jl` and `autodiff.jl`.
- GPU: the repository has no general GPU test beyond `isbits` of the adapted state (`test/state_variables.jl:143-146`); the new types are `isbits` structs of `NF`, which a test can assert.

Integration (user-run, not part of the test suite), with the published coupling configured with `PrescribedLandHeatFlux` and `PrescribedLandHumidityFlux` so that Terrarium's fluxes reach the atmosphere: see "Coupled comparison runs".

## Documentation changes

- `docs/src/processes/atmosphere/aerodynamics.md`: new implementation sections for `PrescribedAerodynamicResistance` (input, default, use with the SpeedyWeather coupling) and `BulkRichardsonAerodynamics` (theory, the two stability functions, differences from CLIMBER-X such as the reference height, the temperature in $Ri$, and the wind floor), non-canonical docstrings, and the new kernel functions.
- New `docs/src/processes/surface_energy/surface_roughness.md` following the page structure in `AGENTS.md`, linked from `aerodynamics.md`.
- `docs/src/processes/surface_energy/turbulent_fluxes.md` and `docs/src/processes/surface_hydrology/evapotranspiration.md`: note the dependence of $r_a$ on the aerodynamics type and the lag of the conductances.
- Docstrings of `BulkRichardsonAerodynamics` and the stability function types name the models they follow in a `# References` section: [willeitPALADYNV10Comprehensive2016](@cite) (PALADYN, Eq. 27–28) for `BulkRichardsonAerodynamics`, `SquareRootUnstableFunction`, and `NoStableCorrection`; [willeitEarthSystemModel2022](@cite) (CLIMBER-X v1.0, already in `docs/src/references.bib:444`) for `BulkRichardsonAerodynamics`, `LinearUnstableFunction`, `NoStableCorrection`, and `InverseLinearStableFunction`; Dickinson et al. (1986) (BATS) for `SquareRootUnstableFunction`; Frierson et al. (2006) and SpeedyWeather's `BulkRichardsonDrag` for `QuadraticCutoffStableFunction`; the CLIMBER-X parameter values are cited as code (`climber-x` commit `8914c70`) where the paper does not give them, which has not been checked.
- `docs/src/references.bib`: Dickinson et al. (1986) (BATS), Yang et al. (2008), Louis (1979) / Louis et al. (1982), Frierson et al. (2006), Holtslag and Boville (1993), as cited; all entries need to be checked against the publications, since only Willeit and Ganopolski (2016) was read for this plan.

## Coupled comparison runs

User-run, not part of the test suite, with the published coupling including both changes of section 6, and configured with `PrescribedLandHeatFlux` and `PrescribedLandHumidityFlux` so that Terrarium's fluxes reach the atmosphere.
One-year T31 runs with the same configuration as the existing constant-$C_h$ run, comparing land-mean sensible heat in December–February over Northern Hemisphere land between:

1. constant $C_h$ with the old diffusion;
2. constant $C_h$ with bulk-Richardson diffusion;
3. `BulkRichardsonAerodynamics` with the defaults (`ConstantSurfaceRoughness`, `SquareRootUnstableFunction`, `NoStableCorrection`) with bulk-Richardson diffusion;
4. as 3, with `PiecewiseStabilityFunction(NF; stable = QuadraticCutoffStableFunction(NF))` ($Ri_c = 10$);
5. `PrescribedAerodynamicResistance` from SpeedyWeather's drag with bulk-Richardson diffusion.

Coupled runs with `InverseLinearStableFunction` are deferred until a reference for $f_s$ is found (see Originating prompt, answer 1 of the last list; Future work).

Run 1 versus run 2 gives the winter drop for the published coupling; the 6.6–6.8 W m⁻² quoted in the prompt come from an unreferenced run (see Originating prompt).
Runs 3–5 show how much of that drop each configuration recovers.

Criterion for the default stable correction (see Originating prompt, answer 2 of the last list), using the threshold confirmed earlier (answer 10 of the first list): a configuration removes the bias if its winter land-mean sensible heat recovers at least half of the drop from run 1 to run 2.

- If run 3 meets the criterion, `NoStableCorrection` stays the default.
- Otherwise, if run 4 meets it, `QuadraticCutoffStableFunction` becomes the default stable correction of `BulkRichardsonAerodynamics`.
- If neither meets it, `NoStableCorrection` stays the default and the stable-side options of Future work are reconsidered.

A change of default is recorded in a plan revision before it is made.
Run 5 is a reference for SpeedyWeather's own stable-side drag; it does not set the default of `BulkRichardsonAerodynamics`.

A complementary offline test, cheap and independent of the atmosphere: a single column under a prescribed strong inversion (air 10 K warmer than the skin, low wind, long-wave cooling), comparing $H$ and the skin temperature evolution between constant $C_h$ and the three stable options (`InverseLinearStableFunction` with test values of $f_s$).

## Known limitations

- Roughness does not depend on vegetation or snow (see Originating prompt, answer 4 of the first list, and the prompt after it): it is the same on both snow tiles and over vegetated and bare surfaces, unless prescribed spatially.
- No displacement height (until Revision 12, which adds one).
- The virtual potential temperature of the surface in $Ri$ (Revision 12) uses the saturation specific humidity at the skin temperature on all tiles, i.e. a saturated surface. Over dry soil this overestimates the surface humidity and therefore the buoyancy: the virtual correction $\approx \epsilon\, T\, \Delta q$ with $\epsilon = R_v/R_d - 1 \approx 0.61$ adds about 7 K to the temperature difference for a dry surface at 40 °C under air with $q_a = 0.01$ kg/kg (estimate: $q_{\text{sat}}(40\,°\text{C}) \approx 0.049$ kg/kg at sea level), and it makes $Ri < 0$ at equal surface and air temperature whenever the air is unsaturated. A surface humidity weighted by the ground evaporation resistance factor $\beta$ would remove most of this bias but couples the aerodynamics to the evapotranspiration scheme.
- The ground–canopy resistance keeps Terrarium's Eq. (30) form and is not stability dependent (see Originating prompt, answer 11 of the first list); CLIMBER-X's default sets it to the bare-soil $r_a$.
- Momentum exchange is not handled by Terrarium, by design (see Originating prompt, the last prompt): no Terrarium process couples with it, so only $C_h$ is computed. In the published coupling, SpeedyWeather computes the surface momentum flux over land itself (`SurfaceMomentumFlux`, the default of `PrimitiveWetModel`, with the land coefficient `boundary_layer_drag_momentum` of `BulkRichardsonDrag`; `src/models/primitive_wet.jl:92`, `src/parameterizations/surface_fluxes/momentum.jl:35-58`).
- The vapor conductances lag the skin temperature by one step with `BulkRichardsonAerodynamics` (section 5).
- No clamps on $Ri$, $C_h$, or $r_a$ beyond the wind floor (see Originating prompt, answer 2 of the second list): at Terrarium's default wind floor, the unstable enhancement can be very large in offline runs (section 4), a zero `aerodynamic_resistance` input gives infinite fluxes (section 2), and `QuadraticCutoffStableFunction` gives $C_h = 0$ and an infinite $r_a$ for $Ri \ge Ri_c$ (section 4).
- The stable parameters $f_s$ and $Ri_c$ have no value tied to Terrarium's definition of $Ri$: $Ri$ scales with `PrescribedAtmosphere.altitude`, so any value is specific to the reference height it was chosen at, and SpeedyWeather's $Ri_c = 10$ refers to a different $Ri$ (section 4).
- `PrescribedAerodynamicResistance` in the coupling: per grid cell, the same for both snow tiles, lagged by one atmospheric step, and based on SpeedyWeather's land roughness, which does not see Terrarium's vegetation (see Background).
- Until the coupling change of section 6 is in place, Terrarium's sensible heat flux and $Ri$ in the published coupling use the in-situ lowest-level temperature, while SpeedyWeather's own land flux uses the temperature lowered to the surface (`surface_condition.jl:56-70`).

- With `QuadraticCutoffStableFunction`, the sensible heat flux at fixed wind decreases as the surface cools for $Ri_c/3 < Ri < Ri_c$, so the skin temperature residual is not monotonic and can have several roots; the default Newton solver of `ImplicitSkinTemperature` (10 iterations, no bracketing) can then stall or end at an unphysical skin temperature (Revisions 8 and 9). The affected cold-snow tests are marked broken (Revision 10). The same holds in principle for any stable function whose flux decreases at large $Ri$, e.g. `LouisStableFunction`, which was not tested in the skin temperature solve.

## Open questions for the reviewer

None at this time.

## Future work

- PALADYN's surface roughness: roughness from vegetation height, the snow burial blend (`surface_par_lnd.f90:775-777`), and the heat roughness options of CLIMBER-X, which would make the roughness differ between snow tiles.
- A reproduction test against CLIMBER-X's `resist_aer`, with reference values from a transcription of the Fortran or the compiled subroutine.
  Terrarium's $g = 9.80665$ m s⁻² (`constants.jl:119`) differs from CLIMBER-X's 9.81 m s⁻² (`constants.f90:64`), a relative difference of 3.4 × 10⁻⁴ in $Ri$; the reference values should use Terrarium's value.
- A literature reference for the stable factor $f_s$ of `InverseLinearStableFunction`, and then the deferred coupled runs with it (see Originating prompt, answer 1 of the last list).
- Further stable-side functions considered in an earlier draft: Louis (1979/1982) long-tailed functions, as transcribed in SpeedyWeather's `BulkRichardsonDiffusion` (`vertical_diffusion.jl:427-436`), and Monin–Obukhov similarity with stable stability functions (e.g. Businger–Dyer or Beljaars–Holtslag; from memory, needs verification).
- A per-cell reference height from the coupler.
- Vegetation cover and LAI passed from Terrarium to SpeedyWeather's land roughness in the coupling extension.

- Convergence of the skin temperature solve with a non-monotonic residual (follow-up of Revisions 8–10): the quadratic-cutoff cases of the testset "Implicit skin temperature: BulkRichardsonAerodynamics on cold snow" are recorded with `@test_broken` and should pass again once this is fixed. Options from the survey of other models (Revision 8 follow-up, `seb_solver_survey.md` in the session scratchpad, not committed):
  - a bracketing solver or Newton safeguarded by a bracket (e.g. bisection fallback; RootSolvers.jl has `BisectionMethod`, `RegulaFalsiMethod`, and `BrentsMethod`, not checked for kernel, Enzyme, or Reactant compatibility), with physically motivated bounds for each tile (0 °C for the snow tile; a lower bound and a snow-free upper bound still to be derived) and a larger iteration budget;
  - a cap on the stability correction at the maximum of the heat flux ($Ri = Ri_c/3$ for the quadratic cutoff), as `MaxHeatFluxStabilityCap` in CliMA's SurfaceFluxes.jl does for Monin–Obukhov similarity, which makes the flux monotonic;
  - stability lagged from the previous time step, as in CLM5 (bare ground and snow), JULES, and the ECMWF IFS, or step limiters and under-relaxation as in CLM5 (canopy) and Noah-MP.
  Uniqueness is not guaranteed by a bracket where the residual has several roots (finding 1 of Revision 9), so the choice of root also needs a criterion.

## Revision log

### Revision 1 (2026-12-14, Claude Opus 5.5)

> Now that I am seeing the code, I think it would it would be better to have a single `stability_function` type and field on `BulkRichardsonAerodynamics` which itself has a field for the `stable_correction`.

> would it make more sense for the stability function to have two separate fields for the unstable and stable branches?

> I'm fine with PiecewiseStabilityFunction, let's go with option C. The revision is approved.

- `BulkRichardsonAerodynamics` has a single field `stability_function::AbstractStabilityFunction` (default `PiecewiseStabilityFunction(NF)`) instead of the separate `unstable` and `stable` fields chosen in the follow-up answers ("Separate fields").
- `PiecewiseStabilityFunction` holds the two branches, `unstable::AbstractUnstableFunction` (default `SquareRootUnstableFunction(NF)`) and `stable::AbstractStableFunction` (default `NoStableCorrection(NF)`); the branch types keep their names, forms, parameters, and defaults.
- New abstract type `AbstractStabilityFunction` (not exported), so that a scheme whose two sides are not independent can be added later as another subtype; new exported type `PiecewiseStabilityFunction`.
- New kernel function `stability_factor(stability_function, Ri, C_hn)` combines `unstable_factor` and `stable_factor`.
- Code changes for this revision (to the Phase 1 implementation): `src/processes/atmosphere/abstract_types.jl`, `src/processes/atmosphere/aerodynamics.jl`, the exports in `src/processes/processes.jl`, `test/atmosphere/aerodynamics.jl`, `test/surface/skin_temperature.jl`, `test/differentiability/aerodynamics_diff.jl`, and `docs/src/processes/atmosphere/aerodynamics.md`.

### Revision 2 (2026-12-15, Claude Opus 5.5)

> I think I may have misunderstood the issue with the reference heights before. Can you explain why CLIMBER-X has a different reference height for Ri and C_hn?

> ok then change those defaults and document where the calculation comes from

- The default `unstable_factor` of `LinearUnstableFunction` changes from 2 to 20, which reproduces CLIMBER-X's product $f_u z_{\text{ref}} = 2 \times 100$ m at the default reference height of 10 m (section 4).
- The defaults $b = 24.5$ and $Ri_c = 10$ are unchanged, because no reference height is known for which to rescale them; their docstrings and the docs page say so.
- These parameters need to be recalibrated for alternative choices of atmospheric reference height, and the docstrings document this requirement.
- CLIMBER-X background: the land model uses 50 m in $C_{hn}$ (namelist `z_sfl`) and a hard-coded 100 m in $Ri$; its sea-ice and surface-mass-balance schemes and the atmosphere's diagnostic $Ri$ use the global constant `z_sfl = 100` m for both (`surface_par_sic.f90:532`, `:548-549`; `smb_surface_par.f90:416`, `:419`; `atm_out.f90:1736`; `constants.f90:75`). The land module's import of the global constant is commented out (`surface_par_lnd.f90:29`). The public git history starts with the initial commit of 2024-07-09, which already contains both heights, so no reason for the difference is documented.
- Code changes: `src/processes/atmosphere/stability_functions.jl` (default and docstrings; the stability function types were moved to this file from `aerodynamics.jl` by the reviewer), `test/atmosphere/aerodynamics.jl`, and `docs/src/processes/atmosphere/aerodynamics.md`.

### Revision 3 (2026-12-15, Claude Opus 5.5)

> I believe the standard argument order we follow is `constants` then `atmos`. Update the aerodynamic_resistance function to follow this.

- `aerodynamic_resistance(i, j, grid, fields, atmos, constants)` becomes `aerodynamic_resistance(i, j, grid, fields, constants, atmos)`, matching `drag_coefficient`, `compute_aerodynamic_resistance`, and the sublimation conductance functions, which already take `constants` before `atmos`.
- Code changes: the definition and docstring in `src/processes/atmosphere/prescribed_atmosphere.jl`; the callers in `turbulent_fluxes.jl` (two), `bare_ground_evaporation.jl`, `canopy_evapotranspiration.jl`, and `evapotranspiration_base.jl`; `test/surface/surface_tiles.jl:226`; `test/atmosphere/aerodynamics.jl:33`; and the `@docs` entry in `docs/src/processes/atmosphere/aerodynamics.md`.
- The ground–canopy method `aerodynamic_resistance(i, j, grid, fields, atmos, evapotranspiration, vegetation)` takes no `constants` and is unchanged.

### Revision 4 (2026-12-15, Claude Opus 5.5)

> Ok now regarding the conductances: isn't this a problem that we are holding them constant during the skin temperature solve?

> Commit the current changes, then record option B as revision 3 and implement it.

Recorded as Revision 4 because Revision 3 (argument order) already exists.
Replaces the decision of section 5 "implicit in the sensible heat flux, lagged in the vapor conductances": the vapor conductances become implicit in the skin temperature as well.

Problem: with `BulkRichardsonAerodynamics`, the stored vapor conductances contain $1/r_a$ evaluated at the skin temperature of the previous step, so within a step $H$ uses $C_h(T_s^{n+1})$ and $LE$ uses $C_h(T_s^n)$, and the stability feedback on $LE$ is explicit (possible step-to-step oscillation where $LE$ dominates). Energy and water stay consistent with each other because both use the same stored conductances.

Design:
- The vapor conductances are no longer stored; they are computed lazily wherever they are used, from the factors that do not depend on $r_a$ and from $r_a$ evaluated at the current skin temperature of the tile:
  - bare ground: $g_{gnd} = \beta / r_a$;
  - canopy: $g_{gnd} = \beta / (r_a + r_{a,can})$, $g_{can} = f_{can} / r_a$, $g_{trp} = g_{stm} / (1 + g_{stm} r_a)$;
  - snow (sublimation): $g = 1 / r_a$.
- Factors and where they come from:
  - $f_{can}$: `saturation_canopy_water(i, j, grid, fields, interception)` (already a field of `PALADYNCanopyInterception`; zero for `NoCanopyInterception`);
  - $g_{stm}$: the field `canopy_water_conductance` (vegetation);
  - $r_{a,can}$: the ground–canopy `aerodynamic_resistance(i, j, grid, fields, atmos, evapotranspiration, vegetation)`, computed lazily from leaf and stem area index and wind speed;
  - $\beta$: `ground_evaporation_resistance_factor`, which needs the soil process and its fields; since the surface energy balance does not have the soil process, $\beta$ is the one stored auxiliary, `ground_evaporation_resistance_factor` (dimensionless), computed in the surface hydrology step as before.
- State variables: `ground_evaporation_conductance`, `canopy_evaporation_conductance`, `transpiration_conductance`, and `sublimation_conductance` are removed; `ground_evaporation_resistance_factor` is added (at the root, as the conductances were). Net change: one stored variable instead of up to four.
- The fields that the lazy conductances need (`saturation_canopy_water`, `canopy_water_conductance`, `leaf_area_index`, `stem_area_index`, `ground_evaporation_resistance_factor`) must be reachable from the `fields` of the skin temperature solve of the snow-free tile, e.g. as `input` declarations of the evapotranspiration scheme, like `skin_temperature` (`canopy_evapotranspiration.jl:83`). The interception scheme reaches the flux functions through the surface hydrology (`get_evapotranspiration` analogue), and the vegetation marker is only needed for the dispatch of the ground–canopy resistance.
- The evapotranspiration fluxes for the water balance are computed after the solve with the same functions at the solved skin temperature, so water and energy remain consistent.
- The finite-difference Newton derivative of the residual includes $\partial g/\partial T_s$ automatically.
- Docstrings that say the conductances are held fixed during the solve, or are independent of the skin temperature, are reworded (including `evapotranspiration_base.jl:1-16`, `:32-36`, `:117-119`, `:141-143`, and the corresponding passages in `canopy_evapotranspiration.jl` and `bare_ground_evaporation.jl`, the snow tile docstrings, and `docs/src/processes/surface_hydrology/evapotranspiration.md`).
- With `ConstantAerodynamics` and `PrescribedAerodynamicResistance`, $r_a$ does not depend on $T_s$, so results are unchanged up to floating-point reordering.

Testing:
- Existing tests that read the removed conductance variables are updated to compute the conductances from the factors (e.g. `test/surface/surface_tiles.jl`).
- New test: with `BulkRichardsonAerodynamics`, the conductances used in the latent heat flux at the solved skin temperature equal those recomputed from the stored factors and $r_a(T_s^{n+1})$, i.e. $H$ and $LE$ use the same $r_a$ (replaces the planned $H$/$LE$ inconsistency measurement of section 5).
- The oscillation test of section 5 also checks $LE$.
- Affected test files: aerodynamics, surface tiles, skin temperature, the evapotranspiration and canopy tests, the full suite, and, since `test/differentiability/aerodynamics_diff.jl` uses the land model with these schemes, the Enzyme aerodynamics test.

### Revision 5 (2026-12-16, Claude Opus 5.5)

> what if we made `variables(process)` always refer to top-level (grid) variables and define tile variables only in the per-tile dispatches which are then called by the orchestrating model?

> I think option 2 works because, generally speaking, an untiled configuration does implicitly correspond to one tile. In the example you gave, a model with vegetation would default to having *only* a vegetated title (possibly still with an area fraction... but no tiling). So let's do that. Where necessary, a little bit of duplication between variables decalrations is acceptable.

> I think I would rather just explicitly assemble the namespace is the variables method directly

> maybe we should just keep the variables(process, ::AbstractSnow) dispatches and assemble the namespaces there?

An earlier design for this revision, with separate `grid_variables` and `tile_variables` functions, was implemented and then reverted; it is recorded in commit 5d4e36ccc.

Problem: Revision 4 introduced an evapotranspiration-specific split (`resistance_factor_variables` and `flux_variables`) to keep the tile-independent resistance factor $\beta$ at the root, and the surface energy balance and the evapotranspiration each declare their tile namespaces in their own two-argument `variables(process, ::AbstractSnow)`.
Which tiles exist is a decision of the coupling (whether there is snow, and later other tilings), not of the process.

Design:
- `variables(process)` is everything that lives at the top level of the process variable namespace: the variables shared by all tiles and the grid-cell values of the tiled quantities.
  Without tiling, this is the complete state of the process, since an untiled configuration corresponds to a single tile covering the grid cell; with tiling, the root fields of the tiled quantities hold the grid-cell (area-weighted) means.
  Its meaning does not change for any process.
- `variables(tile::AbstractSurfaceTile, process)` is what lives in the namespace `nameof(tile)`.
  Its default is `auxiliary_variables(variables(process))`: tiles hold the auxiliary variables of the process, while inputs and prognostic variables stay at the root (as now; `get_fields(state, tile, ...)` reads them from the root).
  Methods are defined only where a tile differs from that default:
  - the evapotranspiration schemes on `SnowFree`: the fluxes without $\beta$; the root `variables(evtr)` is built from them as `(β, inputs..., variables(SnowFree(), evtr)...)`;
  - the evapotranspiration on `SnowCovered`: only the per-area `sublimation`;
  - `SurfaceEnergyBalance` on `SnowCovered`: its auxiliaries and `snow_melt_energy_flux`;
  - `PrescribedSurfaceEnergyBalance`: none (`()`) on both tiles, since it is not tiled;
  - `SurfaceHydrology`: those of its evapotranspiration, since canopy interception and surface runoff are not (currently) tiled.
  Duplication between the root and tile declarations is acceptable where needed.
- The two-argument `variables(seb::SurfaceEnergyBalance, ::AbstractSnow)` and `variables(hydrology::SurfaceHydrology, ::AbstractSnow)` are kept and assemble the namespaces explicitly: the root `variables(process)`, followed by `namespace(:snow_free, variables(SnowFree(), process))` and `namespace(:snow, variables(SnowCovered(), process))`.
  `variables(seb::PrescribedSurfaceEnergyBalance, ::AbstractSnow)` is kept and returns `variables(seb)`.
  `variables(model::LandModel)`, `solve_surface_energy_balance!`, and `aggregate_evapotranspiration!` call them as before.
  (The approved draft used a helper `tile_namespaces(process, snow)` called by these three instead; changed during implementation at the reviewer's request.)
- `auxiliary_fields(state, tile, components...)` returns the root auxiliary fields of `components` merged with the fields of `variables(tile, component)` from the tile namespace, with the tile fields taking precedence (the same rule as `get_fields(state, tile, ...)`).
  This replaces the evapotranspiration-specific `auxiliary_fields` methods and the `SnowCovered` method for the surface hydrology.
  A tile `out` may then contain root fields that the tile kernel does not write (e.g. the root flux means on the snow-covered tile); this is harmless.
- Removed: `resistance_factor_variables`, `flux_variables`, and `variables(evtr::AbstractEvapotranspiration, ::AbstractSnow)`; `variables(hydrology::SurfaceHydrology, snow::Optional{AbstractSnow})` is replaced by a method for `::AbstractSnow` (without snow, the generic fallback returns `variables(hydrology)`).
  `evapotranspiration_out` uses `variables(SnowFree(), evtr)`.
- `AbstractSnowTile` is renamed `AbstractSurfaceTile` (not exported); `SnowFree` and `SnowCovered` keep their names.
- No state variable is added or removed, and no numerical result changes.

Testing:
- The state layout (variable names and kinds at the root and in the tile namespaces) is compared with Revision 4 (d01ecfc7d) for land models with and without snow, with and without vegetation, with the prescribed surface energy balance, and with `BulkRichardsonAerodynamics`.
- Tests that use the removed functions are updated (`test/surface/surface_tiles.jl`, `test/surface/surface_tiles_solve.jl`); new tests check that each tile namespace holds `variables(tile, process)` and that the root holds `variables(process)`.
- Affected test files: surface tiles, surface tiles solve, skin temperature, the surface energy balance, evapotranspiration, and surface hydrology tests, aerodynamics, and the full suite.
  The Enzyme and Reactant suites are not run locally, since neither extension nor their tests change.

Documentation: the surface energy balance and evapotranspiration pages describe the root and per-tile declarations and list the new methods.

Future work (not in this revision): nested tiles by wrapping, e.g. `SnowCovered(Vegetated())`, with the parent as a type parameter, nested namespaces from `nameof`, and area fractions multiplied along the chain.

### Revision 6 (2026-12-16, Claude Opus 5.5)

> Let's add the Louis formulations for comparison + a floor for the drag coefficient.

> ok approved, go ahead and implement. add it to the diagnostic as well, along with plots of C_h vs. Ri.

Problem: the diagnostics in `experiments/diagnostics/surface_fluxes/` (scenario `winter_calm`) show that `QuadraticCutoffStableFunction` decouples the surface on calm stable nights (mean H −0.4 W/m² against −10.9 W/m² without stable correction, skin temperature 0.6–1.3 K colder), and that `LinearUnstableFunction` has no free-convection limit (`summer_calm`, peak LE 466 W/m²).
The long-tail functions of Louis et al. (1982), used operationally at ECMWF and in LMDZ, are the standard alternative on both sides, and SpeedyWeather's `BulkRichardsonDrag` guards against decoupling with a minimum drag (`drag_min = 1e-5`, `drag.jl:62`, `:132`).

Source of the formulas: Beljaars, *The parametrization of the planetary boundary layer*, ECMWF Meteorological Training Course Lecture Series (2002), p. 40, Eqs. (110)–(113), which states the functions used operationally since December 1981 and cites Louis et al. (1982) (read from the rendered PDF; the scanned Louis et al. (1982) workshop paper and Louis (1979) were not referenced).
For heat, with the bulk Richardson number `Ri` between the surface and the reference height `z`, and `b = c = d = 5`:

$$F_H = 1 - \frac{3 b\, Ri}{1 + C_h \sqrt{-Ri}}, \quad C_h = 3 b c\, \frac{\kappa^2 \sqrt{1 + z/z_{0M}}}{[\ln(1 + z/z_{0M})]^2} \qquad (Ri < 0, \text{Eq. 111})$$

$$F_H = \frac{1}{1 + 3 b\, Ri \sqrt{1 + d\, Ri}} \qquad (Ri > 0, \text{Eq. 113})$$

The stable form agrees with SpeedyWeather's `stability_function_heat` (`vertical_diffusion.jl:433-436`), which uses it for the gradient Richardson number between layers.
The unstable form has a free-convection limit like `SquareRootUnstableFunction`: for large `|Ri|`, `F_H ≈ 3b √|Ri| / C_h ∝ 1/V`, so `C_h V` becomes independent of the wind speed.

Design:
- New `LouisUnstableFunction{NF} <: AbstractUnstableFunction{NF}` with `@param b::NF = 5` and `@param c::NF = 5` (the symbols of the source), implementing Eq. (111); the square root is guarded like that of `SquareRootUnstableFunction` (finite derivative at `Ri = 0`).
- New `LouisStableFunction{NF} <: AbstractStableFunction{NF}` with `@param b::NF = 5` and `@param d::NF = 5`, implementing Eq. (113).
- Eq. (111) needs the reference height, the roughness length for momentum, and the von Kármán constant, which the current `unstable_factor(unstable, x, Cₕₙ)` does not receive.
  The signatures become `unstable_factor(unstable, x, Cₕₙ, z, z₀ₘ, κ)` and `stability_factor(stability_function, Ri, Cₕₙ, z, z₀ₘ, κ)`; `drag_coefficient(i, j, grid, fields, ::BulkRichardsonAerodynamics, constants, atmos)` passes `reference_height(atmos)`, `momentum_roughness_length(i, j, grid, fields, aero.surface_roughness)`, and `constants.universal.von_karman_constant`.
  The existing unstable methods ignore the new arguments.
  Eq. (111) uses `ln(1 + z/z₀ₘ)` as published, not the capped `ln(max(z, 10 z₀ₘ)/z₀ₘ)` of `compute_neutral_exchange_coefficient`.
- New `@param minimum_exchange_coefficient::NF` (dimensionless, `Nonnegative`) on `BulkRichardsonAerodynamics`, applied as `Cₕ = max(Cₕ_min, Cₕₙ F)` in its `drag_coefficient`.
  Proposed default `1e-5`, SpeedyWeather's `drag_min` (see Open questions); `0` switches it off.
  It applies to every stability function, so the existing results change only where `Cₕₙ F < Cₕ_min`, i.e. with `QuadraticCutoffStableFunction` beyond `Ri_c`.
- Exports: `LouisUnstableFunction`, `LouisStableFunction`.
- References in `docs/src/references.bib`: Louis (1979) (doi:10.1007/BF00117978), Louis, Tiedtke and Geleyn (1982) (ECMWF Workshop on Planetary Boundary Layer Parameterization, 25–27 November 1981, pp. 59–79), and Beljaars (2002) as the source of the transcription.
- Docstrings of the new types state that the constants were fitted for a bulk Richardson number to the lowest model level of the ECMWF model, not to Terrarium's reference height, and are not rescaled, as for the other branches.

Testing:
- `test/atmosphere/aerodynamics.jl`: values of both Louis functions at a few `Ri` against hand-evaluated Eqs. (111) and (113); `F = 1` at `Ri = 0`; `F_s > 0` for large `Ri` (no cutoff); the free-convection limit (`C_h V` approaching a constant as `V → 0` at fixed `ΔT`); the floor (`Cₕ = Cₕ_min` for `QuadraticCutoffStableFunction` beyond `Ri_c`, unchanged otherwise).
- `test/differentiability/aerodynamics_diff.jl`: finite derivatives with the Louis functions, including at `Ri = 0`, and through the floor; the Enzyme suite is run locally since that file changes.
- Full suite on release.

Documentation: `docs/src/processes/atmosphere/aerodynamics.md` lists the Louis functions and the floor with their equations.

Diagnostics: `experiments/diagnostics/surface_fluxes/run_column_surface_fluxes.jl` gains the configurations `louis` (both Louis branches) and `sqrt_louis` (square-root unstable, Louis stable), and is rerun for all four scenarios.
The script also plots the exchange coefficient `Cₕ` against `Ri` for each configuration, as curves and as the values reached in the runs.
After the first runs, the `louis` and `sqrt_louis` configurations were removed from the diagnostic again at the reviewer's request ("remove louis from the diagnostic for now since the parameters seem to way off"; the ECMWF constants decouple the surface at the 10 m Ri, with `Cₕₙ Fₛ` reaching the floor near `Ri ≈ 4`), and replaced by a sweep of `InverseLinearStableFunction` with `f_s` = 1, 5, and 20 (configurations `sqrt_inv1`, `sqrt_inv5`, and `sqrt_inv20`).
The Louis functions remain in the source.
The default of `minimum_exchange_coefficient` is the proposed `1e-5` (open question 1 not answered at approval).

Open questions for the reviewer:
1. Default of `minimum_exchange_coefficient`: `1e-5` (SpeedyWeather) only prevents an exactly zero exchange; at 0.1 m/s it still gives `rₐ = 10⁶` s/m.
   A floor that limits decoupling noticeably would be of order `10⁻⁴` to `10⁻³` (e.g. `4 × 10⁻⁴` is about 15 % of the default `Cₕₙ = 2.6 × 10⁻³`), but no reference for such a value was identified.
   Alternatives: `1e-5`, `0` (off by default), or a larger value.
2. Momentum (Eqs. 110 and 112) is not implemented, since Terrarium does not compute momentum fluxes.

### Revision 7 (2026-12-17, Claude Opus 5.5)

> Change the default to Ri_c = 1 and cite only Frierson.

> set the default f_s = 1 in the inverse linear unstable function and then re-run the diagnostics with 1 m/s as the stable conditions windspeed

> I meant prescribe the forcing to 1 m/s in the calm scenarios, not stable... sorry

(The function meant in the second prompt is the stable branch, `InverseLinearStableFunction`, confirmed by the reviewer.)

- The default `critical_richardson_number` of `QuadraticCutoffStableFunction` changes from 10 (SpeedyWeather's `BulkRichardsonDrag`) to 1, the value of Frierson et al. (2006), Table 1 ("Critical Richardson number for stable mixing cutoff"), whose Eqs. (13)–(14) (p. 2552) define the quadratic cutoff with `Ri_a` at the lowest model level and virtual potential temperatures (read from the PDF of the paper).
- The docstring cites only Frierson et al. (2006); the reference to SpeedyWeather is removed. The docs page states the new default and its source.
- Background: literature values of a critical Richardson number refer to different quantities (gradient `Ri` 0.25, Miles–Howard; bulk `Ri` of the whole boundary layer for its height 0.25–0.5, Troen and Mahrt 1986, Vogelezang and Holtslag 1996; stable mixing cutoff of the surface drag 1, Frierson et al. 2006); SpeedyWeather uses 10 (`drag.jl`).
- In the diagnostics (`experiments/diagnostics/surface_fluxes/`), `Ri ≥ 1` occurs for 0 %, 8 %, 22 %, and 100 % of the time in the scenarios `summer_windy`, `summer_calm`, `winter_windy`, and `winter_calm` (configuration without stable correction; with the diurnal calm-scenario winds before the change to a constant 1 m/s below).
- Tests: the example values of the quadratic cutoff in `test/atmosphere/aerodynamics.jl` use the new default; the other tests that rely on the default cutoff are rerun.
- `InverseLinearStableFunction` gets the default `stable_factor = 1`, replacing the required keyword of section 4.
  The value is the reviewer's choice after the sweep `f_s` = 1, 5, 20 in `experiments/diagnostics/surface_fluxes/`, not a published value; the docstring says so, and a literature reference for `f_s` remains future work.
  The test that constructing `InverseLinearStableFunction(NF)` without `stable_factor` throws is replaced by a test of the default.
- Diagnostics: the calm scenarios (`summer_calm`, `winter_calm`) are forced with a constant wind of 1 m/s instead of the diurnal 0.1–0.9 m/s and 0.1–0.7 m/s, and all four scenarios are rerun with the defaults.

### Revision 8 (2026-12-17, Claude Opus 5.5)

> Results from coupled runs suggest adding the following test cases: 1. Polar-night inversion on deep snow (SW 0; LW down 60, 67, and 80 W m⁻²; air −45, −52, and −60 °C; ground −50 °C; wind 1, 3, 5, 7, and 10 m s⁻¹; SWE 0.5 m; RH 0.5 and 1.0 and a pressure range that includes 60–70 kPa). 2. Skin seed sweep at fixed forcing: take the case-1 median and seed the skin from air +5 K down to air −45 K […] Run once and repeated (the existing 6-step loop) to mimic cold-started steps. 3. Unstable, windy, hot pattern (SW 0 and 80 W m⁻²; LW down 110 W m⁻²; air −22 °C; skin seeded at −10 and −20 °C; wind 15, 20, and 30 m s⁻¹; same snow as case 1).

The reviewer chose to add the cases to the test suite, run with the default aerodynamics parameters (`z_ref` = 10 m, `Ri_c` = 1, `f_s` = 1), and confirmed the fill-ins for the inputs the suggestion leaves open (listed below).

Motivation: 1-year coupled simulations in another project produced unphysical skin temperatures.
The existing LandModel stress test in `test/surface/skin_temperature.jl` uses `ConstantAerodynamics`, and the `BulkRichardsonAerodynamics` testsets cover only three hand-picked conditions on a `SurfaceEnergyModel`.
Before this revision, the stress test was rerun in a scratch script (not committed) with `BulkRichardsonAerodynamics` and each stable branch (none, inverse-linear, quadratic cutoff): 0 of 3888 configurations failed per branch with the defaults, and 0 of 3888 with `z_ref` = 500 m and `Ri_c` = 10; the maximum skin temperature residual was 1.5e-8 K.

- `test_skin_temperature_solve!` gets a keyword `skin_temperature_seed` (default: `ground_temperature`, the current behavior) for the initial guess of the skin temperature; the snow tile is seeded at `min(skin_temperature_seed, 0)` as now.
- A new testset "Implicit skin temperature: BulkRichardsonAerodynamics on cold snow" builds the `LandModel` of the stress test (soil with `RichardsEq`, `SingleLayerSnow`, `PrescribedVegetation`) with a `PrescribedAtmosphere` with `BulkRichardsonAerodynamics`, once per stable branch (none, inverse-linear, quadratic cutoff), all at their defaults.
- Case 1, polar-night inversion on deep snow: SW 0 W m⁻²; LW down 60, 67, and 80 W m⁻²; air −45, −52, and −60 °C; ground −50 °C; wind 1, 3, 5, 7, and 10 m s⁻¹; SWE 0.5 m; RH 0.5 and 1.0; pressure 60, 65, 70, and 101.325 kPa (360 configurations per branch).
  The pressures of 60–70 kPa are an assumption for the Antarctic plateau by the suggesting model and were not checked against forcing data.
- Case 2, skin seed sweep at fixed forcing: the median of case 1 (LW down 67 W m⁻², air −52 °C, ground −50 °C, wind 5 m s⁻¹, RH 0.5, pressure 65 kPa, SWE 0.5 m) with the skin seeded from air +5 K to air −45 K in steps of 5 K (11 seeds).
  Each seed is solved once with the convergence checks of `test_skin_temperature_solve!` and then repeated with the 6-step loop of the existing `BulkRichardsonAerodynamics` testset (no oscillation of `Tₛ` and `LE`, last step change below 1e-3 K and 1e-2 W m⁻²).
  With `z_ref` = 10 m and V = 5 m s⁻¹, `Ri` at the seed ranges from about −0.09 (+5 K) to 0.80 (−45 K).
  The reviewer chose to keep the defaults and not to extend the sweep toward the 1.5 `Ri_c` mentioned in the suggestion.
  The seed only sets the initial guess; the solve evaluates `Ri` at the candidate skin temperature.
- Case 3, unstable windy pattern: SW 0 and 80 W m⁻²; LW down 110 W m⁻²; air −22 °C; ground −20 °C; skin seeded at −10 and −20 °C; wind 15, 20, and 30 m s⁻¹; RH 0.5 and 1.0; pressure 60, 65, 70, and 101.325 kPa; SWE 0.5 m (96 configurations per branch).
- Each case uses the pass criteria of `test_skin_temperature_solve!` (finite skin temperature in (−100, 100) °C, temperature residual and ground heat flux residual below 1e-5, snow tile at or below 0 °C).
- Result: with the defaults, the no-correction and inverse-linear branches pass all cases; the quadratic cutoff fails 29 of 10005 tests in 13 configurations (9 polar-night cases at 3 m s⁻¹ and the seeds −77, −87, −92, and −97 °C of the seed sweep).
  A scan of the snow-tile residual (scratch, not committed) shows one root per failing configuration in −110 to 0 °C but a non-monotonic residual: under the cutoff, `H` at fixed wind peaks at `Ri = Ri_c/3` and decreases beyond, and the default Newton solver (10 iterations, no bracketing) stalls at a local extremum of the residual or moves away from the root.
  The failing testset is kept as is; a fix (bracketing or a monotonic stable branch) is not part of this revision.

### Revision 9 (2026-12-17, Claude Opus 5.5, from the OnlineDownscaling project)

> Write your findings and recommended fix (blending) to the aerodynamics PR implementation plan in the corresponding worktree in Terrarium. The other agent will pick it up from there.

Status: approved by the reviewer and implemented (see "Implementation" at the end of this revision).
This revision records findings from the OnlineDownscaling project, which runs this branch (`895833bcc`) in coupled SpeedyWeather–Terrarium simulations, and proposes a fix in the PALADYN ground evaporation that the remaining stress-test failures point to.

#### Configuration tested

The SEB stress tests of `test/surface/skin_temperature.jl` (the five LandModel cases), plus cases 1–3 of Revision 8, were reproduced in OnlineDownscaling's `test/seb_stress.jl` and `test/seb_stress_setup.jl` on the land model of its runs (`land_processes` in `scripts/simulations/land_setup.jl`):
- Float32; `ColumnGrid` with `ExponentialSpacing(N = 30, Δz_min = 0.05)`;
- `SoilGridsStratigraphy` with `SoilPorositySURFEX`, `SoilHydrology(NF)` (Richards), `PrescribedVegetation`, the default `SingleLayerSnow` and `SurfaceEnergyBalance` (default solver, `RootSolver` with 10 Newton iterations);
- `PrescribedAtmosphere(altitude = 169.13)`, the height of SpeedyWeather's lowest Frierson σ level;
- `BulkRichardsonAerodynamics` with `LinearUnstableFunction(unstable_factor = 200/169.13)` (CLIMBER-X's f_u = 2 at 100 m rescaled) and, in turn, `QuadraticCutoffStableFunction(Ri_c = 10)`, `InverseLinearStableFunction(f_s = 100/169.13)`, and `InverseLinearStableFunction(f_s = 5)`;
- for comparison, `ConstantAerodynamics`.

Unlike Revision 8, the snow temperature is set to the ground temperature in cases 1–3, the snow water equivalent is varied (0, 0.1, 0.5 m) in cases 1 and 3, and every case is solved once and then 6 more times from its own solution.
An added check bounds the skin temperature of each tile when SW↓ = 0 between the coldest of air, ground, snow, and (LW↓/σ)^(1/4) and the warmest of air, ground, and snow, with a 1 K margin (derived, not from a reference).

Logs, scripts, and outputs are in the OnlineDownscaling project under `data/analysis/trials/trial1yr_bulkri/` (`seb_stress_tests*.log`, `skin_failure_conditions.txt`) and `data/analysis/seb_stress/`.

#### Findings

1. Quadratic cutoff (Ri_c = 10, z_ref = 169 m): reproduces the failure of the coupled runs.
   Polar night, LW↓ 60 W m⁻², air −45 °C, ground and snow −50 °C, wind 5 m s⁻¹, SWE 0.5 m: the snow tile ends at −109.2 °C (RH 1.0) or at the 0 °C limit (RH 0.5).
   At the median forcing before the failures in the coupled runs (LW↓ 67 W m⁻², air −52 °C, ground −50 °C, wind 5 m s⁻¹), the snow-tile residual has three roots (−83.5, −75.0, −66.5 °C), consistent with Revision 8: `d(ΔT F)/dΔT = (1 − r)(1 − 3r)` with `r = Ri/Ri_c` is negative for `Ri_c/3 < Ri < Ri_c`, and the coupled-run failures start at Ri 8.0–9.3 (interquartile range).
2. Inverse-linear stable function: one root at both failure medians; no skin temperature outside (−100, 100) °C, no bound violation, and no failure of the repeated solves.
   With f_s = 5, all polar-night cases pass with 10 iterations in Float32; with f_s = 100/169.13 = 0.59, 27 fail the snow-tile convergence check at 10, 50, and 100 iterations.
3. Remaining failures with f_s = 5 (671 of 161,914 tests), all convergence checks:
   - Snow-tile convergence (605, both aerodynamics schemes, 222 of them with `ConstantAerodynamics`): residual at most 0.015 K, energy imbalance at most 0.012 W m⁻² (median 0.0007 W m⁻²); the check is in K and the snow conduction factor `d/(2κ)` is 0.08–6.1 K per W m⁻². Float32 resolution, negligible.
   - Snow-free tile, final check of `test_skin_temperature_solve!` (66, `BulkRichardsonAerodynamics` only): re-solved, 26 converge in Float32 with 100 iterations, 43 in Float64 with 10, 54 in Float64 with 100 (`resolve_failed_cases.txt`). The 54 are iteration and Float32 limits (residuals mostly 3.5e-4 to 4e-3 K, up to about 0.2 W m⁻²).
   - The other 12 do not converge in Float64 with 100 iterations (imbalance up to 612 W m⁻²): all are "Snow free, bare saturated soil" with RH 1.0, wind 0.1 or 1 m s⁻¹, ground 1.5–3 K colder than the air, and SW↓ 50–1000 W m⁻², at all three pressures.

#### Cause of the 12 non-converging cases

`compute_surface_humidity_fluxes` for `PALADYNCanopyEvapotranspiration` (`canopy_evapotranspiration.jl:281-293`) evaluates the ground evaporation as `Qh_gnd = Δq(T_g) g_gnd`: the humidity difference at the ground temperature `T_g` (the top soil layer, fixed during the skin solve) and the conductance `g_gnd = β/(rₐ + rₐ_can)` at the skin temperature, through `rₐ(Ri(T_s))`.
With saturated air and `T_g < T_air`, `Δq(T_g) < 0` (deposition onto the ground) and does not change with `T_s`, while `g_gnd` grows with `T_s` on the unstable side.
With LAI = SAI = 0, `rₐ_can = (1 − exp(−LAI − SAI))/(C_can V) = 0`, so nothing limits `g_gnd`; at 0.1 m s⁻¹ and z_ref = 169 m, Ri changes by about 530 per K of `T_s − T_air`, and `F_u = 1 + f_u |Ri|` by about 600 per K.
A residual scan in Float64 (`scan_case.txt`) shows the latent heat flux at 0.1 m s⁻¹, air 40 °C, ground 37 °C, SW↓ 1000 W m⁻²: −0.016 W m⁻² for `T_s < T_air` (stable, `C_h` near the floor), −70 W m⁻² at `T_s = T_air + 0.05` K, −2736 W m⁻² at `+2` K; the residual decreases monotonically from −15 K and has no root within ±2 K of the air temperature.
Of the three scanned cases, two have no root in ±2 K and one a root at +1.4 K that the solver does not reach.
With `ConstantAerodynamics`, `g_gnd` does not depend on `T_s` and these cases converge.

`BareGroundEvaporation` (`bare_ground_evaporation.jl:188-190`) uses `Δq(T_s)`, as asserted by the "Bare ground" testset of "vapor conductances at the solved skin temperature".
`PALADYNCanopyEvapotranspiration` uses `Δq(T_g)` for the ground under the canopy, also where there is no canopy (LAI = SAI = 0), which is every column of the OnlineDownscaling runs without vegetation, since they use `PrescribedVegetation` everywhere.

#### Proposed fix: blend the ground humidity difference with the canopy cover

In `compute_surface_humidity_fluxes` for `PALADYNCanopyEvapotranspiration`, replace `Δq(T_g)` in the ground evaporation by

$$\Delta q_g = f_v\, \Delta q(T_g) + (1 - f_v)\, \Delta q(T_s), \qquad f_v = 1 - \exp(-\mathrm{LAI} - \mathrm{SAI}),$$

the cover weight that `aerodynamic_resistance(..., ::PALADYNCanopyEvapotranspiration)` already uses for `rₐ_can` (`canopy_evapotranspiration.jl:346`).
- Without canopy (`f_v = 0`) the ground evaporation is that of `BareGroundEvaporation`; under a dense canopy (`f_v → 1`) it is unchanged.
- `Δq(T_s)` increases with `T_s`, so the deposition decreases as the skin warms and turns into evaporation above the dew point: the latent heat flux no longer grows without bound on the unstable side.
- `Δq(T_s)` is already computed in the same function (`Δqs`), so the change is local; it remains differentiable.
- Blending `Δq` rather than the temperature at which `q_sat` is evaluated keeps the flux linear in the two contributions, as a two-tile split would be, without a second energy balance per cell.
- A tiled alternative (separate bare and vegetated skin temperatures within the snow-free tile, as for snow) was considered and not proposed for this PR.

`compute_evapotranspiration_fluxes!`, which stores `evaporation_ground` after the solve, calls the same `compute_surface_humidity_fluxes` (`canopy_evapotranspiration.jl:315`), so the stored fluxes follow the change; the expectations of the "Vegetated" testset of "vapor conductances at the solved skin temperature", which use `Δq(T_g)`, change accordingly.
Whether the vegetated part (`f_v > 0`) can still run away under a sparse canopy with saturated air and calm wind is not known: `rₐ_can` bounds `g_gnd` there, but its size at small LAI was not checked.

Tests to add:
- The 12 non-converging inputs as a testset with `BulkRichardsonAerodynamics` (`LinearUnstableFunction`, z_ref = 169.13 m and the default 10 m), LAI = 0: converged after the change.
- The same inputs at LAI 0.1, 0.5, and 2 (sparse to dense canopy), to cover the open question above.
- At LAI = 0, `evaporation_ground` of `PALADYNCanopyEvapotranspiration` equals that of `BareGroundEvaporation` for the same inputs; at large LAI, it equals the current `Δq(T_g)` form to within `exp(−LAI − SAI)`.
- The existing "Vegetated" expectations updated to the blended `Δq_g`.

Not part of this proposal: the snow-tile and Float32 convergence misses of finding 3, which are below 0.02 W m⁻²; a tolerance on the energy imbalance in W m⁻² rather than on the temperature residual in K would make the tests reflect that.

#### Reproduction in this worktree

> Read revision 9 and reproduce the failure modes described there.

The configuration above was rebuilt from Terrarium alone (scratch scripts, not committed), at `4f341f55b`, which for these configurations agrees with `895833bcc` because all stability parameters are passed explicitly; z_ref = 169.13 m (rounded).
- Finding 1: the three roots of the snow-tile residual at the cold-onset median were reproduced (sign changes in (−83.25, −83.0), (−74.75, −74.5), and (−66.5, −66.25) °C, Float32 and Float64).
  For the polar case (LW↓ 60 W m⁻², air −45 °C, 101.325 kPa) the snow-tile solve does not converge (residual about 16 K) but ends at −61.9 °C (RH 1.0) and −60.8 °C (RH 0.5) instead of −109.2 °C and 0 °C (OnlineDownscaling log `seb_stress_tests.log`, same inputs); at 65 kPa it converges at −86.9 °C.
  The difference in the end points was not traced (Newton without bracketing is path dependent; the reference height was rounded).
- Finding 2: f_s = 5 gives no failures in the 540 polar-night cases (Float32, 10 iterations); f_s = 100/169.13 gives 18 (not 27) snow-tile convergence failures at 10, 50, and 100 iterations, with residuals at most 9.3e-4 K against the Float32 tolerance of 3.5e-4 K, and none in Float64 with 100 iterations.
  These are Float32 resolution misses rather than a failure of the solver, as their Float64 runs (no failures at 10 and 100 iterations) also show.
- Finding 3: reproduced exactly; 12 of the 288 RH 1.0 configurations of "Snow free, bare saturated soil" do not converge in Float64 with 100 iterations, the same 12 inputs, and the latent heat flux scan at 0.1 m s⁻¹, air 40 °C, ground 37 °C, SW↓ 1000 W m⁻² matches (−0.016, −70.5, and −2736 W m⁻² at −0.05, +0.05, and +2 K), with no root within ±2 K.

#### Implementation

> Apply the suggested fix as part of revision 9. The revision is approved.

- `compute_surface_humidity_fluxes` for `PALADYNCanopyEvapotranspiration` uses `Δq_g = f_v Δq(T_g) + (1 − f_v) Δq(Tₛ)` for the ground evaporation; its docstring states the blending and that it departs from PALADYN.
- New kernel function `canopy_cover_fraction(i, j, grid, fields, ::PALADYNCanopyEvapotranspiration)` (`f_v = 1 − exp(−LAI − SAI)`, not exported), also used by `aerodynamic_resistance(..., ::PALADYNCanopyEvapotranspiration)` for `rₐ_can`.
- Docs: the "Ground evaporation" section of `docs/src/processes/surface_hydrology/evapotranspiration.md` gives the blended form, and `canopy_cover_fraction` is listed with the conductance functions.
- Tests (`test/surface/skin_temperature.jl`):
  - "Vegetated" of "vapor conductances at the solved skin temperature": expectation updated to the blended `Δq_g`.
  - New "PALADYNCanopyEvapotranspiration: ground humidity difference blended with the canopy cover": at LAI = 0 the ground humidity flux equals that of `BareGroundEvaporation` at the same skin temperature; for LAI 0, 0.1, 0.5, 2, and 10 its difference from the `Δq(T_g)` form is bounded by `exp(−LAI) |Δq(Tₛ) − Δq(T_g)| g_gnd`.
  - New "Implicit skin temperature: PALADYN ground evaporation in calm saturated air": the four input combinations of the 12 non-converging cases at the three pressures, with `LinearUnstableFunction(200/z_ref)` and `InverseLinearStableFunction(f_s = 5)`, z_ref = 10 and 169.13 m, and LAI 0, 0.1, 0.5, and 2, on the grid of the stress test with the default solver (Float64, 10 iterations).
- Verification:
  - Both new testsets pass (48 and 576 tests); against the source before the change, the calm testset fails 6 tests, all at LAI = 0 (3 per reference height), and passes for LAI ≥ 0.1.
  - In the reproduction of finding 3 (OnlineDownscaling configuration, Float64, 100 iterations), all 288 configurations converge; the scanned case has a root at 0.70 K above the air temperature.
  - The other testsets of `test/surface/skin_temperature.jl` pass except the known quadratic-cutoff failures of Revision 8 (29); `test/surface/hydrology/` (210 tests) and the land model, albedo, surface tile, and prescribed vegetation tests (518 tests) pass.
  - Not run: the full suite, the Enzyme tests (`test/differentiability/vegetation_model_diff.jl` uses this scheme but was not changed), the Reactant tests, the docs build, and the OnlineDownscaling configuration with the default 10 iterations or in Float32.
- The open question of the proposal (run-away under a sparse canopy) is covered for LAI 0.1, 0.5, and 2 at these inputs, which converge before and after the change.

### Revision 10 (2026-12-17, Claude Opus 5.5)

> Mark the quadratic cutoff tests as broken for now and make sure the convergence issue is documented and recorded in the plan as follow-up work.

- `test/surface/skin_temperature.jl`: the input setting of `test_skin_temperature_solve!` moves into `set_skin_temperature_inputs!` (unchanged behavior), and `skin_temperature_converged` evaluates the same convergence checks without recording tests.
  In "Implicit skin temperature: BulkRichardsonAerodynamics on cold snow", the quadratic-cutoff cases of the polar-night inversion and the seed sweep are solved without recording individual tests, and each of the two groups is recorded as one `@test_broken all(converged)` (the seed sweep including the repeated-solve checks), so that a fix shows as an unexpected pass; the unstable windy cases, which converge with the cutoff, keep the full tests.
  The other stable functions are tested as before.
- The convergence issue is documented in a warning in the docstring of `QuadraticCutoffStableFunction` and in the warning of the stable functions on `docs/src/processes/atmosphere/aerodynamics.md`, and recorded under Known limitations and Future work.
- Verification: `test/surface/skin_temperature.jl` passes with 2 broken tests (Julia 1.10, TestEnv).

### Revision 11 (2026-12-22, Claude Opus 5.5)

> Add the comment (without citation) for 1, and apply the fix for 5

The prompt refers to two review comments on PR #347 (at `895833bcc`): a comment on the plan that CLIMBER-X, with its daily time step, does not resolve the diurnal cycle and the day-night variation of stability, so that with daily mean variables $f_s$ around 0 was found empirically to work best (1); and a suggestion to guard roughness lengths against zero, as SpeedyWeather does with `z₀ = ifelse(z₀ > 0, z₀, 1e-5)`, since a zero gives NaN in the reverse-mode AD pass (5).

- The docstring of `InverseLinearStableFunction` gives this reason for CLIMBER-X's $f_s = 0$ and states that the value does not carry over to a model that resolves the diurnal cycle; no citation is given.
- `PrescribedSurfaceRoughness` gets a parameter `minimum_roughness_length` (default 10⁻⁵ m, SpeedyWeather's value in the suggestion; bounds positive), and `momentum_roughness_length` and `heat_roughness_length` return it in place of input values that are not positive, with `ifelse`.
  Without the guard, a zero input gave $\ln(z/0) = \infty$ and $C_{hn} = 0$ in `compute_neutral_exchange_coefficient`, and $\zeta = 1 + z/z_{0m} = \infty$ and $C = \infty/\infty$ (NaN) in `LouisUnstableFunction`.
  `ConstantSurfaceRoughness` already requires positive roughness lengths through its parameter bounds and is unchanged.
  The constructor of `PrescribedSurfaceRoughness` now takes keyword arguments; `PrescribedSurfaceRoughness(NF)` is unchanged.
- Docs: `docs/src/processes/surface_energy/surface_roughness.md` states the replacement.
- Tests: `test/surface/surface_roughness.jl` checks the default, the replacement of a zero and a negative input, and the resulting $C_{hn}$.
- Verification: `test/surface/surface_roughness.jl` and `test/atmosphere/aerodynamics.jl` pass (304 tests, Julia 1.10, TestEnv).
  Not run: the full suite, the Enzyme tests (`test/differentiability/aerodynamics_diff.jl` uses `PrescribedSurfaceRoughness` with positive inputs and was not changed), and the docs build.

### Revision 12 (2026-12-22, Claude Opus 5.5)

> Let's apply the displacement height and virtual potential temperature changes. Add the revision to the plan.

Status: Approved and implemented.

Origin: review comments on PR #347 (Olivier Bonte, 2026-12-22, on `docs/src/processes/atmosphere/aerodynamics.md`): the neutral exchange coefficient and $Ri$ ignore the displacement height $d$, which matters for offline forcing at a height above the ground (e.g. flux towers over forest, where $(z - d)/z_0$ is needed), whereas in a coupled simulation the height of the atmosphere model is typically taken above $z_0 + d$ (CLM5 Technical Note, atmospheric coupling); and $Ri$ should use virtual potential temperatures (as in SurfaceFluxes.jl), with $d$ entering as in Eq. (6.49) of Bonan's textbook (cited by the reviewer; not checked).
Design choices confirmed by the reviewer: $d$ is subtracted from the reference height (no separate coupled/offline switch); the surface humidity in the virtual temperature of the surface is the saturation humidity at the skin temperature on all tiles.

**Displacement height**

- `ConstantSurfaceRoughness` and `PrescribedSurfaceRoughness` both get a plain field `displacement_height` (m, default 0), neither an `@param` field, so that it is not exposed as a tunable parameter, nor an input field (reviewer's instructions); an accessor `displacement_height(i, j, grid, fields, roughness)` returns it.
  A spatially varying displacement height (e.g. following canopy height in gridded offline runs) is left for later, e.g. with the vegetation-dependent roughness of #344; in coupled runs $d$ is 0 anyway, and site runs need a single value.
- A kernel function `compute_roughness_lengths(i, j, grid, fields, roughness, z_ref)` returns the named tuple `(; z₀ₘ, z₀ₕ, d, zₘ, zₕ)`, so that the roughness lengths are read once per call; the effective heights above the displacement height replace the reference height in the neutral coefficient, $z_x = \max(z_{\text{ref}} - d,\ 10\, z_{0x})$, so that
  $$C_{hn} = \frac{\kappa^2}{\ln(z_m/z_{0m})\,\ln(z_h/z_{0h})},$$
  and the same $z_m$ is used in $Ri$ and in `LouisUnstableFunction` ($1 + z_m/z_{0m}$).
  The cap at ten roughness lengths keeps both positive when $d$ approaches $z_{\text{ref}}$.
- With the default $d = 0$, the results are unchanged except where $z_{\text{ref}} < 10\, z_{0m}$, where $Ri$ now uses $10\, z_{0m}$ instead of $z_{\text{ref}}$ (previously the cap applied only to $C_{hn}$).
- Docs: for offline forcing at a height above the ground, $d$ is set (e.g. about two thirds of the canopy height, a rule of thumb to be referenced or flagged); for coupled runs in which the reference height is already above $z_0 + d$, $d = 0$.

**Virtual potential temperature in $Ri$**

$$Ri = \frac{g\, z_m\, (\theta_{va} - \theta_{vs})}{\theta_{va}\, V_a^2}, \qquad \theta_{va} = T_a^K (1 + \epsilon\, q_a), \qquad \theta_{vs} = T_s^K (1 + \epsilon\, q_{\text{sat}}(T_s)),$$

with $\epsilon = R_v/R_d - 1$ from `ThermodynamicConstants` (about 0.608 with the defaults), the specific humidity of the air $q_a$ from the atmosphere, and the saturation specific humidity at the skin temperature $q_{\text{sat}}(T_s) = q_a + \Delta q(T_s)$ from `compute_specific_humidity_difference` (over water or ice as in the existing saturation function).
- The air temperature input is taken as a potential temperature referenced to the surface, as before (Background, coupling with `surface_air_temperature`).
- The virtual temperatures are computed with `Thermodynamics.virtual_temperature(c, T, q)` (Thermodynamics.jl 1.3.0, `air_temperatures.jl:299`), $T R_m/R_d$ with the moist-air gas constant, which equals $T(1 + \epsilon q)$ for vapor only; it needs only `R_d` and `R_v`, which `ThermodynamicConstants` provides, and agrees with the closed form to machine precision for the default constants (checked for $T = 283.15$ K, $q = 0.008$ kg/kg: 284.5267965302212 K from both).
  Since the air temperature input is already referenced to the surface and the skin is at the surface, these are virtual potential temperatures referenced to the surface.
  `Thermodynamics.virtual_pottemp(c, T, ρ, q)` references the potential temperature to `p_ref_theta` (100 kPa by default in Thermodynamics.jl) through the Exner function at the pressure computed from `T` and `ρ`; with Terrarium's constants it fails with a `MethodError`, because `ThermodynamicConstants` does not define `p_ref_theta`.
  With one pressure input for both levels, the Exner factor would multiply $\theta_{va}$ and $\theta_{vs}$ alike and cancel in $Ri$ (up to the weak humidity dependence of its exponent $R_m/c_{pm}$), so it is not used.
- $Ri$ depends on the skin temperature through $q_{\text{sat}}(T_s)$ as well, smoothly, so the skin temperature solve is unchanged in structure.
- Consequences to record in the docs: at equal surface and air temperature, $Ri < 0$ under unsaturated air, so the unstable branch applies; the saturated-surface assumption overestimates the buoyancy over dry soil (Known limitations).
- `PrescribedAerodynamicResistance` and `ConstantAerodynamics` are unaffected.

**Tests**

- `test/surface/surface_roughness.jl`: default `displacement_height` of both roughness types, that it is neither a parameter nor an input, `compute_roughness_lengths`, $C_{hn}$ with $d > 0$ against the closed form, and the cap when $d$ approaches $z_{\text{ref}}$.
- `test/atmosphere/aerodynamics.jl`: $Ri$ against the closed form with $d$ and virtual temperatures; $Ri = 0$ at equal temperatures under saturated air and $Ri < 0$ under unsaturated air; update the existing $Ri$ and drag coefficient expectations that use the dry form.
- Rerun `test/surface/skin_temperature.jl` (the broken quadratic-cutoff counts may change) and the surface hydrology tests.
- The Enzyme test file `test/differentiability/aerodynamics_diff.jl` is not changed; if it is, it is run locally.

**Docs**

- `docs/src/processes/atmosphere/aerodynamics.md`: the $C_{hn}$ and $Ri$ equations with $d$ and virtual potential temperatures, and the two consequences above.
- `docs/src/processes/surface_energy/surface_roughness.md`: the displacement height and its offline/coupled use.

Not changed: the diagnostics in `experiments/diagnostics/surface_fluxes/` are not rerun; their saved outputs refer to the dry $Ri$.

**Implementation and verification**

> I would drop it and make it a field, I think. That can always be changed later. Update the plan revision too.

> you're calling the roughness length methods twice. could you just change compute_effective_heights to compute_roughness_lengths and then return all of the relevant values in a named tuple?

- The displacement height is a plain field of both roughness types (see above); the input field of `PrescribedSurfaceRoughness` and its guard, part of an intermediate version, were dropped on the reviewer's instruction.
- `compute_roughness_lengths` replaces the intermediate `compute_effective_heights` and is used by `compute_neutral_exchange_coefficient`, `compute_bulk_richardson_number`, and `drag_coefficient`, which therefore no longer read the momentum roughness length separately.
- Tests (`test/atmosphere/aerodynamics.jl`): a helper `virtual_richardson` evaluates the closed form with the virtual temperatures written out by hand; the neutral test now checks $Ri < 0$ at equal temperatures under unsaturated air and $Ri \approx 0$ under saturated air (air humidity iterated to saturation), with a drag coefficient within a relative tolerance of 10⁻⁴ of $C_{hn}$, since the square root of the default unstable function amplifies the residual $|Ri|$ of order 10⁻¹⁴; the saturation test of `InverseLinearStableFunction` uses $\theta_{va}$ in the limit and takes $C_{hn}$ from `compute_neutral_exchange_coefficient`, because the drag coefficient at equal temperatures is no longer neutral; the tile test compares with `virtual_richardson`.
  The test of the default of `InverseLinearStableFunction` expects the default $f_s = 11.5$ (BATS) set by the reviewer before this revision.
- Verification (Julia 1.10, TestEnv): `test/surface/surface_roughness.jl` and `test/atmosphere/aerodynamics.jl` pass (320 tests); `test/surface/skin_temperature.jl` and `test/surface/hydrology/` pass (33,432 tests) with the 2 broken quadratic-cutoff tests of Revision 10 unchanged.
  Not run: the full suite, the Enzyme tests (`test/differentiability/aerodynamics_diff.jl` is unchanged), the Reactant tests, and the docs build.

### Revision 13 (2026-12-22, Claude Opus 5.5)

> Apply the regularization fix for the root

Status: proposed, awaiting approval of the design below.

Origin: review comment on PR #347 (Maximilian Gelbrecht, `stability_functions.jl:90`): the unstable factor of `SquareRootUnstableFunction`, $F_u = 1 + b\sqrt{-C_{hn} Ri}$, has an infinite slope at $Ri = 0$, which can slow the convergence of the skin temperature solve near $T_s = T_a$.
The sensible heat flux keeps a finite slope there (the square root is multiplied by $\Delta T$), but the latent heat flux, $r_a$, and the vapor conductances do not: near neutral, $LE \propto F_u\,\Delta q(T_s)$ with $\Delta q \neq 0$, so $dLE/dT_s \propto 1/\sqrt{T_s - T_a}$ on the unstable side (cusp seen in the residual scan of Revision 9).
Since Revision 12, neutral at equal temperatures requires saturated air, so the cusp is no longer at $T_s = T_a$ but at equal virtual temperatures; the issue is unchanged.

- Replace the square root by a regularized one,
  $$F_u = 1 + b\left(\sqrt{-C_{hn} Ri + \epsilon^2} - \epsilon\right),$$
  which is smooth at $Ri = 0$ with the slope $dF_u/d(-Ri) = b\,C_{hn}/(2\epsilon)$ and tends to the original form for $-C_{hn} Ri \gg \epsilon^2$, keeping the free-convection limit.
- $\epsilon$ is a plain field `regularization` of `SquareRootUnstableFunction` (numerical, not a calibration parameter; bounds positive enforced in the keyword constructor), with the default $\epsilon = 10^{-4}$.
  Effect on $F_u$ with $b = 24.5$ and $C_{hn} = 2.6 \times 10^{-3}$ (computed by a one-line script, output in the session scratchpad `sqrt_regularization_table.txt`):

  | $\epsilon$ | slope at $Ri = 0$ | change of $F_u$ at $Ri = -10^{-3}, -10^{-2}, -10^{-1}, -1$ |
  |---|---|---|
  | $10^{-3}$ | 32 | −1.7 %, −2.0 %, −1.7 %, −1.1 % |
  | $3 \times 10^{-4}$ | 106 | −0.6 %, −0.6 %, −0.5 %, −0.3 % |
  | $10^{-4}$ | 318 | −0.2 %, −0.2 %, −0.2 %, −0.1 % |
  | $3 \times 10^{-5}$ | 1062 | −0.07 %, −0.07 %, −0.05 %, −0.03 % |

- With $\epsilon > 0$ the argument of the square root is positive, so the `ifelse` guard for the adjoint at $x = 0$ is no longer needed and is removed; the unstable branch still uses $x = \min(Ri, 0)$, so $F_u = 1$ on the stable side.
- `LouisUnstableFunction` is unchanged: its slope at $Ri = 0$ is finite ($-3b$).
- Tests: the example values of `SquareRootUnstableFunction` in `test/atmosphere/aerodynamics.jl` against the regularized closed form, a finite slope at $Ri = 0$ equal to $b C_{hn}/(2\epsilon)$, and the free-convection limit; the Enzyme test of the adjoint at exactly $Ri = 0$ (Revision 12 follow-up) checks the finite slope; rerun the skin temperature, hydrology, and aerodynamics Enzyme tests.
- New testset in `test/surface/skin_temperature.jl`, "Implicit skin temperature: cold, calm, clear night over a rough surface" (reviewer's request, following the review comment on the quadratic cutoff by Maximilian Gelbrecht, which names this scenario as the one where several roots occur): the `LandModel` of the cold-snow testset without snow (snow-free, bare saturated soil) and with snow (SWE 0.5 m), `BulkRichardsonAerodynamics` with `ConstantSurfaceRoughness(z₀ₘ = 1 m, z₀ₕ = z₀ₘ e⁻²)` (a forest-like roughness; order of magnitude from memory, to verify) and $d = 0$, for each stable branch at its default (none, inverse linear with $f_s = 11.5$, quadratic cutoff); clear sky (SW↓ 0, LW↓ 150, 180, and 220 W m⁻²), air −30, −15, and 0 °C with the ground 5 K warmer than the air, wind 0.5, 1, and 2 m s⁻¹, RH 0.5 and 1.0, 101.325 kPa; each case solved once with the convergence checks of `test_skin_temperature_solve!` and then repeated (the 6-step loop of the seed sweep).
  Quadratic-cutoff cases that do not converge are recorded with `@test_broken`, as in Revision 10; the other branches are expected to pass.
- Evaluation script (`experiments/diagnostics/surface_fluxes/run_column_surface_fluxes.jl`, reviewer's request): a new scenario `rough_night`, a cold, calm, clear night over a rough surface, run over the same multi-day cycle as the other scenarios: no shortwave ($S_{\max} = 0$, polar night), $\bar T = -15$ °C with $\Delta T = 3$ K, clear-sky emissivity 0.65 (as `winter_calm`), RH 0.8, a constant wind of 1 m s⁻¹, initial soil temperature −15 °C, and $z_{0m} = 1$ m ($z_{0h} = z_{0m} e^{-2}$).
  The roughness becomes a scenario parameter (default 0.01 m, so the existing scenarios are unchanged) used by all `BulkRichardsonAerodynamics` configurations through `ConstantSurfaceRoughness`, by the neutral resistance of the `prescribed` configuration, and by the $C_h$–$Ri$ figure; the header comment and `README.md` list the new scenario.
  The script's post-processing still computes $Ri$ in the dry form (`richardson_number`, `run_column_surface_fluxes.jl:190-195`); it is updated to the virtual-temperature form of Revision 12, with the recorded specific humidity and the saturation humidity at the recorded skin temperature.
  The new scenario is run once with the defaults and its table reported; the saved outputs of the other scenarios are not rerun.
- Docs: the unstable functions on `docs/src/processes/atmosphere/aerodynamics.md` and the docstring of `SquareRootUnstableFunction` give the regularized form and say that it departs from PALADYN Eq. (28) by at most about 0.2 % in $F_u$ with the default.
