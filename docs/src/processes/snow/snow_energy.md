# Snow energy balance

```@meta
CurrentModule = Terrarium
```

```@setup snowenergy
using Terrarium
using InteractiveUtils
```

!!! warning
    This page is a work in progress. If you have any questions or notice any errors, please [raise an issue](https://github.com/NumericalEarth/Terrarium.jl/issues).

## Overview

The prognostic snow energy is the depth-integrated (column) internal energy ``\bar{U}_\text{snow}`` (J/m²). Its tendency is computed as,
```math
\begin{equation}
\frac{\partial \bar{U}_\text{snow}}{\partial t} = Q_\text{base} - Q_\text{top} + Q_\text{precip} + Q_\text{subl},
\end{equation}
```
where ``Q_\text{top}`` is the net surface heat flux (the surface energy balance closure flux over the
snow, see below), ``Q_\text{base}`` is the conductive heat flux at the snow base, ``Q_\text{precip}`` is the nondirectional (positive) sensible/latent heat advected by precipitation (see [Snow mass balance](@ref)), and ``Q_\text{subl}`` is an advective correction for energy loss due to sublimation. Meltwater drains as liquid water at 0 °C, which is the zero-enthalpy reference of the enthalpy closure below, so it carries no enthalpy out of the snowpack and thus no explicit meltwater energy flux is needed.

The sublimation correction arises from the same enthalpy reference. ``Q_\text{top}`` includes the surface latent heat flux which reduces the energy content of the snowpack by ``\rho_w L_{sg} E_\text{subl}``, but the the mass leaving the snowpack departs as ice, whose specific enthalpy relative to liquid water at 0 °C is ``-L_{sl}``. Adding back ``Q_\text{subl} = \rho_w L_{sl} E_\text{subl}`` leaves a net pack loss of ``\rho_w L_{lv} E_\text{subl}`` since ``L_{sg} = L_{sl} + L_{lv}`` by definition.

## Energy–temperature closure

The bulk snowpack is treated as an ice-water-air mixture, and its temperature and liquid water fraction are recovered from the depth-integrated internal energy using the same medium-agnostic [`FreeWater`](@extref FreezeCurves.FreeWater) enthalpy relations used for the soil (see [Soil energy balance](@ref)). The volumetric energy ``U_\text{snow} = \bar{U}_\text{snow} / d_\text{snow}`` is computed from the snow depth ``d_\text{snow}`` (see [`compute_snow_volumetric_energy`](@ref)). The `FreeWater` map references the internal energy to liquid water at 0 °C (``U_\text{snow} = 0``), so the phase-change range is ``U_\text{snow} \in [-L\theta, 0]`` with 0 °C ice at ``-L\theta`` where ``\theta`` is here the total volumetric content of water/ice. The volumetric latent heat is ``L\theta = \rho_\text{snow} L_{sl}`` — equivalently ``\rho_w L_{sl}`` times the water-equivalent content ``\theta = \rho_\text{snow}/\rho_w`` — so the density factor cancels in the depth integral, ``L\theta\, d_\text{snow} = \rho_w W_\text{snow} L_{sl}``, leaving the total latent heat set by the snow water equivalent alone. The bulk heat capacity ``C_\text{snow} = c_{p,i}\rho_i\theta_\text{ice} + c_{p,w}\rho_w\theta_\text{liq}`` is the ice/liquid volume-weighted sum (see [`compute_snow_volumetric_heat_capacity`](@ref)); the pore air enters only through the bulk density ``\rho_\text{snow}`` and its sensible heat is neglected. Because snow temperature cannot exceed 0 °C, the recovered free-water temperature is clipped at zero.

```@docs; canonical = false
SnowEnergyTemperatureClosure

compute_snow_volumetric_energy

compute_snow_volumetric_heat_capacity
```


## Advected heat from precipitation

Precipitation carries sensible and latent heat into the snowpack, referenced to liquid water at 0 °C (the
enthalpy reference of the closure, see [Snow energy balance](@ref)).

```@docs; canonical = false
compute_snow_precip_heat_flux
```

## Tendency

```@docs; canonical = false
compute_snow_energy_tendency
```

## Boundary and coupling heat fluxes

The snow→soil basal conductive flux and the blended soil-top flux are diagnosed after the surface energy
balance solve. The snow surface sublimation rate is computed by the evapotranspiration on the snow-covered
surface tile (see [Evapotranspiration](@ref "Evapotranspiration")).

The snow state is a grid-cell mean, so the fluxes entering its energy tendency must be grid-cell means too.
With snow cover fraction ``f``, per-snow-area basal conduction ``Q_\text{base}``, per-snow-area top flux
``Q_\text{top}``, and per-bare-area ground heat flux ``G^{sf}`` (all positive upward):

- the snowpack receives ``f\,Q_\text{base}`` at its base and loses ``f\,Q_\text{top}`` at its top;
- the soil loses the blended flux ``f\,Q_\text{base} + (1 - f)\,G^{sf}`` through its top boundary;
- the surface receives ``G_0 = (1 - f)\,G^{sf} + f\,Q_\text{top}`` and passes it to the atmosphere.

The column (soil plus snow) therefore loses exactly ``G_0`` (plus the sublimation and precipitation enthalpy
terms of the snow energy tendency), so energy is conserved. In particular, the bare-ground flux ``G^{sf}``
is never applied to the snowpack, which keeps a thin pack from being melted by heat that belongs to the
snow-free part of the grid cell.

### Surface melt

The top flux ``Q_\text{top}`` is the demand of the snow-covered surface tile,
``Q_\text{top} = R_\text{net}^{sn} + H^{sn} + LE^{sn}``, evaluated at its skin temperature ``T_s^{sn}``,
which is limited to the melting point (see [Skin temperature](@ref "Skin temperature") and
[Surface energy balance](@ref surface_energy_balance_docs)). It is stored as the grid-cell mean
`snow_surface_heat_flux` ``= f\,Q_\text{top}``. While the snow surface is below the melting point,
``Q_\text{top}`` equals the conduction ``G^{sn} = 2\kappa_\text{snow}(T_\text{snow} - T_s^{sn})/d_\text{snow}``
through the upper half of the pack. While the limit is active (``T_s^{sn} = 0`` °C), it also carries the
surface-melt surplus that conduction alone could not, stored per unit snow-covered area as the diagnostic
`snow => snow_melt_energy_flux` ``= Q_\text{melt} = Q_\text{top} - G^{sn} \le 0`` of the snow-covered tile.
The snow energy tendency and the [`FreeWater`](@extref FreezeCurves.FreeWater) closure turn this energy into
liquid water, which the meltwater drainage then removes; the surface melt thus needs no separate mass flux.

When the surplus over the last steps of a melting pack exceeds its remaining latent content, `snow_energy`
rises above the fully melted reference (zero), the closure clips the snow temperature at 0 °C, and the
drainage, which carries no enthalpy, leaves the excess in the vanishing pack. The snow cover fraction
vanishes with the pack, so the excess is no longer exchanged; it amounts to well below 1 % of the latent
heat of a thin pack melting out under strong forcing (see `test/snow/snow_melt_tests.jl`).

With a [`PrescribedSurfaceEnergyBalance`](@ref), which is not split into tiles, the top flux is the conduction
``G^{sn}`` at the prescribed skin temperature (see [`compute_snow_top_fluxes!`](@ref)).

```@docs; canonical = false
compute_snow_basal_heat_flux

compute_snow_basal_thermal_conductivity

compute_soil_top_thermal_conductivity

compute_snow_interface_fluxes!

compute_snow_grid_surface_heat_flux!

compute_snow_top_fluxes!
```

## [Implicit heat conduction](@id snow-implicit-heat-conduction)

Under an IMEX timestepper (see [Time stepping](@ref)), the conductive flux at the snow base of a [`LandModel`](@ref) is integrated implicitly, which removes the stability limit of the explicit conduction between a thin pack and the soil.
The snow energy and the snow water equivalent always share one timestepping class (see [`timestepping`](@ref timestepping(::AbstractTimeStepper, ::Any, ::AbstractSnow))).
The snow-top flux ``Q_\text{top}^n`` is the stored demand of the surface energy balance and stays in the explicit tendency, so that the snow receives exactly the flux that the surface energy balance delivers at the skin of the snow-covered surface.
The explicit stage ``\bar{U}^+ = \bar{U}^n + \Delta t\,(Q_\text{precip} + Q_\text{subl} - Q_\text{top}^n)`` then enters a backward Euler step of the basal conduction.
A standalone [`SnowModel`](@ref) has no soil, and its basal flux is a prescribed input independent of ``T``: with ``\Lambda = 0`` and ``A = f Q_\text{base}^n``, the step below equals the explicit step, and there is no soil correction.

The basal flux is affine in the snow temperature ``T``, with the soil temperature and all coefficients lagged at ``t^n``:
```math
Q_\text{base}(T) = f \kappa_\text{base} \frac{T_\text{soil}^n - T}{\Delta z_\text{base}} = A - \Lambda T,
```
where
- ``f`` is the snow cover fraction, which turns the flux per unit snow area into a grid-cell mean;
- ``\kappa_\text{base} = (\Delta z_\text{soil} + d_\text{eff}) / (\Delta z_\text{soil}/\kappa_\text{soil} + d_\text{eff}/\kappa_\text{snow})`` (W m⁻¹ K⁻¹) is the thermal conductivity of the snow–soil interface, the harmonic mean of the conductivities of the uppermost soil cell and the pack weighted by their thicknesses, and ``\Delta z_\text{base} = (\Delta z_\text{soil} + d_\text{eff})/2`` is the distance between their midpoints (see [`compute_snow_basal_heat_flux`](@ref));
- ``\Lambda = f \kappa_\text{base} / \Delta z_\text{base}`` (W m⁻² K⁻¹) is the coupling coefficient ``-\partial Q_\text{base}/\partial T``, which enters the diagonal of the implicit step;
- ``A = \Lambda T_\text{soil}^n`` (W m⁻²) is the part of the flux set by the soil, held at ``t^n`` because the soil is solved after the snow.

``\Lambda`` and ``A`` vanish for a pack that is empty at ``t^n``, as the conductive fluxes of the explicit tendency do.
The conduction thickness ``d_\text{eff} = \max(d^+, d_\text{min})`` and the ice heat capacity ``C_i`` are those of the explicit stage ``W^+`` of the snow water equivalent, so that the snowfall of the step counts as part of the pack.

On the frozen branch of the closure, ``T(\bar{U}) = \min\left(\bar{U}/(d_\text{eff} C_i) + \rho_\text{snow} L_{sl}/C_i,\ 0\right)``, so that the backward Euler step ``\bar{U} = \bar{U}^+ + \Delta t\,(A - \Lambda T(\bar{U}))`` is a strictly increasing, piecewise linear equation with the exact solution
```math
T^* = \frac{\bar{U}^+ + d_\text{eff} \rho_\text{snow} L_{sl} + \Delta t A}{d_\text{eff} C_i + \Delta t \Lambda}, \quad
T^{n+1} = \min(T^*, 0), \quad
\bar{U}^{n+1} = \bar{U}^+ + \Delta t\,(A - \Lambda T^{n+1}).
```
The update is conservative: the energy of the pack changes by exactly ``\Delta t`` times the basal flux at ``T^{n+1}``, plus the explicit terms.
Since all coefficients are lagged, the result does not depend on the number of [`Picard`](@ref) iterations.

The soil received the basal flux ``f Q_\text{base}^n`` of ``t^n`` through its top boundary condition in its explicit increment.
In the final iteration, the uppermost soil cell of thickness ``\Delta z`` is therefore corrected by ``-\Delta t\,(f Q_\text{base}^{n+1} - f Q_\text{base}^n)/\Delta z``, with ``f Q_\text{base}^{n+1} = A - \Lambda T^{n+1}``, and `snow_basal_heat_flux` and `soil_heat_flux` are updated to the basal flux applied in the step (see [`compute_implicit_snow_basal_flux_correction!`](@ref)); `snow_surface_heat_flux` is not changed.
The snow is solved before the soil, which then carries the correction into its explicit stage, so that the snow–soil column changes its energy by exactly ``\Delta t`` times the flux ``(1 - f) G^{sf} + f Q_\text{top}^n`` of the surface energy balance, plus the precipitation and sublimation terms, and the skin energy balance holds with the stored fluxes.
The snow energy is solved before the meltwater drainage in one [`BlockOperator`](@ref), so that the drainage sees the ice content of ``\bar{U}^{n+1}`` (see [Implicit meltwater drainage](@ref)).

The explicit snow-top flux keeps a stability limit of its own, set by the sensitivity ``\partial Q_\text{top}/\partial T`` of the demand, i.e. the conduction through the upper half of the pack in series with the sensitivity of the radiative and turbulent fluxes to the skin temperature.
The implicit basal conduction damps the step, and the step is stable at any ``\Delta t`` where ``\partial Q_\text{top}/\partial T \le \Lambda``.
The soil temperature is lagged, so large steps damp the response of the snow temperature to the soil.

```@docs; canonical = false
varname(::SnowEnergyTemperatureClosure)

implicit_operator(snow::SingleLayerSnow, state, grid, ::Val{:snow_energy})

linearize!(operator::DiagonalOperator, rhs, state, grid, snow::SingleLayerSnow, soil::Optional{AbstractSoil}, constants::PhysicalConstants, explicit_stages::NamedTuple, Δt, ::Iteration{:snow_energy})

implicit_update!(state, grid, snow::SingleLayerSnow, soil::Optional{AbstractSoil}, constants::PhysicalConstants, operator::DiagonalOperator, explicit_stages::NamedTuple, Δt, ::Iteration{:snow_energy})

compute_implicit_snow_heat_conduction_coefficients

compute_implicit_snow_heat_conduction_thickness

compute_implicit_snow_energy_coefficients!

compute_implicit_snow_energy_update!

compute_implicit_snow_basal_flux_correction!
```
