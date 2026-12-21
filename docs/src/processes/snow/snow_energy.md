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

compute_snow_interface_fluxes!

compute_snow_grid_surface_heat_flux!

compute_snow_top_fluxes!
```
