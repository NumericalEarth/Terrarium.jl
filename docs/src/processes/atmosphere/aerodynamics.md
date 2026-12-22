```@meta
CurrentModule = Terrarium
```

```@setup aerodynamics
using Terrarium
using InteractiveUtils
```

# Aerodynamics

!!! warning
    This page is a work in progress. If you have any questions or notice any errors, please [raise an issue](https://github.com/NumericalEarth/Terrarium.jl/issues).

## Overview

Aerodynamic processes govern the turbulent exchange of heat, water vapor, and momentum between the land surface and the overlying atmosphere. Surface fluxes are often approximated by assuming that the turbulent eddies act like a diffusive process with an effective resistance $r_a$ (s/m),
```math
\begin{equation}
\text{Flux} = \frac{\Delta X}{r_a}
\end{equation}
```
where $\Delta X$ is the gradient of the transported quantity (temperature, specific humidity, etc.) between the surface and the reference height. $r_a$ is typically referred to as *aerodynamic resistance* and can be equivalently formulated as a conductance $g_a = r_a^{-1}$ (s/m). This resistance term constitutes a key constraint on energy and water exchange between the atmosphere and the land surface. It can be related to the near-surface wind speed $V_a$ via the bulk drag coefficient $C_h$,
```math
\begin{equation}
r_a = \frac{1}{C_h V_a}.
\end{equation}
```
The drag coefficient $C_h$ absorbs the effects of surface roughness, the height of the reference level, and in more sophisticated schemes, the atmospheric stability of the boundary layer. In neutral conditions over smooth surfaces, typical values are $C_h \approx 10^{-3}$ to
$5 \times 10^{-3}$.

In Terrarium, wind speed is typically clipped to a small positive minimum $V_{\min}$ (see [`PrescribedAtmosphere`](@ref)) to prevent division by zero in calm conditions.

## Implementations

### Constant aerodynamics

In the simplest case, we can treat $C_h$ as a parameter that is invariant in space and time. This typically does not result in very realistic predictions of surface energy and water fluxes but can be a suitable approximation for idealized simulations and testing.

```@docs; canonical = false
ConstantAerodynamics
```

### Prescribed aerodynamic resistance

The aerodynamic resistance $r_a$ can instead be an input field, set by a coupler or read from data. In a coupled simulation, this allows the surface-layer scheme of the atmosphere model, which already accounts for stability and roughness, to determine the resistance seen by the land. The resistance is the same for all surface tiles, does not depend on the skin temperature, and is not bounded from below: a zero input gives infinite fluxes, so every land point must be filled. The ground-to-canopy resistance of [`PALADYNCanopyEvapotranspiration`](@ref) does not use this input.

```@docs; canonical = false
PrescribedAerodynamicResistance
```

### Bulk Richardson number aerodynamics

[`BulkRichardsonAerodynamics`](@ref) computes the exchange coefficient from a log-law neutral exchange coefficient $C_{hn}$ based on the roughness lengths of an [`AbstractSurfaceRoughness`](@ref) (see [Surface roughness](@ref surface_roughness_page)),

```math
\begin{equation}
C_{hn} = \frac{\kappa^2}{\ln(z_m / z_{0m}) \ln(z_h / z_{0h})},
\end{equation}
```

with the von Karman constant $\kappa$, the roughness lengths for momentum $z_{0m}$ and heat $z_{0h}$, and the effective heights $z_x = \max(z_{\text{ref}} - d, 10 z_{0x})$ above the displacement height $d$, and a correction for the stability of the surface layer based on the bulk Richardson number

```math
\begin{equation}
Ri = \frac{g z_m (\theta_{va} - \theta_{vs})}{\theta_{va} V_a^2}, \qquad \theta_{va} = T_a^K (1 + \epsilon q_a), \qquad \theta_{vs} = T_s^K (1 + \epsilon q_{\text{sat}}(T_s)),
\end{equation}
```

which is positive for a stable stratification. The reference height $z_{\text{ref}}$ is the `altitude` of the [`PrescribedAtmosphere`](@ref), $T_a^K$ and $T_s^K$ are the air and skin temperatures in Kelvin, $q_a$ is the specific humidity of the air, $q_{\text{sat}}(T_s)$ the saturation specific humidity at the skin temperature, $\epsilon = R_v/R_d - 1 \approx 0.61$, and $V_a$ is the wind speed including its lower bound. The virtual temperatures are computed with `Thermodynamics.virtual_temperature`; since the air temperature input is taken as a potential temperature referenced to the surface (in the coupling with SpeedyWeather.jl, its `surface_air_temperature`) and the skin is at the surface, they are virtual potential temperatures referenced to the surface. The surface is assumed to be saturated on all tiles. This overestimates the surface humidity, and therefore the buoyancy, over dry surfaces, and it makes $Ri < 0$ at equal skin and air temperatures under unsaturated air. The exchange coefficient is

```math
\begin{equation}
C_h = \max(C_{h,\min}, C_{hn} F(Ri)),
\end{equation}
```

where the stability factor $F$ comes from the `stability_function` and $C_{h,\min}$ is the `minimum_exchange_coefficient` (default $10^{-5}$, the `drag_min` of SpeedyWeather's `BulkRichardsonDrag`), which keeps the aerodynamic resistance finite when $F$ vanishes. The default [`PiecewiseStabilityFunction`](@ref) is piecewise in the sign of $Ri$,

```math
\begin{equation}
F(Ri, C_{hn}) = F_u(\min(Ri, 0), C_{hn}) F_s(\max(Ri, 0)),
\end{equation}
```

with an unstable branch $F_u \ge 1$ and a stable branch $F_s \le 1$, so that any unstable function can be combined with any stable function. Both are evaluated at the limited argument, so that the product is branch-free, $F_u = 1$ for a stable stratification, and $F_s = 1$ for an unstable one. With the defaults, the scheme follows PALADYN ([willeitPALADYNV10Comprehensive2016](@cite)) and the land component of CLIMBER-X ([willeitEarthSystemModel2022](@cite)).

Differences from CLIMBER-X, which uses 100 m in $Ri$ and 50 m in $C_{hn}$ (`climber-x` commit `8914c70`): the reference height of the atmosphere is used for both, so that for the default of 10 m, $Ri$ is a tenth of the CLIMBER-X value for the same temperature difference and wind.
Since $Ri \propto z_{\text{ref}}$, the linear unstable function (see below) depends only on the product of its factor $f_u$ and $z_{\text{ref}}$; its default $f_u = 20$ reproduces CLIMBER-X's $f_u = 2$ at 100 m for the default reference height of 10 m.
The defaults of the coefficient $b$ of the square-root unstable function ($b = 24.5$ from the PALADYN paper) and of the critical Richardson number $Ri_c$ of the quadratic cutoff stable function ($Ri_c = 1$, from [friersonGrayRadiationAquaplanetMoist2006](@cite), where $Ri$ refers to the lowest model level) are not rescaled.

All parameters of the stability functions are empirical: they were determined for a particular forcing reference height and may need to be recalibrated when the `altitude` of the atmosphere, i.e. the height of the forcing, differs from it. There is no wind offset in $Ri$ other than the lower bound on the wind speed. There are no clamps on $Ri$ or $r_a$, and $C_h$ is bounded only by $C_{h,\min}$.

The skin temperature is read from the surface tile, so the sensible heat flux depends on the stability at the candidate skin temperature within the skin temperature solve. The evapotranspiration and sublimation conductances are not stored but evaluated from the same aerodynamic resistance at the candidate skin temperature, so that the latent and sensible heat fluxes use the same $r_a$ within the solve and at the solved skin temperature.

```@docs; canonical = false
BulkRichardsonAerodynamics
PiecewiseStabilityFunction
```

#### Unstable stability functions

```math
\begin{equation}
F_u^{\text{sqrt}} = 1 + b \left(\sqrt{-C_{hn} Ri + \epsilon^2} - \epsilon\right), \qquad F_u^{\text{lin}} = 1 - f_u Ri, \qquad
F_u^{\text{Louis}} = 1 - \frac{3 b\, Ri}{1 + C \sqrt{-Ri}} \qquad (Ri < 0)
\end{equation}
```

with the regularization $\epsilon$ of the square-root form (default $10^{-4}$) and $C = 3 b c\, \kappa^2 \sqrt{1 + z_{\text{ref}}/z_{0m}} / [\ln(1 + z_{\text{ref}}/z_{0m})]^2$ for the Louis et al. (1982) form ([louisShortHistoryPBL1982](@cite), as stated in [beljaarsParametrizationPlanetaryBoundary1992](@cite), Eq. 111). The square-root and Louis forms have a free-convection limit: for large $|Ri|$, $F_u \propto 1/V_a$, so the exchange $C_h V_a$ does not depend on the wind speed. The linear form has none: $C_h V_a \propto 1/V_a$ grows without bound at low wind speeds. Without regularization ($\epsilon = 0$, PALADYN Eq. 28), the square-root form has an infinite slope at $Ri = 0$, which carries over to the latent heat flux and $r_a$ near neutral stratification and slows the skin temperature solve; with $\epsilon > 0$ the slope at $Ri = 0$ is $b C_{hn}/(2\epsilon)$, and with the default $F_u$ is at most about 0.2 % smaller than without regularization (for $b = 24.5$ and $C_{hn} = 2.6 \times 10^{-3}$).

```@docs; canonical = false
SquareRootUnstableFunction
```

```@docs; canonical = false
LinearUnstableFunction
```

```@docs; canonical = false
LouisUnstableFunction
```

#### Stable stability functions

```math
\begin{equation}
F_s^{\text{none}} = 1, \qquad
F_s^{\text{inv}} = \frac{1}{1 + f_s Ri}, \qquad
F_s^{\text{quad}} = \left(1 - \frac{\min(Ri, Ri_c)}{Ri_c}\right)^2, \qquad
F_s^{\text{Louis}} = \frac{1}{1 + 3 b\, Ri \sqrt{1 + d\, Ri}} \qquad (Ri \ge 0)
\end{equation}
```

The Louis et al. (1982) form ([beljaarsParametrizationPlanetaryBoundary1992](@cite), Eq. 113) has a long tail and never vanishes, whereas the quadratic cutoff decouples the surface from the atmosphere for $Ri \ge Ri_c$, apart from $C_{h,\min}$.

!!! warning
    Neither [`InverseLinearStableFunction`](@ref) nor [`QuadraticCutoffStableFunction`](@ref) has a value tied to the definition of $Ri$ used here, which is proportional to the reference height. The default $f_s = 1$ of the inverse-linear form is not a published value but a moderate choice from idealized single-column diagnostics. With the quadratic cutoff, the exchange coefficient drops to $C_{h,\min}$ for $Ri \ge Ri_c$, and the sensible heat flux at fixed wind speed, $\propto \Delta T (1 - Ri/Ri_c)^2$ with $Ri \propto \Delta T$, decreases as the surface cools for $Ri_c/3 < Ri < Ri_c$. The skin temperature residual is then not monotonic and can have several roots, and the default Newton solver of [`ImplicitSkinTemperature`](@ref), which does not bracket the root, can fail to converge or converge to an unphysical skin temperature, notably over cold snow; such cases are recorded as broken in the tests. The inverse-linear form does not have this problem, since its flux does not decrease with $\Delta T$. The constants of the Louis functions were fitted for the bulk Richardson number to the lowest level of the ECMWF model and are not rescaled either.

```@docs; canonical = false
NoStableCorrection
```

```@docs; canonical = false
InverseLinearStableFunction
```

```@docs; canonical = false
QuadraticCutoffStableFunction
```

```@docs; canonical = false
LouisStableFunction
```

## Methods

```@docs; canonical = false
reference_height
aerodynamic_resistance(i, j, grid, fields, constants::PhysicalConstants, atmos::PrescribedAtmosphere)
```

## Kernel functions

```@docs; canonical = false
drag_coefficient
compute_aerodynamic_resistance
compute_bulk_richardson_number
stability_factor
unstable_factor
stable_factor
```
