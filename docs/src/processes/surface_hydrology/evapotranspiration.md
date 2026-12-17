# Evapotranspiration

```@meta
CurrentModule = Terrarium
```

```@setup ET
using Terrarium
using InteractiveUtils
```

!!! warning
    This page is a work in progress. If you have any questions or notice any errors, please [raise an issue](https://github.com/NumericalEarth/Terrarium.jl/issues).

## Overview

Evapotranspiration ($\text{ET}$) (m/s) is the combined process of water evaporation from soil and open water surfaces, evaporation of water intercepted by the canopy, and transpiration through leaf stomata. These processes remove water from the surface, driving latent heat flux and competing with sensible heat and ground heat fluxes in the surface energy balance.

All evapotranspiration pathways are primarily driven by the **vapor pressure difference** or **specific humidity difference** at the surface $\Delta q = q_{\text{sat}}(T_s) - q_a$, where $q_{\text{sat}}(T_s)$ is the saturation specific humidity at surface temperature $T_s$ (kg/kg) and $q_a$ is the atmospheric specific humidity (kg/kg) at a particular reference height.

Each pathway is also modulated by **aerodynamic resistance**(s) $r_a$ (s/m) (between surface and atmosphere) and possibly **stomatal resistance** $r_s$ (s/m) (in the case of transpiration).

```@docs; canonical = false
AbstractEvapotranspiration
```

```@example ET
subtypes(Terrarium.AbstractEvapotranspiration)
```

## Flux conventions: kinematic humidity vs. liquid water mass

Evapotranspiration computations involve (at least) three different physical domains, each with its own natural units:
the **atmosphere** (humidity fluxes), the **surface energy balance** (energy fluxes), and **soil hydrology** (water mass fluxes). To maintain clarity and prevent unit errors, Terrarium distinguishes between **kinematic humidity fluxes** $Q_h$ used in the calculation of the energy budget and **liquid water mass fluxes** $E$ that drive the hydrological state of the land surface.

### Kinematic humidity flux $Q_h$

The **kinematic humidity flux** $Q_h$ [m/s] represents the transport of water vapor through the air, scaled by air density:

```math
\begin{equation}
Q_h = \Delta q \cdot g \quad \text{[m/s]},
\end{equation}
```

where $\Delta q$ (kg/kg) is the specific humidity difference and $g$ (m/s) is the vapor conductance.

### Liquid water mass flux $E$

The **liquid water mass flux** $E$ (m/s) represents the equivalent flux of liquid water that would produce the same mass transfer:

```math
\begin{equation}
E = Q_h \cdot \frac{\rho_a}{\rho_w} \quad \text{[m/s]},
\end{equation}
```

where $\rho_a$ (kg/m³) is air density and $\rho_w$ (kg/m³) is liquid water density.

### Why the distinction matters

The ratio $\rho_a / \rho_w \approx 1.2 / 1000 \approx 1.2 \times 10^{-3}$ means that a kinematic humidity flux of $Q_h = 10^{-5}$ m/s corresponds to a liquid water flux of only $E \approx 1.2 \times 10^{-8}$ m/s. This scaling is critical for:

1. **Energy balance consistency**: The SEB uses $Q_h$ to compute latent heat ($LE = \rho_a L Q_h$)
2. **Hydrology consistency**: Soil moisture budgets use $E$ as a water loss term
3. **Mass conservation**: The same physical process must remove the same mass from both atmosphere and soil

### Summary

| Flux type | Symbol | Units | Used in | Computed by |
|-----------|--------|-------|---------|-------------|
| Kinematic humidity | $Q_h$ | m/s | Surface energy balance | `humidity_flux`, `compute_surface_humidity_flux` |
| Liquid water mass | $E$ | m/s | Soil hydrology | `compute_evapotranspiration_fluxes!` (rescales $Q_h$) |
| Latent heat | $LE$ | W/m² | Surface energy balance | `compute_latent_heat_flux` (uses $Q_h$) |

---

## Bare ground evaporation

```@docs; canonical = false
BareGroundEvaporation
```

```@example ET
variables(BareGroundEvaporation(Float32))
```

## Vegetated land evapotranspiration

```@docs; canonical = false
PALADYNCanopyEvapotranspiration
```

```@example ET
variables(PALADYNCanopyEvapotranspiration(Float32))
```

### Evaporation from the canopy

Canopy evaporation of intercepted water $E_{\text{can}}$ (liquid water flux, m/s) depends on the saturation state of the canopy (fraction of leaves wet). The underlying **kinematic humidity flux** $Q_{h,\text{can}}$ is:

```math
\begin{equation}
Q_{h,\text{can}} = f_{\text{can}} \frac{\Delta q}{r_a} \quad \text{[m/s]},
\end{equation}
```

where $f_{\text{can}}$ is the canopy saturation fraction (0 = dry, 1 = saturated) (-) and $\Delta q$ is the specific humidity difference (kg vapor/kg air).

When $f_{\text{can}} = 0$ (completely dry canopy), $Q_{h,\text{can}} = 0$. When $f_{\text{can}} = 1$ (wet canopy), evaporation proceeds at the potential rate.

The canopy evaporation vapor conductance is computed as
```math
\begin{equation}
g_{\text{can}} = \frac{f_{\text{can}}}{r_a} \quad \text{[m/s]},
\end{equation}
```
so that $Q_{h,\text{can}} = g_{\text{can}} \cdot \Delta q$.

The **liquid water flux** $E_{\text{can}}$ is then obtained by rescaling:
```math
\begin{equation}
E_{\text{can}} = Q_{h,\text{can}} \cdot \frac{\rho_a}{\rho_w} \quad \text{[m/s]}.
\end{equation}
```

### Ground evaporation

Evaporation from exposed soil or under-canopy surfaces $E_{\text{ground}}$ (liquid water flux, m/s) is limited by soil water availability. The underlying **kinematic humidity flux** $Q_{h,\text{ground}}$ is:

```math
\begin{equation}
Q_{h,\text{ground}} = \beta \frac{\Delta q}{r_a + r_e} \quad \text{[m/s]},
\end{equation}
```

where $\beta$ is the ground evaporation resistance factor (0 to 1) (-), $r_a$ is aerodynamic resistance (s/m), and $r_e$ is the aerodynamic resistance between ground and canopy (s/m).

The humidity difference of the ground evaporation is blended with the canopy cover fraction $f_v = 1 - \exp(-\text{LAI} - \text{SAI})$, which also scales $r_e$,

```math
\begin{equation}
\Delta q_g = f_v \, \Delta q(T_g) + (1 - f_v) \, \Delta q(T_s),
\end{equation}
```

with the ground temperature $T_g$ (top soil or snow layer) under the canopy and the skin temperature $T_s$ where there is none. Without canopy ($f_v = 0$), the ground evaporation equals that of [`BareGroundEvaporation`](@ref) with the same resistance factor $\beta$; under a dense canopy ($f_v \to 1$), it approaches the PALADYN form, which uses $\Delta q(T_g)$ throughout. The blending is a Terrarium modification: since $T_g$ is fixed during the skin temperature solve, $\Delta q(T_g)$ without canopy would leave the ground evaporation growing with the conductance at the candidate skin temperature, without a counterpart that limits it, which can prevent the solve from converging with [`BulkRichardsonAerodynamics`](@ref) at low wind speeds.

The ground evaporation vapor conductance is computed as
```math
\begin{equation}
g_{\text{ground}} = \frac{\beta}{r_a + r_e} \quad \text{[m/s]},
\end{equation}
```
so that $Q_{h,\text{ground}} = g_{\text{ground}} \cdot \Delta q$.

The **liquid water flux** $E_{\text{ground}}$ is then:
```math
\begin{equation}
E_{\text{ground}} = Q_{h,\text{ground}} \cdot \frac{\rho_a}{\rho_w} \quad \text{[m/s]}.
\end{equation}
```

The resistance factor $\beta$ is computed from soil moisture in the upper layer: $\beta = 1$ when soil is wet (at field capacity) and $\beta \to 0$ as soil dries.

### Transpiration

Plant transpiration occurs through stomata and is controlled by stomatal conductance. The kinematic humidity flux for transpiration $Q_{h,\text{trp}}$ is:

```math
\begin{equation}
Q_{h,\text{trp}} = \frac{\Delta q}{r_a + r_s} \quad \text{[m/s]},
\end{equation}
```

where $r_s = 1 / g_w$ is the stomatal resistance (s/m) and $g_w$ is the stomatal conductance (m/s) (computed from photosynthesis; see [Stomatal conductance](@ref)).

The transpiration vapor conductance is computed as
```math
\begin{equation}
g_{\text{trp}} = \frac{1}{r_a + r_s} \quad \text{[m/s]},
\end{equation}
```
so that $Q_{h,\text{trp}} = g_{\text{trp}} \cdot \Delta q$.

The **liquid water flux** $E_{\text{trp}}$ is then:
```math
\begin{equation}
E_{\text{trp}} = Q_{h,\text{trp}} \cdot \frac{\rho_a}{\rho_w} \quad \text{[m/s]}.
\end{equation}
```

High stomatal conductance (when photosynthetically active) leads to low stomatal resistance and high transpiration. This creates a strong coupling between carbon uptake (photosynthesis) and water loss (transpiration).

### Total evapotranspiration

The PALADYN approach combines all three pathways in parallel. The **total kinematic humidity flux** is:

```math
\begin{equation}
Q_{h,\text{total}} = Q_{h,\text{can}} + Q_{h,\text{ground}} + Q_{h,\text{trp}} \quad \text{[m/s]},
\end{equation}
```

which is converted to **latent heat flux** for the surface energy balance:
```math
\begin{equation}
LE = \rho_a \, L_v \, Q_{h,\text{total}} \quad \text{[W/m²]},
\end{equation}
```

where $L_v$ is the latent heat of vaporization (J/kg).

The **total liquid water flux** (sum of component liquid water fluxes) is used as a source/sink in soil hydrology:
```math
\begin{equation}
E_{\text{total}} = E_{\text{can}} + E_{\text{ground}} + E_{\text{trp}} \quad \text{[m/s]}.
\end{equation}
```

## Evaporation flux computation

All evapotranspiration pathways share a unified functional form for the **kinematic humidity flux**:

```math
\begin{equation}
Q_h = \Delta q \cdot g \quad \text{[m/s]},
\end{equation}
```

where $\Delta q$ [kg/kg] is the specific humidity difference and $g$ [m/s] is the vapor conductance specific to each pathway. The unified function `humidity_flux` handles all three pathways:

```@docs; canonical = false
humidity_flux
```

**Note**: The function returns $Q_h$ (kinematic humidity flux). To obtain the liquid water mass flux $E$ for soil hydrology, multiply by the density ratio $\rho_a/\rho_w$ as shown in the equations above.

## Conductance functions

The vapor conductances for each pathway are not stored. They are evaluated wherever they are used (see [`compute_evapotranspiration_conductances`](@ref)), from the factors that do not depend on the aerodynamic resistance and from the aerodynamic resistance $r_a$ of the aerodynamics scheme of the atmosphere (see [Aerodynamics](@ref)) at the current skin temperature of the tile. With [`BulkRichardsonAerodynamics`](@ref), $r_a$ depends on the skin temperature, so that within the surface energy balance solve the humidity fluxes and the sensible heat flux use the same $r_a$ at the candidate skin temperature, and the fluxes recomputed after the solve use the solved skin temperature. The factors are the ground evaporation resistance factor $\beta$, the canopy saturation fraction $f_{\text{can}}$, the stomatal conductance $g_w$, and the ground to canopy aerodynamic resistance. Only $\beta$, which requires the soil, is stored as the auxiliary field `ground_evaporation_resistance_factor`, during the `compute_auxiliary!` pass. The other factors are read from the fields of the canopy interception and the vegetation, which the evapotranspiration scheme declares as inputs.

### Transpiration conductance

```@docs; canonical = false
transpiration_conductance
```

### Canopy evaporation conductance

```@docs; canonical = false
canopy_evaporation_conductance
```

### Ground evaporation conductance

```@docs; canonical = false
ground_evaporation_conductance
```

### Canopy cover fraction

```@docs; canonical = false
canopy_cover_fraction
```

## Ground resistance parameterizations

The ground evaporation resistance factor $\beta$ is computed from soil moisture using parameterizations of `AbstractGroundEvaporationResistanceFactor`:

```@docs; canonical = false
ConstantEvaporationResistanceFactor
```

```@docs; canonical = false
SoilMoistureResistanceFactor
```

```@docs; canonical = false
ground_evaporation_resistance_factor
```

## Process interface

```@docs; canonical = false
compute_auxiliary!(state, grid, ::BareGroundEvaporation, ::NoCanopyInterception, ::PhysicalConstants, ::AbstractAtmosphere, ::Optional{AbstractSoil}, ::Optional{AbstractSnow})
```

```@docs; canonical = false
compute_auxiliary!(state, grid, ::PALADYNCanopyEvapotranspiration, ::AbstractCanopyInterception, ::PhysicalConstants, ::AbstractAtmosphere, ::AbstractSoil, ::AbstractVegetation, args...)
```

## Snow-covered and snow-free surface tiles

With a snow component, each grid cell is split into a snow-free and a snow-covered surface tile (see [Surface energy balance](@ref surface_energy_balance_docs)).
Evapotranspiration belongs to the snow-free tile: its fluxes are computed in the `snow_free` namespace, per unit snow-free area and at the snow-free skin temperature $T_s^{sf}$, without any snow-cover scaling, while its resistance factor, which depends on neither the snow cover nor the skin temperature, stays at the root.
The variables of each tile are declared by the methods of `variables(tile, evtr)`, and the root variables `variables(evtr)` include the fluxes of the snow-free tile as their grid-cell values.
The snow-covered tile sublimates instead, as a saturated surface at the snow-covered skin temperature $T_s^{sn}$,

```math
E_{\text{subl}} = \frac{\rho_a}{\rho_w} \frac{\Delta q(T_s^{sn})}{r_a},
```

at the rate $E_{\text{subl}}$ per unit snow-covered area stored in `snow => sublimation`, where $\Delta q$ is taken over ice for a sub-freezing surface and the vapor conductance $1 / r_a$ is evaluated at the skin temperature of the tile like the conductances of the snow-free tile (see [`compute_sublimation_conductance`](@ref)).
Each evapotranspiration scheme computes the sublimation of the snow-covered tile with its own method, but since the snow surface is saturated and buries the vegetation, the rate is currently the same for both schemes; the tiled surface energy balance recomputes it at the solved skin temperature of the snow-covered tile.
The root flux fields keep their names and hold the grid-cell means read by the soil, canopy, and snow processes, formed by the surface tile aggregation: the evapotranspiration fluxes as $(1 - f_{\text{snow}})\, E^{sf}$ and the root `sublimation` as $f_{\text{snow}}\, E_{\text{subl}}$.
The latent heat flux of each tile is that of its own water flux, $LE^{sf} = \rho_w L_{lv} E^{sf}$ and $LE^{sn} = \rho_w L_{sg} E_{\text{subl}}$, and the grid-cell latent heat flux is their area-weighted mean,
```math
LE = \rho_w \left[(1 - f_{\text{snow}})\, L_{lv}\, E^{sf} + f_{\text{snow}}\, L_{sg}\, E_{\text{subl}}\right].
```
The evapotranspiration of each tile per unit tile area can be diagnosed with `diagnose_evaporation_flux(state, model, tile)` for the [`SnowFree`](@ref) and [`SnowCovered`](@ref) markers, while `diagnose_evaporation_flux(state, model)` without a marker returns the grid-cell mean, with or without snow.

```@docs; canonical = false
variables(::SnowFree, ::BareGroundEvaporation)
variables(::SnowFree, ::PALADYNCanopyEvapotranspiration)
variables(::SnowCovered, ::AbstractEvapotranspiration)
variables(tile::AbstractSurfaceTile, hydrology::SurfaceHydrology)
variables(hydrology::SurfaceHydrology, ::AbstractSnow)
compute_auxiliary!(state, grid, hydrology::SurfaceHydrology, constants::PhysicalConstants, atmos::AbstractAtmosphere, soil::Optional{AbstractSoil}, vegetation::Optional{AbstractVegetation}, snow::Optional{AbstractSnow}, args...)
compute_evapotranspiration!
compute_auxiliary!(state, grid, tile::SnowFree, evaporation::BareGroundEvaporation, ::NoCanopyInterception, constants::PhysicalConstants, atmos::AbstractAtmosphere, soil::Optional{AbstractSoil})
compute_auxiliary!(state, grid, tile::SnowFree, evapotranspiration::PALADYNCanopyEvapotranspiration, interception::AbstractCanopyInterception, constants::PhysicalConstants, atmos::AbstractAtmosphere, soil::AbstractSoil, vegetation::AbstractVegetation)
compute_auxiliary!(state, grid, tile::SnowCovered, evaporation::BareGroundEvaporation, ::NoCanopyInterception, constants::PhysicalConstants, atmos::AbstractAtmosphere, soil::Optional{AbstractSoil})
compute_auxiliary!(state, grid, tile::SnowCovered, evapotranspiration::PALADYNCanopyEvapotranspiration, interception::AbstractCanopyInterception, constants::PhysicalConstants, atmos::AbstractAtmosphere, soil::AbstractSoil, vegetation::AbstractVegetation)
compute_grid_evapotranspiration!
compute_grid_sublimation!
total_evapotranspiration_flux
```

## Coupling to soil hydrology

Subtypes of `AbstractEvapotranpsiration` automatically inherit a default implementation of the [`forcing`](@ref) interface for [`SoilHydrology`](@ref), which computes the contribution of ET to the soil moisture tendency of the uppermost soil layer using [`ground_evapotranspiration_flux`](@ref).

```@docs; canonical = false
forcing(i, j, k, grid, clock, fields, evapotranspiration::AbstractEvapotranspiration, ::AbstractSoilHydrology, args...)
```

## Kernel functions

```@docs; canonical = false
ground_evapotranspiration_flux
```

```@docs; canonical = false
compute_surface_humidity_flux
```

```@docs; canonical = false
compute_surface_humidity_fluxes
```

```@docs; canonical = false
compute_evapotranspiration_conductances
compute_ground_evaporation_resistance_factor!
```

```@docs; canonical = false
compute_evapotranspiration_fluxes!
```

```@docs; canonical = false
compute_sublimation_conductance
compute_sublimation_flux
compute_sublimation!
```
