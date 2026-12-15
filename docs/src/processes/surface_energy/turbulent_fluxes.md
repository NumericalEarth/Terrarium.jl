# Turbulent fluxes

```@meta
CurrentModule = Terrarium
```

!!! warning
    This page is a work in progress. If you have any questions or notice any errors, please [raise an issue](https://github.com/NumericalEarth/Terrarium.jl/issues).

## Overview

Turbulent motion in the atmosphere transports heat away from the surface. Two primary mechanisms are involved: the **sensible heat flux** due to the temperature gradient between the atmosphere and land surface, and the **latent heat flux** (from evaporation, transpiration, and sublimation).

The surface energy budget partitioning strongly depends on the strength of these fluxes:
- Strong winds and atmospheric instability → large turbulent fluxes
- Calm conditions and stable boundary layer → weak turbulent fluxes

The coupling between the turbulent fluxes and atmospheric conditions are primarily captured through aerodynamic resistance (or equivalently conductance) terms that approximate the instantaneous resistance of the land surface to energy losses due to turbulent effects.

## Implementations

```@docs; canonical = false
PrescribedTurbulentFluxes
```

```@docs; canonical = false
DiagnosedTurbulentFluxes
```

### Sensible heat flux

Sensible heat is transported by the mean wind and turbulent eddies using bulk aerodynamic theory:

```math
\begin{equation}
H = c_a \rho_a \frac{\Delta T}{r_a}
\end{equation}
```

where $c_a$ is the specific heat capacity of moist air (J/kg/K) and $\rho_a$ is the moist air density (kg/m³), both computed dynamically based on the local atmosphere state using `Thermodynamics.jl`. $\Delta T = T_s - T_a$ is the temperature difference (K) (positive if surface warmer than air), and $r_a$ is the aerodynamic resistance (s/m), computed by the aerodynamics scheme of the atmosphere (see [Aerodynamics](@ref)). With [`BulkRichardsonAerodynamics`](@ref), $r_a$ depends on the skin temperature, so the sensible heat flux is evaluated at the candidate skin temperature within the skin temperature solve, whereas the evapotranspiration and sublimation conductances, which also contain $r_a$, are held fixed during the solve. $H$ is **positive when surface is warmer than air** (heat flows upward), and **negative when surface is cooler** (heat flows downward).


### Latent heat flux

Evaporation and sublimation remove heat from the surface through the latent heat pathway. It is driven by the specific humidity difference $\Delta q$ (kg/kg), equivalent with the vapor pressure difference $\Delta e$ (Pa), between the surface and atmosphere.  Under the typical assumption that the land surface is saturated (see e.g. [zhouPhysicalBasisEp2024](@cite)), the vapor pressure difference is computed as:

```math
\begin{equation}
\Delta e = e_s - e_a = e_{\text{sat}}(T_s) - e_a(q_a, p)
\end{equation}
```

with $T_s$ the skin temperature. The specific humidity difference $\Delta q$ is 

```math
\begin{equation}
\Delta q = q_s - q_a = q_{\text{sat}}(T_s) - q_a
\end{equation}
```
with $q_{\text{sat}}$ the saturation specific humidity at the surface temperature and $q_a$ the specific humidity of the atmosphere. 

The latent heat flux is then computed as:

```math
\begin{equation}
LE = L \rho_a \frac{\Delta q}{r_a}
\end{equation}
```

where $L$ is the latent heat of vaporization or sublimation (J/kg). $LE$ represents energy lost due to evaporation, transpiration, or sublimation. While negative values of $LE$ are theoretically possible when $\Delta q$ is negative, condensation is currently neglected so mass will not be conserved under such conditions.

The latent heat flux is directly tied to:
- **Vegetation**: Transpiration through stomata (see [Photosynthesis](@ref))
- **Soil moisture**: Availability of water for evaporation (see [Soil hydrology](@ref))
- **Surface roughness**: Vegetation height affects aerodynamic properties

## Diagnosed turbulent fluxes

```@docs; canonical = false
DiagnosedTurbulentFluxes
```

## Prescribed turbulent fluxes

```@docs; canonical = false
PrescribedTurbulentFluxes
```

## Process interface

```@docs; canonical = false
compute_auxiliary!(state, grid, tur::DiagnosedTurbulentFluxes, seb::AbstractSurfaceEnergyBalance, constants::PhysicalConstants, atmos::AbstractAtmosphere, args...)
```

## Methods

### Sensible heat flux

```@docs; canonical = false
compute_sensible_heat_flux
```

### Latent heat flux

The latent heat flux is computed via a unified interface for both standalone flux calculations as well as coupling with [`evapotranpsiration`](@ref "Evapotranspiration"):

```@docs; canonical = false
compute_latent_heat_flux(i, j, grid, fields, tur::DiagnosedTurbulentFluxes, skinT::AbstractSkinTemperature, constants::PhysicalConstants, atmos::AbstractAtmosphere, surface_hydrology::Optional{AbstractSurfaceHydrology}, args...)
compute_latent_heat_flux(::DiagnosedTurbulentFluxes, Q_h, ρₐ, L)
```

With snow, the latent heat flux is computed per surface tile, as the evapotranspiration flux on the snow-free tile and the sublimation flux on the snow-covered tile, each at the skin temperature of the tile; the grid-cell latent heat flux is their area-weighted mean, formed by the aggregation of [`solve_surface_energy_balance!`](@ref):

```@docs; canonical = false
compute_latent_heat_flux(i, j, grid, fields, ::SnowFree, tur::DiagnosedTurbulentFluxes{NF}, skinT::AbstractSkinTemperature, constants::PhysicalConstants, atmos::AbstractAtmosphere, surface_hydrology::Optional{AbstractSurfaceHydrology}, snow::Optional{AbstractSnow}) where {NF}
compute_latent_heat_flux(i, j, grid, fields, ::SnowCovered, tur::DiagnosedTurbulentFluxes{NF}, skinT::AbstractSkinTemperature, constants::PhysicalConstants, atmos::AbstractAtmosphere, surface_hydrology::Optional{AbstractSurfaceHydrology}, snow::AbstractSnow) where {NF}
```

```@docs; canonical = false
vapor_pressure_difference
```

```@docs; canonical = false
specific_humidity_difference
```

## Kernel functions

The fused surface-energy-balance kernels store the turbulent fluxes of each surface tile through [`compute_turbulent_fluxes!`](@ref): the [`DiagnosedTurbulentFluxes`](@ref) variant computes and stores the sensible and latent heat fluxes, while the [`PrescribedTurbulentFluxes`](@ref) variant is a no-op because the fluxes are supplied as input fields. The standalone `compute_auxiliary!` launch above operates on the grid-cell state and is valid only without snow.

```@docs; canonical = false
compute_turbulent_fluxes!
```

```@docs; canonical = false
compute_vapor_pressure_difference(i, j, grid, fields, atmos::AbstractAtmosphere, c::PhysicalConstants, Ts)
```

```@docs; canonical = false
compute_specific_humidity_difference(i, j, grid, fields, atmos::AbstractAtmosphere, c::PhysicalConstants, Ts)
```

## References

```@bibliography
Pages = ["turbulent_fluxes.md"]
Canonical = false
```