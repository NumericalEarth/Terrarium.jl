# Skin temperature

```@meta
CurrentModule = Terrarium
```

!!! warning
    This page is a work in progress. If you have any questions or notice any errors, please [raise an issue](https://github.com/NumericalEarth/Terrarium.jl/issues).

## Overview

The **skin temperature** $T_s$ is the effective radiative temperature of the land surface. It represents the temperature at which the surface emits longwave radiation and is the temperature that directly controls evaporation and sensible heat flux in the surface energy balance.

Skin temperature differs from the air temperature at height $z$ by the effects of turbulent mixing and surface properties. It is also not necessarily the same as the subsurface ground temperature $T_g$ (the temperature of the uppermost soil or snow layer) due to the thermal resistance between the surface and the ground.

The skin temperature $T_s$ is determined by balancing the energy arriving at the skin from below (the conductive heat flux $G$) with the radiative and turbulent losses above,
```math
R_{\text{net}}(T_s) + H(T_s) + LE(T_s) = G(T_s)
```
where $R_{\text{net}}$ is the net radiation budget, $H$ is the sensible heat flux, and $LE$ is the latent heat flux from evapotranspiration or sublimation (all positive upward).
On a snow-free surface (superscript $sf$), $G = G^{sf}$ conducts into the uppermost ground layer and $LE$ is the evapotranspiration latent flux; on a snow-covered surface (superscript $sn$), $G = G^{sn}$ conducts into the top of the snowpack and $LE$ is the sublimation latent flux.

## Implicit skin temperature

```@docs; canonical = false
ImplicitSkinTemperature
```

Skin temperature can be determined instantaneously at each time step by finding the roots of the above nonlinear energy balance equation at each grid point. Given a trial skin temperature $T_s$, the **demanded flux** required to close the energy balance is
```math
G_0 = R_{\text{net}}(T_s) + H(T_s) + LE(T_s)
```
Both conductive fluxes are affine in $T_s$, so each can be inverted exactly for the skin temperature that would deliver the demanded flux. On the snow-free surface, the flux between the skin and the uppermost ground layer at temperature $T_g$, across the half-cell of thickness $\Delta z_g / 2$, is
```math
G^{sf}(T_s) = \frac{2 \kappa_s}{\Delta z_g} (T_g - T_s), \qquad T_s^{sf\star} = T_g - \frac{G_0\, \Delta z_g}{2 \kappa_s}
```
and on the snow-covered surface, the flux between the skin and the top of the snowpack at temperature $T_{\text{snow}}$, across its (floored) depth $d_{\text{snow}}$, is
```math
G^{sn}(T_s) = \frac{2 \kappa_{\text{snow}}}{d_{\text{snow}}} (T_{\text{snow}} - T_s), \qquad T_s^{sn\star} = T_{\text{snow}} - \frac{G_0\, d_{\text{snow}}}{2 \kappa_{\text{snow}}}
```
These two inverses are computed by the methods of [`compute_skin_temperature`](@ref) for the [`SnowFree`](@ref) and [`SnowCovered`](@ref) markers. Without snow, $T_s^\star = T_s^{sf\star}$.

With a snow component, each tile is solved separately for its own skin temperature: the snow-free tile for $T_s^{sf}$ with the ground conduction and the evapotranspiration latent flux, and the snow-covered tile for $T_s^{sn}$ with the snow conduction and the sublimation latent flux (see [Surface energy balance](@ref surface_energy_balance_docs) for the tile namespaces and the aggregation). The snow-covered skin temperature is limited to the melting point,
```math
T_s^{sn} = \min(\hat{T}_s^{sn}, 0\,°\text{C}),
```
where $\hat{T}_s^{sn}$ is the unconstrained root of the snow tile's energy balance.
The energy delivered to the top of the snowpack is the demand of the snow tile at the limited temperature,
```math
Q_{\text{top}}^{sn} = R_{\text{net}}^{sn}(T_s^{sn}) + H^{sn}(T_s^{sn}) + LE^{sn}(T_s^{sn}),
```
which equals the snow conduction $G^{sn}(T_s^{sn})$ whenever the limit is inactive (that is the root condition).
When the limit is active, the energy delivered by the atmosphere to the snow tile at $T_s^{sn} = 0\,°\text{C}$, $-Q_{\text{top}}^{sn}$, exceeds the energy that conduction alone carries into the pack, $-G^{sn}(T_s^{sn})$, and the surplus
```math
Q_{\text{melt}} = Q_{\text{top}}^{sn} - G^{sn}(T_s^{sn}) \le 0
```
melts snow at the surface: the snowpack receives $f_{\text{snow}}\, Q_{\text{top}}^{sn}$ through its top (see [Snow energy balance](@ref)), so the atmosphere sees exactly the fluxes whose sum enters the snowpack.
This follows the solve, clamp, and recompute sequence of Noah-MP [niuCommunityNoahLand2011](@cite), which resets a snow-covered ground temperature above freezing to the freezing point and recomputes the fluxes there; JULES [bestJointUKLand2011](@cite) likewise resets a snow tile above the melting point to the melting point and turns the excess energy into melt.
The solve iterates in Kelvin (see [`skin_temperature_objective`](@ref)), so that it can leave a seed at exactly 0 °C, where the skin temperature of a melting snow tile sits.
The residual of the snow tile has a kink in its derivative at 0 °C, where the saturation humidity switches between ice and liquid water, and the limit itself is not differentiable at the melting point; automatic differentiation returns the one-sided derivative of the active branch.
More generally, automatic differentiation differentiates the executed Newton iterations rather than the implicit function of the root, so the derivatives approach the implicit derivatives only when the solve iterates from a seed away from the root; a solve seeded at its own root takes no iteration and yields the derivative at a fixed skin temperature.

The grid-cell `skin_temperature` with snow is the radiative temperature $T_{\text{rad}}$ of the two tiles, defined by the aggregated upwelling longwave radiation $L_{\uparrow}$ and the blended emissivity $\varepsilon$ (see [`compute_radiative_skin_temperature`](@ref)),
```math
\varepsilon \sigma T_{\text{rad}}^4 = L_{\uparrow} - (1 - \varepsilon)\, L_{\downarrow}, \qquad L_{\uparrow} = f_{\text{snow}}\, L_{\uparrow}^{sn} + (1 - f_{\text{snow}})\, L_{\uparrow}^{sf},
```
so that a coupled atmosphere, which sees one surface temperature, emits the same longwave radiation as the land surface.
The tile skin temperatures are stored at `snow_free => skin_temperature` ($T_s^{sf}$) and `snow => skin_temperature` ($T_s^{sn}$); without snow, only the root `skin_temperature` exists and $T_s = T_s^{sf}$.

The residual driving the nonlinear solve is the difference between the current and implied skin temperatures,
```math
r(T_s) = T_s - T_s^\star
```
The root $r(T_s) = 0$ is the skin temperature at which the conductive fluxes balance the radiative and turbulent fluxes, i.e. the solution of the surface energy balance. Note that the *stored* `ground_heat_flux` field is not $G_0$ but the explicit conductive flux $G^{sf}(T_s)$ evaluated at the converged $T_s$; the two coincide only at convergence. Both the demand $G_0$ and the stored flux are owned by the [ground heat flux](@ref ground_heat_flux_docs) sub-process.

The solve is performed by [`solve_skin_temperature!`](@ref), which wraps [`compute_skin_temperature_residual!`](@ref) in an [`ObjectiveFunction`](@ref) targeting the `skin_temperature` field and hands it to the configured solver. The default solver, [`default_skin_temperature_solver`](@ref), is a Newton-Raphson ([`RootSolver`](@ref) provided by [RootSolvers.jl](https://github.com/CliMA/RootSolvers.jl)) with an iteration budget of $n = 10$ to balance accuracy with GPU efficiency. The auxiliary `skin_temperature` is seeded with the current `ground_temperature` by [`initialize!`](@ref) so that the iteration starts from a physically sensible guess close to the root; with snow, the snow-free tile is seeded likewise and the snow-covered tile from the snow temperature limited to the melting point, $\min(T_{\text{snow}}, 0\,°\text{C})$. Since the fields persist across time steps, every later solve starts from the previous solution, which for the snow-covered tile is again limited to the melting point. After the solve converges, the surface energy fluxes are recomputed from the final skin temperature.

The residual of a completed solve can be diagnosed per tile from the stored state with [`compute_skin_temperature_residual`](@ref) (see also `diagnose_skin_temperature_residual(state, model, tile)`, which takes a surface tile marker whenever the model has a snow component). It vanishes to solver tolerance on the snow-free tile; on the snow-covered tile it vanishes while the limit is inactive and equals $Q_{\text{melt}}\, d_{\text{snow}} / (2 \kappa_{\text{snow}}) \le 0$ while it is active.

## Prescribed skin temperature

```@docs; canonical = false
PrescribedSkinTemperature
```

When the skin temperature is prescribed, it is supplied directly as the `skin_temperature` input field (for example by an external coupler) and no nonlinear solve is performed: [`solve_skin_temperature!`](@ref) is a no-op for [`PrescribedSkinTemperature`](@ref). The fused surface-energy-balance kernel then evaluates the radiative and turbulent fluxes from the prescribed skin temperature. Paired with [`DiagnosedGroundHeatFlux`](@ref), the ground heat flux is closed as the residual
```math
G = R_{\text{net}} + H + LE
```
This configuration can be used to defer the surface energy balance to an external solver, often in tandem with [`PrescribedTurbulentFluxes`](@ref) when the turbulent fluxes are also supplied as inputs (see [Surface energy balance](@ref surface_energy_balance_docs)).

## Process interface

```@docs; canonical = false
initialize!(state, grid, ::ImplicitSkinTemperature, args...)
initialize!(state, grid, ::ImplicitSkinTemperature, ::AbstractSnow)
```

## Methods

```@docs; canonical = false
skin_temperature(i, j, grid, fields, ::AbstractSkinTemperature)
ground_thermal_interface
snow_thermal_interface
default_skin_temperature_solver
```

## Kernel functions

```@docs; canonical = false
compute_skin_temperature(i, j, grid, fields, skinT::ImplicitSkinTemperature, seb::AbstractSurfaceEnergyBalance, constants::PhysicalConstants, args...)
compute_skin_temperature(i, j, grid, fields, ::SnowFree, skinT::ImplicitSkinTemperature{NF}, seb::AbstractSurfaceEnergyBalance, constants::PhysicalConstants, snow::Optional{AbstractSnow}) where {NF}
compute_skin_temperature(i, j, grid, fields, ::SnowCovered, skinT::ImplicitSkinTemperature{NF}, seb::AbstractSurfaceEnergyBalance, constants::PhysicalConstants, snow::AbstractSnow) where {NF}
compute_skin_temperature_residual!
compute_skin_temperature_residual
compute_initial_skin_temperature!
skin_temperature_objective
solve_skin_temperature!(out, i, j, grid, fields, tile::SnowFree, skinT::ImplicitSkinTemperature, seb::AbstractSurfaceEnergyBalance, constants::PhysicalConstants, args...)
solve_skin_temperature!(out, i, j, grid, fields, tile::SnowCovered, skinT::ImplicitSkinTemperature{NF}, seb::AbstractSurfaceEnergyBalance, constants::PhysicalConstants, args...) where {NF}
```

## References

```@bibliography
Pages = ["skin_temperature.md"]
Canonical = false
```
