# [Surface energy balance](@id surface_energy_balance_docs)

```@meta
CurrentModule = Terrarium
```

```@setup seb
using Terrarium
using InteractiveUtils
```

!!! warning
    This page is a work in progress. If you have any questions or notice any errors, please [raise an issue](https://github.com/NumericalEarth/Terrarium.jl/issues).

The surface energy balance (SEB) describes how solar radiation, thermal radiation, and heat fluxes interact at the interface between the land and the atmosphere. The SEB broadly consists of four key components: the net radiation budget $R_\text{net}$ (W/m²), sensible heat flux $H$ (W/m²), latent heat flux $LE$ (W/m²), and ground heat flux $G$ (W/m²). The energy balance can be expressed as a simple sum of each flux term:

```math
\begin{equation}
R_{\text{net}} + H + LE - G = 0\,.
\end{equation}
```
Following the standard convention of Terrarium and Oceananigans, all surface energy fluxes are defined **positive upward**. The negative sign in front of $G$ reflects that heat flows *towards* the surface from the uppermost ground layer.

The [`SurfaceEnergyBalance`](@ref) process is responsible for computing all of the above flux terms and thus closing the energy balance between the atmosphere and land surface. Implementations of [`AbstractSurfaceEnergyBalance`](@ref) should generally include, at minimum, representations of each of the four SEB components:
- An implementation of [`AbstractSkinTemperature`](@ref) that defines and updates the skin temperature $T_s$, the effective radiative temperature of the land surface. For an implicit approach, $T_s$ self-consistently satisfies the energy balance at each time step. For a prescribed approach, $T_s$ is given as input. See [Skin temperature](@ref "Skin temperature") for further details.
- An implementation of [`AbstractGroundHeatFlux`](@ref) that determines the ground heat flux $G$, either as the residual that closes the energy balance or as an externally supplied input. See [Ground heat flux](@ref ground_heat_flux_docs) for further details.
- An implementation of [`AbstractRadiativeFluxes`](@ref) that compute the partitioning of the radiation budget. The radiative energy budget $R_{\text{net}}$ is the sum of all incoming and outgoing radiative fluxes at the interface between the atmosphere and the land surface. This typically consists of both  *shortwave* and *longwave* radiation bands. See [Radiative fluxes](@ref) for further details.
- An implementation of [`AbstractTurbulentFluxes`](@ref) that compute the turbulent (sensible and latent) heat fluxes. Sensible and latent heat fluxes are driven by temperature and humidity gradients between the surface and atmosphere, quantified through bulk aerodynamic approaches. These fluxes depend on wind speed, atmospheric stability, surface roughness, and the availability of soil moisture. See [Turbulent fluxes](@ref) for further details.
- A scheme for representing the [albedo](@ref "Albedo and emissivity") in the [Radiative energy budget](@ref "Radiative fluxes").

```@docs; canonical = false
SurfaceEnergyBalance
```

```@example seb
variables(SurfaceEnergyBalance(Float32))
```

!!! warning "Prescribed energy fluxes"
    `SurfaceEnergyBalance` allows you to mix and match which terms in the SEB are diagnosed vs. prescribed depending on the choice of implementation. While this has the potential to be convenient in cases where data on skin temperature or turbulent heat fluxes is available, it should be noted that this may result in surface energy fluxes that are inconsistent and do not fully satisfy the SEB equation.

## Supported configurations

Every flux group is an exchangeable sub-process, so the coupling designs are *configurations* rather than distinct types. The combinations of skin temperature and ground heat flux differ in their solve sequencing, and not every pairing is well posed:

| Skin temperature | Ground heat flux | Meaning |
|---|---|---|
| [`ImplicitSkinTemperature`](@ref) | [`DiagnosedGroundHeatFlux`](@ref) | Standalone Terrarium (the default). |
| [`PrescribedSkinTemperature`](@ref) | [`DiagnosedGroundHeatFlux`](@ref) | Coupled hybrid: $G$ as the residual evaluated at the coupler's $T_s$. |
| [`PrescribedSkinTemperature`](@ref) | [`PrescribedGroundHeatFlux`](@ref) | Fully prescribed; see [`PrescribedSurfaceEnergyBalance`](@ref) below. |
| [`ImplicitSkinTemperature`](@ref) | [`PrescribedGroundHeatFlux`](@ref) | Back out $T_s$ from a supplied $G$ by inverting the conduction relation. |

```@docs; canonical = false
PrescribedSurfaceEnergyBalance
PrescribedSurfaceEnergyBalance(::Type{NF}) where {NF}
```

```@example seb
variables(PrescribedSurfaceEnergyBalance(Float32))
```

!!! note "Coupling: deferring the SEB to an external model"
    A [`PrescribedSurfaceEnergyBalance`](@ref) lets an external coupler (e.g. an atmosphere model computing turbulent fluxes via Monin-Obukhov similarity theory) own the entire atmosphere-land interface: the skin temperature, the radiative and turbulent fluxes, *and* the ground heat flux are all supplied as inputs, and Terrarium does not re-close the surface energy budget. The coupler-assembled $G$ routes straight to the soil column's Neumann top boundary condition. A partially prescribed configuration ([`PrescribedSkinTemperature`](@ref) + [`PrescribedTurbulentFluxes`](@ref) with [`DiagnosedRadiativeFluxes`](@ref) and [`DiagnosedGroundHeatFlux`](@ref)) instead leaves Terrarium to close $G = R_\text{net} + H + LE$ itself.

## Snow-free and snow-covered surface tiles

With a snow component, each grid cell is split into a snow-covered tile of area fraction $f = f_{\text{snow}}$ (superscript $sn$) and a snow-free tile of area fraction $1 - f$ (superscript $sf$), each with its own skin temperature and energy balance.
Both tiles share the atmospheric forcing and the aerodynamic resistance.
For evapotranspiration, snow is assumed to bury the vegetation, so canopy evapotranspiration belongs to the snow-free tile only; for the albedo, the canopy instead masks the snow over the vegetated fraction of the snow-covered tile (see [Albedo and emissivity](@ref)).
The snow-free tile solves
```math
R_{\text{net}}^{sf}(T_s^{sf}) + H^{sf}(T_s^{sf}) + LE^{sf}(T_s^{sf}) = G^{sf}(T_s^{sf}, T_g)
```
with the ground and vegetation albedo and emissivity, the evapotranspiration latent heat flux, and the conduction $G^{sf}$ into the uppermost ground layer.
The snow-covered tile solves
```math
R_{\text{net}}^{sn}(T_s^{sn}) + H^{sn}(T_s^{sn}) + LE^{sn}(T_s^{sn}) = G^{sn}(T_s^{sn}, T_{\text{snow}})
```
with the albedo and emissivity of the snow and the canopy above it (see [Albedo and emissivity](@ref)), the sublimation latent heat flux, and the conduction $G^{sn}$ into the snowpack, and its skin temperature is limited to the melting point, $T_s^{sn} = \min(\hat{T}_s^{sn}, 0\,°\text{C})$ (see [Skin temperature](@ref "Skin temperature")).
The energy delivered to the top of the snowpack is the demand $Q_{\text{top}} = R_{\text{net}}^{sn} + H^{sn} + LE^{sn}$ at $T_s^{sn}$, which includes the surface-melt surplus whenever the limit is active.

The tiles are not separate processes but variable namespaces of the same `SurfaceEnergyBalance`. The variables of a process on a tile are declared by `variables(tile, process)`, which by default are its auxiliary variables, and the two-argument `variables(seb, snow)` assembles the namespaces `snow_free` and `snow` from them when there is a snow component: the auxiliary variables of the surface energy balance are replicated in both namespaces, and its inputs (for example `ground_temperature`) stay at the root, shared by both tiles.
The root variables `variables(seb)` are the complete variables of the surface energy balance without tiling, since an untiled configuration corresponds to a single tile covering the grid cell.
The tile fields are addressed as, for example, `state.snow_free.skin_temperature` and `state.snow.skin_temperature`, or by the namespaced paths `:snow_free => :skin_temperature` and `:snow => :skin_temperature`.
The root fields keep their grid-cell meaning and are formed by the aggregation after both tile solves:

| Root field | Grid-cell value |
|---|---|
| `surface_shortwave_up`, `surface_longwave_up`, `surface_net_radiation`, `sensible_heat_flux`, `latent_heat_flux` | $f\, X^{sn} + (1 - f)\, X^{sf}$ |
| `ground_heat_flux` | $G^{sf}$, the conduction into the bare ground per unit snow-free area |
| `snow_surface_heat_flux` | $f\, Q_{\text{top}}$, the flux through the top of the snowpack |
| `evaporation_ground`, `transpiration`, `evaporation_canopy` | $(1 - f)\, E^{sf}$ |
| `sublimation` | $f\, E_{\text{subl}}$ |
| `albedo`, `emissivity` | the area-weighted blend of the tile values (see [Albedo and emissivity](@ref "Albedo and emissivity")) |
| `skin_temperature` | the radiative temperature $T_{\text{rad}}$ with $\varepsilon \sigma T_{\text{rad}}^4 = L_{\uparrow} - (1 - \varepsilon) L_{\downarrow}$ |

The snow-covered tile additionally stores its surface-melt energy flux per unit snow-covered area, `snow => snow_melt_energy_flux`, $Q_{\text{melt}} = Q_{\text{top}} - G^{sn} \le 0$ while the limit is active and zero otherwise; it has no grid-cell counterpart, since the snowpack receives the melt energy as part of $f\, Q_{\text{top}}$.

The surface energy is conserved by construction: the area-weighted demand of the tiles, $f\,(R_{\text{net}} + H + LE)^{sn} + (1 - f)\,(R_{\text{net}} + H + LE)^{sf}$, equals the grid-cell $R_{\text{net}} + H + LE$ and the flux $f\, Q_{\text{top}} + (1 - f)\, G^{sf}$ delivered by the snowpack and the ground.
Without snow, or with a snow component and $f = 0$, the snow-free tile and the grid cell coincide.

Both tiles share one aerodynamic resistance, and the snow-covered tile solve runs in every grid cell with a snow component, including snow-free cells, since the kernel rules leave no clean way to skip it per cell.
The standalone flux launches ([`compute_surface_energy_fluxes!`](@ref) and the standalone `compute_auxiliary!` of the diagnosed radiative and turbulent fluxes) operate on the grid-cell state and are restricted to configurations without snow.
The [`PrescribedSurfaceEnergyBalance`](@ref) is not tiled: the coupler owns the fluxes, and the snow-top flux keeps its conductive form at the prescribed skin temperature.

## Process interface

```@docs; canonical = false
compute_auxiliary!(state, grid, seb::SurfaceEnergyBalance, soil::Optional{AbstractSoil}, vegetation::Optional{AbstractVegetation}, snow::Optional{AbstractSnow}, args...)
compute_auxiliary!(state, grid, seb::SurfaceEnergyBalance, soil::Optional{AbstractSoil}, vegetation::Optional{AbstractVegetation}, snow::AbstractSnow, args...)
compute_auxiliary!(state, grid, seb::PrescribedSurfaceEnergyBalance, soil::Optional{AbstractSoil}, vegetation::Optional{AbstractVegetation}, snow::AbstractSnow, args...)
initialize!(state, grid, seb::PrescribedSurfaceEnergyBalance, ::AbstractSnow)
```

## Methods

The `SurfaceEnergyBalance` process provides two primary method interfaces:

```@docs; canonical = false
solve_surface_energy_balance!(state, grid, seb::SurfaceEnergyBalance, constants::PhysicalConstants, atmos::AbstractAtmosphere, hydrology::Optional{AbstractSurfaceHydrology}, args...)
solve_surface_energy_balance!(state, grid, seb::SurfaceEnergyBalance, constants::PhysicalConstants, atmos::AbstractAtmosphere, hydrology::Optional{AbstractSurfaceHydrology}, snow::AbstractSnow)
solve_surface_energy_balance!(state, grid, seb::PrescribedSurfaceEnergyBalance, constants::PhysicalConstants, atmos::AbstractAtmosphere, hydrology::Optional{AbstractSurfaceHydrology}, snow::AbstractSnow)
```

The standalone flux launches evaluate the fluxes on the grid-cell state from the current skin temperature and are meant for configurations without snow; with a snow component, the tile fluxes are computed and aggregated by [`solve_surface_energy_balance!`](@ref) instead:

```@docs; canonical = false
compute_surface_energy_fluxes!(state, grid, seb::SurfaceEnergyBalance, constants::PhysicalConstants, atmos::AbstractAtmosphere, hydrology::Optional{AbstractSurfaceHydrology}, args...)
```

The variables of a process on a surface tile are declared by `variables(tile, process)`, and with a snow component, the variables of the surface energy balance are declared together with the snow, which adds the namespaces of the snow-free and snow-covered surface tiles:

```@docs; canonical = false
variables(::AbstractSurfaceTile, process)
variables(::SnowCovered, seb::SurfaceEnergyBalance)
variables(::SnowFree, ::PrescribedSurfaceEnergyBalance)
variables(seb::SurfaceEnergyBalance, ::AbstractSnow)
variables(seb::PrescribedSurfaceEnergyBalance, ::AbstractSnow)
```

The evapotranspiration of the snow-free tile is aggregated into the grid-cell fields by the same aggregation, or, for the untiled prescribed surface energy balance, by a separate launch:

```@docs; canonical = false
evapotranspiration_out
aggregate_evapotranspiration!
```

The tiles are identified by marker types, which select the per-tile methods of the surface kernel functions and name the tile namespaces:

```@docs; canonical = false
AbstractSurfaceTile
SnowFree
SnowCovered
Base.nameof(::SnowFree)
Base.nameof(::SnowCovered)
```

The fields for evaluating kernel functions on a tile are retrieved with the tile methods of `get_fields` and `auxiliary_fields`:

```@docs; canonical = false
get_fields(state, tile::AbstractSurfaceTile, components...)
auxiliary_fields(state, tile::AbstractSurfaceTile, components...)
```

## Kernel functions

The fused kernel evaluates each flux group through a per-process *mutating* variant, so a diagnosed process computes and stores its fluxes while a prescribed one (whose fluxes are supplied as input fields) is a no-op: [`compute_radiative_fluxes!`](@ref), [`compute_turbulent_fluxes!`](@ref), and [`compute_ground_heat_flux!`](@ref). The ground heat flux is always evaluated last, since it depends on the other three flux terms.

With snow, the fused kernels evaluate the fluxes of each tile, and the aggregation forms the grid-cell fields from the tile fields:

```@docs; canonical = false
compute_surface_energy_fluxes!(out, i, j, grid, fields, tile::AbstractSurfaceTile, seb::SurfaceEnergyBalance, constants::PhysicalConstants, atmos::AbstractAtmosphere, hydrology::Optional{AbstractSurfaceHydrology}, snow::Optional{AbstractSnow})
compute_surface_energy_fluxes!(out, i, j, grid, fields, seb::SurfaceEnergyBalance, constants::PhysicalConstants, atmos::AbstractAtmosphere, hydrology::Optional{AbstractSurfaceHydrology})
finalize_grid_surface_energy_balance!
weighted_mean
compute_grid_radiative_fluxes!
compute_grid_turbulent_fluxes!
compute_grid_ground_heat_flux!
compute_snow_grid_surface_heat_flux!
compute_snow_melt_energy_flux!
compute_skin_temperature!
compute_snow_top_fluxes!
```
