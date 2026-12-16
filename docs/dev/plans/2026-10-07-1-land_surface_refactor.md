# Land surface refactor: unify the surface energy balance and evapotranspiration into `AbstractLandSurface`

> Status: **planned**. Drafting phase; Revision 3 responds to the review of #344 by making the nodes own their state (interception on the canopy, the surface water store on the ground) with `energy` as the single solver, and renames the skin schemes for the humidity assumption they encode.

Date of initial draft: 2026-10-07

Author: Claude Fable 5.1 (`claude-fable-5-1`), Claude Code (VS Code extension)

Reviewer: 

Base revision: `a97d38b1e2073370785f4906d17595d59b01a2d5`

## Originating prompt

> Currently most of the surface processes are defined by `SurfaceEnergyBalance` and `SurfaceHydrology`, with evapotranspiration (ET) belonging to the latter.
> This has resulted in a somewhat awkward code structure where the core surface flux calculations are split between the `SurfaceEnergyBalance` and `SurfaceHydrology` processes, even though the SEB and ET are extremely tightly coupled with each other.
> Furthermore, canopy interception and (even more so) surface runoff do not pair naturally with ET in `SurfaceHydrology`.
> This also caused problems when trying to optimize kernel launches in PR#192 where kernel fusion for `SurfaceHydrology` was ultimately abandoned.
> Furthermore, the current setup makes it difficult to represent the overall surface flux network design in the dispatch patterns since there is no single type which represents the land surface flux resistance network.
> Thanks to @olivierbonte for pointing this out.
>
> Following several offline discussions, we have settled on a new design for the land surface processes.
> `SurfaceEnergyBalance` and `SurfaceHydrology` will be (partially) merged into a single `AbstractLandSurface` type hierarchy, where each subtype represents a fixed configuration of the surface flux resistance network.
> There will initially be two implementations corresponding to the two current ET variants:
>
> - `BareGround <: AbstractLandSurface` corresponding to the single-source evaporation with aerodynamic resistance network currently implemented by `BareGroundEvaporation`
> - `CanopyGround <: AbstractLandSurface` corresponding to all resistance network configurations with a canopy and ground surface but no canopy air space.
>   This includes the `PALDAYNCanopyEvapotranspiration` as a special case.
>
> Each `AbstractLandSurface` implementation will have the following components:
> - A `fluxes` parameterization which itself holds the `radiative_fluxes`, `turbulent_fluxes`, and `ground_heat_flux` schemes, each of which can be optionally prescribed by the user, as currently in the `SurfaceEnergyBalance`.
> - A resistance topology marker `Series` or `Parallel`
> - A `roughness` parameterization
> - A solution_method which is either `Linearized` (e.g. Penman-Monteith) or `Implicit` for an iterative skin temperature solver (current)
> - 1 or more resistance parameterizations representing each resistance term in the network.

Subsequent decisions from the same discussion:

> Interception should stay in `CanopyGround` for now and runoff would indeed move to `SoilHydrology`.
> Aerodynamic resistance would be removed from the atmosphere type entirely and would instead be defined as one of the resistance parameterizations, also depending on roughness.
> We would start with only one implementation of constant surface roughness.

> `CanopyGround` specifies the *sources* but not the network configuration, so I think we still need a `topology` type to determine how they are connected, but maybe we need a more complex set of options than `Series` and `Parallel`.

> Please draft an implementation plan based on the discussion so far.
> Defer the implementation of `Linearized` (Penman-Monteith) and canopy air space for a future PR.

## Problem description

The land surface flux calculation is currently spread over two coupled-process types that are siblings in `LandModel`:

- `SurfaceEnergyBalance` owns the skin temperature solve, the radiative fluxes, the turbulent fluxes, the ground heat flux, and the albedo.
- `SurfaceHydrology` owns canopy interception, evapotranspiration (ET), and surface runoff.

The two are tightly coupled through the latent heat flux.
`compute_latent_heat_flux` in `turbulent_fluxes.jl` reaches into the hydrology object with `get_evapotranspiration` to obtain the humidity flux, and the fused SEB kernel in `surface_energy_balance.jl` recomputes the ET component fluxes from the converged skin temperature by calling `compute_evapotranspiration_fluxes!` on the hydrology's ET scheme.
The ET conductances are computed in a separate `SurfaceHydrology` kernel launch beforehand because the ET scheme does not know about the skin temperature solve.
This split caused the kernel fusion for `SurfaceHydrology` in PR#192 to be abandoned.

There is no type that represents the land surface resistance network as a whole.
The network is implied by the pairing of an `AbstractEvapotranspiration` scheme with the `DiagnosedTurbulentFluxes` scheme, and the aerodynamic resistance is a method of `PrescribedAtmosphere`, even though surface roughness is a land property.
Vegetation-free configurations need a compatibility dispatch in `evapotranspiration_base.jl` that is marked with a `TODO` about redesigning the call interface.

Finally, ET sits awkwardly in `SurfaceHydrology`.
It is coupled to the energy balance through the skin temperature and the latent heat flux, whereas the other two members of `SurfaceHydrology` are the water stores of two physical compartments: the canopy water store of the canopy and the ponded water store of the ground surface.
The current grouping separates ET from the balance it closes and separates the stores from the compartments that own them.

## Background

### Current call structure

`LandModel.compute_auxiliary!` runs, in order: atmosphere, soil, snow, vegetation, `SurfaceHydrology` (interception, ET conductances and fluxes, runoff), and `SurfaceEnergyBalance` (albedo).
`LandModel.compute_boundary_conditions!` then runs `solve_surface_energy_balance!` (the skin temperature solve, the ET component fluxes at the converged skin temperature, and the radiative, turbulent, and ground heat fluxes; one fused XY kernel without snow, three with snow, see below), then `compute_snow_interface_fluxes!`, then the soil boundary conditions.
`compute_tendencies!` passes the hydrology into the soil tendencies so the ET sink and the infiltration flux can be applied.

### Current resistance networks

`BareGroundEvaporation` computes a single ground conductance `g = β / rₐ`, where `β` is a ground evaporation resistance factor and `rₐ` is the aerodynamic resistance from the atmosphere.

`PALADYNCanopyEvapotranspiration` (Willeit and Ganopolski, 2016, Eq. 5) computes three conductances:

- ground evaporation `g_gnd = β / (rₐ + rₐ_can)`, evaluated at the ground temperature,
- wet canopy evaporation `g_can = f_can / rₐ`, evaluated at the skin temperature,
- transpiration `g_trp = g_stm / (1 + g_stm rₐ)`, evaluated at the skin temperature, clamped nonnegative.

Here `rₐ_can = (1 − exp(−LAI − SAI)) / (C_can Vₐ)` is the ground-to-canopy resistance, `f_can` is the canopy water saturation fraction from the interception scheme, and `g_stm` is the stomatal conductance from the vegetation scheme.
The sensible heat flux uses `rₐ` from the skin temperature.

Both networks share one structural property: the atmosphere reference height is the only shared node.
Each vapor source connects to it through its own chain of series resistances, and the chains sum in parallel.
There is no internal node with its own state.
A canopy air space would introduce one and is explicitly out of scope.

### Snow

Since #330 (plan of 2026-11-24, snow surface tiling), a grid cell with a snow component is split into a snow-free tile and a snow-covered tile, each with its own skin temperature and its own energy balance.
The tiles are not process types but variable namespaces (`snow_free` and `snow`) of the single `SurfaceEnergyBalance`, declared by `variables(seb, snow)`; the markers `SnowFree` and `SnowCovered` (`AbstractSnowTile`) select a tile in dispatch, and the tile-aware `get_fields(state, tile, components...)` and `auxiliary_fields(state, tile, components...)` let the unchanged kernel functions run per tile.
With snow, `solve_surface_energy_balance!` launches three kernels: the snow-free tile solve (skin temperature, ET fluxes recomputed at the solved skin, energy fluxes), the snow-covered tile solve (skin temperature capped at the melting point, sublimation recomputed at the capped skin, energy fluxes, `snow_melt_energy_flux`), and an aggregation kernel that writes the area-weighted grid-cell fields, the snow-top flux, the grid-cell means `(1 − f_snow)·E` of the ET fluxes and `f_snow·E_subl` of the sublimation, and the radiative skin temperature.
Evapotranspiration belongs to the snow-free tile: `variables(evtr, snow)` in `evapotranspiration_base.jl` replicates the ET flux variables in the `snow_free` namespace, keeps the conductances at the root, and declares `sublimation_conductance` and `sublimation` in the `snow` namespace.
Sublimation is a saturated bulk-aerodynamic flux with conductance `1/rₐ` (`compute_sublimation_conductance`, `compute_sublimation_flux`, `compute_sublimation!`, and `compute_grid_sublimation!` in `evapotranspiration_base.jl`); the ground resistance factor `β` does not apply to it, although the docstrings of both ET schemes claim otherwise.
`PrescribedSurfaceEnergyBalance` is not tiled: it has specialized methods of `variables(seb, snow)`, `compute_auxiliary!`, `initialize!`, `solve_surface_energy_balance!`, and `compute_snow_top_fluxes!`, and the ET network is still evaluated on the `snow_free` namespace at the prescribed grid-cell skin temperature and aggregated.

For context, the following comparison of the tiling with other land models was contributed by Olivier Bonte in the review of #344 (compiled with LLM assistance; verify against the model documentation before citing):

| | HTESSEL | Terrarium (#330 / #344) | CLM5 | ISBA |
|---|---|---|---|---|
| What gets tiled | Surface only: one skin per tile | Surface only: one skin per tile | Canopies (PFT patches) over a column | Whole columns (patches) |
| Soil columns per grid box | 1, shared | 1, shared | 1 per column, shared by natural PFTs | 1 per patch |
| Snowpack | 1 per grid box, fraction `c_sn` | Snow-covered tile | Column-level, fraction `f_sno` | 1 per patch, fraction `p_sn` |
| Canopy above snow | Yes (separate tile) | No | Yes | Yes (with MEB: buried fraction) |
| Surface temperature | Diagnostic skin per tile | Diagnostic skin per tile | Diagnostic canopy temperature plus layer temperatures | Prognostic (composite, or MEB) |
| Melting snow surface | Skin capped at 0 °C, re-solved | Skin capped at 0 °C, melt flux | Phase change after the soil solve | Inside the snow scheme |

The tiling is the current representation of snow; the review agreed that a shared canopy air space node, in which the snow depth determines how much of the vegetation is buried (ISBA-MEB, Boone et al. 2017, doi:10.5194/gmd-10-843-2017), is the preferred long-term representation and is the canopy air space surface type of Future work.

### Prescription

`SurfaceEnergyBalance` has `Prescribed`/`Diagnosed` pairs for the radiative fluxes, the turbulent fluxes, and the ground heat flux, plus `PrescribedSkinTemperature`/`ImplicitSkinTemperature`.
`PrescribedSurfaceEnergyBalance` is a type alias for the all-prescribed combination (see the plan of 2026-09-01), with the albedo left free and defaulting to `ConstantAlbedo`.
When the turbulent fluxes are prescribed, the sensible and latent heat fluxes are read as inputs, but the ET network is still evaluated at the skin temperature for the water fluxes; the energy and water budgets are not forced to be consistent.
Without a surface hydrology (`hydrology = nothing`), the latent heat flux falls back to a saturated surface, `Δq / rₐ`, and the sublimation conductance is evaluated directly.

## Summary of changes

### 1. New type hierarchy

```julia
abstract type AbstractLandSurface{NF} <: AbstractCoupledProcesses{NF} end
```

One concrete implementation, `LandSurface`, with the compartments of the surface, the energy balance that couples them, and the runoff as components:

| Field | Type | Role |
|---|---|---|
| `ground` | `GroundNode` | ground surface compartment: node of the resistance network and owner of the ponded water store (see change 2) |
| `canopy` | `Optional{CanopyNode}` | canopy compartment: node of the resistance network and owner of the canopy water store; `nothing` for bare ground |
| `energy` | `AbstractSurfaceEnergyBalance` | the surface energy balance and its solver: skin, radiative, turbulent, and ground heat flux schemes, and the albedo (see change 1a) |
| `runoff` | `AbstractSurfaceRunoff` | partitions the water reaching the ground into infiltration, ponding, and runoff from the ground's store (see change 7) |

The organizing principle, settled in the review of #344, is that **compartments own state and parameters, and the energy balance owns the solver** (see change 1b).
The field name `energy` is deliberately short; that it does not spell out the type name `SurfaceEnergyBalance` is accepted.

`LandSurface` covers both current evapotranspiration variants.
With `canopy = nothing` (`BareLandSurface`) it is the single-node network of `BareGroundEvaporation`; with a `CanopyNode` (`VegetatedLandSurface`, the default) it is the PALADYN network of `PALADYNCanopyEvapotranspiration`.
The network is fixed by which nodes are present, and the kernel functions dispatch on the type aliases, so there is no topology object and no series/parallel switch.

The `fluxes` container from the originating prompt is `SurfaceEnergyBalance` itself, kept as the `energy` component; see change 1a.
There is no `roughness` slot: roughness differs per compartment, so when it arrives it is a property of the nodes (see change 3 and Future work).

Sketch, following the convention of `SurfaceEnergyBalance` (type parameters in field order, keyword constructor on `NF`):

```julia
struct LandSurface{
        NF,
        Ground <: GroundNode{NF},
        Canopy <: Optional{CanopyNode{NF}},
        EnergyBalance <: AbstractSurfaceEnergyBalance{NF},
        Runoff <: AbstractSurfaceRunoff{NF},
    } <: AbstractLandSurface{NF}
    "Ground surface compartment: node of the resistance network and owner of the ponded water store (see `GroundNode`)"
    ground::Ground

    "Canopy compartment: node of the resistance network and owner of the canopy water store, or `nothing` for bare ground (see `CanopyNode`)"
    canopy::Canopy

    "Surface energy balance and its solver"
    energy::EnergyBalance

    "Surface runoff scheme partitioning the water reaching the ground"
    runoff::Runoff
end

function LandSurface(
        ::Type{NF};
        canopy::Optional{CanopyNode} = CanopyNode(NF),
        ground::GroundNode = default_ground_node(NF, canopy),
        energy::AbstractSurfaceEnergyBalance = SurfaceEnergyBalance(NF),
        runoff::AbstractSurfaceRunoff = DirectSurfaceRunoff(NF),
    ) where {NF}
    validate_nodes(ground, canopy)
    return LandSurface(ground, canopy, energy, runoff)
end
```

### 1a. The surface energy balance as one component

```julia
abstract type AbstractSurfaceEnergyBalance{NF} <: AbstractProcess{NF} end
```

is kept, and `LandSurface.energy` holds an implementation of it.
Its one implementation in this PR is the existing `SurfaceEnergyBalance`, which keeps its fields (`skin`, renamed from `skin_temperature` to match the `AbstractSkin` type, `radiative_fluxes`, `turbulent_fluxes`, `conductive_heat_flux`, renamed from `ground_heat_flux`, and `albedo`):

```julia
struct SurfaceEnergyBalance{
        NF,
        Skin <: AbstractSkin{NF},
        RadiativeFluxes <: AbstractRadiativeFluxes{NF},
        TurbulentFluxes <: AbstractTurbulentFluxes{NF},
        ConductiveHeatFlux <: AbstractConductiveHeatFlux{NF},
        Albedo <: AbstractAlbedo{NF},
    } <: AbstractSurfaceEnergyBalance{NF}
    "Scheme for determining the skin temperature and humidity"
    skin::Skin

    "Scheme for parameterizing surface albedo"
    albedo::Albedo

    "Scheme for determining the net radiation budget"
    radiative_fluxes::RadiativeFluxes

    "Scheme for computing turbulent (sensible and latent) heat fluxes"
    turbulent_fluxes::TurbulentFluxes

    "Scheme for determining the heat flux into the medium below the skin"
    conductive_heat_flux::ConductiveHeatFlux
end
```

**Conductive heat flux.** The `ground_heat_flux` scheme, its abstract and concrete types (`AbstractGroundHeatFlux`, `DiagnosedGroundHeatFlux`, `PrescribedGroundHeatFlux`), its kernel functions (`compute_ground_heat_flux`, `compute_grid_ground_heat_flux!`), and its variable are renamed `conductive_heat_flux` and `*ConductiveHeatFlux`.
The slot is the term `G` of the residual `R_net − H − LE − G`: the heat flux from the skin into whatever medium lies below it.
Today that is the ground for the snow-free tile and the snowpack for the snow-covered tile, and the current code already stores the snow-top conduction `Gˢⁿ` in the snow tile's `ground_heat_flux`, which the rename corrects.
A future canopy with heat capacity closes its balance with a storage term `C dT/dt` in the same slot, so the docstring describes the slot as the flux into the medium below the skin, by conduction for ground and snow and by storage for a canopy, rather than promising conduction.
The root (grid-cell) `conductive_heat_flux` keeps today's meaning of the root `ground_heat_flux`: the snow-free tile's `Gˢᶠ` alone, not an area-weighted mean, because the snow-top flux reaches the snow separately as `snow_surface_heat_flux`; the docstring says so.
`soil_heat_flux`, the blend the soil receives from the snow interface, keeps its name, since it is named for its consumer.

The albedo stays here: it is diagnosed per tile by the energy balance's own `compute_auxiliary!` before the solve, exactly as today.
The skin lives here because `ImplicitSaturatedSkin` is the solver of this balance (see change 1b); a different `AbstractSurfaceEnergyBalance` implementation (a two-temperature balance, or a Penman-Monteith closure) would bring its own notion of skin.
`PrescribedSurfaceEnergyBalance` stays as the all-prescribed alias with its `albedo` keyword, so the all-prescribed configuration is `LandSurface(NF; energy = PrescribedSurfaceEnergyBalance(NF))` and no `PrescribedLandSurface` is needed.

The solve of change 5 stays in the boundary-condition phase: `LandModel.compute_boundary_conditions!` calls `solve_surface_energy_balance!(state, grid, surface, constants, atmos, snow)`, which forwards to the energy balance with the surface's nodes passed in.
The energy balance owns the skin temperature solve, the four energy fluxes, the tile namespaces, and the tile aggregation (see change 4); the surface's `compute_auxiliary!` owns what happens before the solve (interception through the canopy node, runoff, albedo through the energy balance), and the snow interface runs after it.

### 1b. Compartments own state, the energy balance owns the solver

The review of #344 asked for a component-oriented surface, in which each physical compartment (ground, canopy, later the canopy air space) owns what belongs to it, with the energy balance as the solver configuration that couples them.
The plan adopts this with one restriction: a compartment owns its *state and parameters* (its water store, its network elements, later its roughness and its temperature variable), while the energy balance owns the *solver* (the one skin scheme and the flux closure).
The restriction is what keeps the plan's one invariant: there is exactly one skin scheme per surface, so a user cannot configure a prognostic skin on one node and an implicit one on another, a combination that is hard to implement and not useful.
A future two-source scheme adds a temperature *variable* to the ground node without adding a second solver.

Consequently `SurfaceHydrology` and `AbstractSurfaceHydrology` are removed: ET is the vapor side of the surface and lives in the nodes and the turbulent flux scheme (change 2), the canopy water store belongs to the canopy node (change 8), the ponded water store belongs to the ground node, and the runoff scheme that moves water between the stores stays a component of the surface (change 7).

### 2. Network nodes

The compartments of the surface are fields of `LandSurface`: `ground::GroundNode` and `canopy::Optional{CanopyNode}`.
Each node type holds the network elements belonging to that compartment (any internal resistance from the node to the node above it, and the factor limiting its evaporation supply) and the compartment's own state (its water store).
The two node types have the same shape.
The temperature of a node is not a property of the node in this PR but of its position in the network (see "Node temperatures" below).
The node types have no abstract parent; they are never interchangeable.

```julia
struct GroundNode{NF, Resistance <: Optional{AbstractResistance{NF}}, Factor <: AbstractConductanceFactor{NF}}
    "Resistance rₐ_can from the ground to the canopy above it; `nothing` when the ground exchanges with the atmosphere directly"
    resistance::Resistance
    "Soil moisture limitation β of ground evaporation"
    evaporation_factor::Factor
end

struct CanopyNode{NF, Resistance <: Optional{AbstractResistance{NF}}, Factor <: AbstractConductanceFactor{NF}, Interception <: AbstractCanopyInterception{NF}}
    "Resistance from the canopy to the node above it; `nothing` in this PR, where the canopy is always topmost"
    resistance::Resistance
    "Wet fraction f_can of the canopy limiting wet canopy evaporation (see `WetCanopyFraction`)"
    wet_fraction::Factor
    "Canopy interception scheme owning the canopy water store"
    interception::Interception
end
```

`GroundNode` declares the prognostic `surface_water` (the ponded water at the ground surface, today `surface_excess_water` in `DirectSurfaceRunoff`) in its `variables`; its tendency is computed by the runoff scheme (see change 7).
`CanopyNode` holds the interception scheme (default `PALADYNCanopyInterception`), which declares `canopy_water` and its auxiliaries and computes its tendency, as today.

The canopy node's `wet_fraction` applies to the wet canopy evaporation path only; the transpiration path takes the stomatal conductance from the vegetation and has no factor.
It is deliberately not called `evaporation_factor` like the ground's: both multiply a path conductance and share `AbstractConductanceFactor`, but the ground factor is a moisture limitation akin to a resistance, whereas the wet fraction is the fraction of the canopy that is a saturated source, closer in kind to a snow cover fraction (review comment of #344).
Its `resistance` slot exists for symmetry with the ground node and for a future node above the canopy; the constructor check requires it to be `nothing` in this PR.

Nodes hold only internal edges.
The aerodynamic resistance to the atmosphere, the one edge every network has exactly once, belongs to the turbulent flux scheme (see change 3).

The network is fixed by which nodes are present, and the two networks in this PR are named by type aliases on `LandSurface`:

```julia
const BareLandSurface{NF} = LandSurface{NF, <:GroundNode{NF}, Nothing}
const VegetatedLandSurface{NF} = LandSurface{NF, <:GroundNode{NF}, <:CanopyNode{NF}}
```

`BareLandSurface` is the single-node network of `BareGroundEvaporation`: the ground is the skin and exchanges with the atmosphere directly.
`VegetatedLandSurface` is the PALADYN network [WilleitPALADYN2016](@cite): the canopy is the skin and the ground sits beneath it through `rₐ_can`.
Kernel functions dispatch on the aliases.
The `LandSurface` keyword constructor supplies the ground default that matches the canopy (`default_ground_node(NF, canopy)`: a `GroundCanopyResistance` under a canopy, no internal resistance otherwise) and checks on the host that the ground has an internal resistance if and only if there is a canopy, and that the canopy has none.
A new network (sunlit and shaded leaves, understory, canopy air space) is a new node type and a new alias, or a new surface type where an internal node needs its own balance.

**Node temperatures.** There is one energy balance per surface tile and therefore one skin temperature per tile, owned by the skin scheme of `surface.energy` (the root `skin_temperature` without snow; `snow_free.skin_temperature` and `snow.skin_temperature` with snow, with the root holding the radiative skin temperature of the aggregation).
The network nodes exist on the snow-free tile only; the snow-covered tile is a single saturated surface (see change 4).
The topmost node sits at the skin temperature of its tile; a ground node beneath a canopy is evaluated at the temperature of the uppermost soil cell (`ground_surface_temperature`, see the naming note below), exactly as PALADYN does today.
Which node is topmost is fixed by which nodes are present, so the surface temperature of a node is a method of the node type and the surface alias, evaluated on the tile-resolved `fields` of `get_fields(state, tile, ...)`:

```julia
compute_surface_temperature(i, j, grid, fields, ::GroundNode, ::BareLandSurface) = fields.skin_temperature[i, j, end]
compute_surface_temperature(i, j, grid, fields, ::GroundNode, ::VegetatedLandSurface) = fields.ground_surface_temperature[i, j, end]
compute_surface_temperature(i, j, grid, fields, ::CanopyNode, ::VegetatedLandSurface) = fields.skin_temperature[i, j, end]
```

A configuration in which the ground beneath a canopy has its own solved temperature (see Future work) adds a method rather than changing one.

*Naming.* Two words are used deliberately and must be kept apart in docstrings and documentation:

- **Skin temperature** (`skin_temperature`) is the radiating temperature of the land surface: the temperature of the atmosphere-facing node, which sets the longwave emission and the sensible heat flux.
  There is exactly one per surface tile, owned by the skin scheme.
- **Surface temperature** is the temperature of the surface of a particular compartment, and which temperature that is depends on the configuration.
  For the topmost node it is the skin temperature; for the ground beneath a canopy it is the temperature of the top of the ground column, `ground_surface_temperature`, which is a layer temperature, not a radiating temperature.
  `compute_surface_temperature` returns the surface temperature of the node it is given, and its docstring states that this coincides with the skin only for the topmost node.

The fluxes read the surface temperature of the compartment they belong to, not the skin temperature as such.
In this PR the ground heat flux reads the ground node's surface temperature, which is the skin temperature in both configurations because the ground beneath a canopy conducts from the skin today (PALADYN); in a two-source scheme (see Future work) it would read a solved ground surface temperature instead, with no change to the ground heat flux interface.
The docstring of `compute_conductive_heat_flux` is written in those terms.

As part of this convention, the existing `ground_temperature` auxiliary and input (the temperature of the uppermost ground or soil cell, declared by the soil energy process and read by the skin scheme) is renamed `ground_surface_temperature`: it is the surface temperature of the ground medium, which lies beneath the skin by one conduction layer in the bare ground case and is the ground node's surface temperature under a canopy.
The rename touches the soil energy auxiliary, the inputs of the skin scheme, of the canopy node, and of the autotrophic respiration (`vegetation/.../autotrophic_respiration.jl`), the snow interface, the surface energy balance, `LandModel`, diagnostics, the tests (`test/surface/skin_temperature.jl`, `surface_tiles.jl`, `surface_tiles_solve.jl`, `test/snow/`, `test/differentiability/snow_model_diff.jl`, `test/reactant/correctness.jl`), `examples/simulations/soil_global.jl`, and the doc pages that name the variable.
The NumericalEarth.jl coupling does not read `ground_temperature`; it is affected by the keyword changes of change 10 instead.
The docstring of `VegetatedLandSurface` states that with a canopy the skin node *is* the canopy (longwave emission, sensible heat, and both canopy vapor paths share it) and the ground does not emit longwave independently.
A skin scheme per node was considered and rejected; see change 1b and Design alternatives.

**Flux interface.** The energy balance solver never sees conductances.
At a trial skin temperature it asks the turbulent flux scheme for the sensible and latent heat fluxes and the per-source water fluxes, and forms the residual `Rn − H − LE − G = 0`; that balance of fluxes is the abstraction, and the resistance network below is one implementation of it.
A scheme that is not a bulk transfer law (Priestley-Taylor, supply-limited evaporation) would be another `AbstractTurbulentFluxes` implementation without touching the solver or the nodes.

**Path conductances.** `DiagnosedTurbulentFluxes` computes the conductances once per cell before the solve of the snow-free tile, with one method per surface alias; for `VegetatedLandSurface` these are [WilleitPALADYN2016](@cite) Eq. 5 written out:

```julia
# VegetatedLandSurface
(; ground, canopy, energy) = surface
rₐ = compute_resistance(i, j, grid, fields, energy.turbulent_fluxes.aerodynamic_resistance, atmos, soil, vegetation)
rₐ_can = compute_resistance(i, j, grid, fields, ground.resistance, atmos, soil, vegetation)
β = compute_conductance_factor(i, j, grid, fields, ground, atmos, soil, vegetation)
f_can = compute_conductance_factor(i, j, grid, fields, canopy, atmos, soil, vegetation)
g_stm = fields.canopy_water_conductance[i, j, end]  # stomatal conductance computed by the vegetation
g_gnd = β / (rₐ + rₐ_can)
g_can = f_can / rₐ
g_trp = g_stm / (1 + g_stm * rₐ)

# BareLandSurface
(; ground, energy) = surface
rₐ = compute_resistance(i, j, grid, fields, energy.turbulent_fluxes.aerodynamic_resistance, atmos, soil, vegetation)
β = compute_conductance_factor(i, j, grid, fields, ground, atmos, soil, vegetation)
g_gnd = β / rₐ
```

The factors are evaluated through their node: `compute_conductance_factor(…, node, …)` forwards to the node's factor element together with whatever node state the element needs (the interception scheme for the canopy's `WetCanopyFraction`, nothing extra for the ground).

**Why no configurable topology.** Every realistic extension either adds a resistance in series on an existing edge (soil surface or litter resistance on the ground), adds a vapor path at an existing node (sunlit and shaded leaves), or adds a node (canopy air space, understory).
The first is a composite resistance type in the node's `resistance` slot, the second a new node type and alias, the third a new surface type with an internal node; none needs a series/parallel switch.
A bare ground node in parallel with a canopy node, weighted by vegetation cover, is not a network configuration but horizontal heterogeneity: the two surfaces have different temperatures and must be separate tiles with their own energy balances.
Within one tile, the parallel paths of the canopy configuration are vertically stacked nodes in the same air column sharing one skin temperature, which is the two-layer picture of Shuttleworth and Wallace with the canopy air space node eliminated.
Offering "parallel" as an option would invite encoding fractional cover in the wrong place.

**Network element types**, which are the parts a user swaps:

| Type | Replaces | Inputs |
|---|---|---|
| `ConstantDragResistance <: AbstractAerodynamicResistance <: AbstractResistance` | `aerodynamic_resistance(…, atmos)`, `ConstantAerodynamics` | drag coefficient `Cₕ`, windspeed |
| `GroundCanopyResistance <: AbstractResistance` | `aerodynamic_resistance(…, atmos, evtr, vegetation)`, `C_can` | LAI, SAI, windspeed |
| `SoilMoistureFactor`, `ConstantFactor`, `UnitFactor <: AbstractConductanceFactor` | `SoilMoistureResistanceFactor`, `ConstantEvaporationResistanceFactor` | soil saturation |
| `WetCanopyFraction <: AbstractConductanceFactor` | the direct read of `saturation_canopy_water` in `PALADYNCanopyEvapotranspiration` | canopy water store of `canopy.interception` |

`WetCanopyFraction` is the PALADYN wet fraction, the linear saturation of the canopy water store.
It is an element rather than a direct read because alternatives exist and are swappable without touching the node: the `(W / W_max)^(2/3)` form of CLM, or `ConstantFactor` for idealized tests.

A `GroundNode` without internal resistance and with `UnitFactor` as its evaporation factor gives `g_gnd = 1 / rₐ`, the saturated surface that the current `hydrology = nothing` fallback of `compute_latent_heat_flux` evaluates.
That fallback and the `Optional{AbstractSurfaceHydrology}` arguments of the energy balance are removed: a `LandSurface` always has a ground node, and `surface_hydrology = nothing` is no longer a `LandModel` configuration.

The stomatal conductance is not a surface element: it is computed by the vegetation process (`canopy_water_conductance`) and read by the canopy node, and alternative stomatal models belong in vegetation.
It enters the transpiration path as `g_stm / (1 + g_stm rₐ)` rather than as a resistance `1 / g_stm` because it can be exactly zero (leafless canopy), where the conductance form is finite and differentiable.

All elements share the kernel function signature

```julia
compute_resistance(i, j, grid, fields, element, atmos, soil, vegetation)
```

with `compute_conductance_factor` for the factors, which additionally receive the node state they read (see "Path conductances" above); `soil` and `vegetation` may be `nothing`.
The abstract field types of the nodes and of the turbulent flux scheme are the only constraint on what can be swapped in; they are checked by the keyword constructors, so nothing is validated at runtime.

### 2a. The skin component

```julia
abstract type AbstractSkin{NF} <: AbstractProcess{NF} end
```

replaces `AbstractSkinTemperature` and is held by `SurfaceEnergyBalance.skin` (today `skin_temperature`).
The field and the abstract type are named for the skin *state*, temperature and humidity, rather than for the temperature alone, and the implementations are renamed to say which humidity formulation they encode: `ImplicitSkinTemperature` becomes `ImplicitSaturatedSkin` and `PrescribedSkinTemperature` becomes `PrescribedSaturatedSkin`, otherwise unchanged.
Both imply a saturated skin: the humidity of the skin node is the saturation specific humidity at the skin temperature, and any sub-saturation is expressed by the conductance factors and series resistances of the paths, never by the skin itself.
The qualifier is kept on the prescribed variant because its latent heat flux still uses the saturation humidity at the prescribed temperature.
A future joint temperature–humidity solve (see Future work) is then `ImplicitSkin` without renaming anything else.

Rationale: in a network without internal nodes the intermediate humidities are eliminated analytically, so there is nothing to solve for.

### 3. The aerodynamic resistance moves from the atmosphere to the turbulent flux scheme

`ConstantAerodynamics`, `AbstractAerodynamics`, `drag_coefficient`, and the `aerodynamics` field of `PrescribedAtmosphere` are removed, as is `aerodynamic_resistance(i, j, grid, fields, atmos)`.

The aerodynamic resistance becomes a resistance parameterization held by `DiagnosedTurbulentFluxes`, the turbulent flux scheme of `SurfaceEnergyBalance`:

```julia
abstract type AbstractAerodynamicResistance{NF} <: AbstractResistance{NF} end

@parameterized @kwdef struct ConstantDragResistance{NF} <: AbstractAerodynamicResistance{NF}
    "Bulk transfer coefficient for heat and moisture"
    @param Cₕ::NF (bounds = Positive,)
end

struct DiagnosedTurbulentFluxes{NF, AerodynamicResistance <: AbstractAerodynamicResistance{NF}} <: AbstractTurbulentFluxes{NF}
    "Aerodynamic resistance rₐ between the topmost node and the atmospheric reference height"
    aerodynamic_resistance::AerodynamicResistance
end
```

with `rₐ = 1 / (Cₕ Vₐ)`, exactly the current formula with the current default `Cₕ`, so this change is bit-for-bit reproducible.
It is the edge from the topmost node to the atmosphere and governs the sensible heat flux and snow sublimation as well as every vapor path.
The abstract intermediate type exists so that a roughness-based implementation, reading the roughness lengths of the topmost node, can be added later without touching the surface or the turbulent flux scheme (see Future work).

The current callers of `aerodynamic_resistance(…, atmos)` (the sensible heat flux, the `hydrology = nothing` fallback of the latent heat flux, the ET conductances of both schemes, and `compute_sublimation_conductance` in `evapotranspiration_base.jl`) will instead take the turbulent flux scheme's aerodynamic resistance element and `atmos` (for wind and humidity); the fallback is removed (see change 2).

### 4. Snow tiles

The snow surface tiling of #330 is kept unchanged in physics and in mechanism; the refactor only changes who declares the tile variables of the vapor paths:

- The tile markers `SnowFree` and `SnowCovered`, the namespaces `snow_free` and `snow`, `variables(seb, snow)`, the tile-aware `get_fields` and `auxiliary_fields`, the three launches of `solve_surface_energy_balance!`, the aggregation kernel, and the melting-point cap of the snow-covered skin all stay with the energy balance component.
- `variables(surface::LandSurface, snow)` composes `variables(surface.energy, snow)` with the node and runoff variables, and the tile replication that `variables(evtr, snow)` does today moves to `DiagnosedTurbulentFluxes`: the path conductances stay at the root, the per-path ET fluxes are replicated in `snow_free`, and `sublimation_conductance` and `sublimation` are declared in `snow`.
- The sublimation kernel functions (`compute_sublimation_conductance`, `compute_sublimation_flux`, `compute_sublimation!`, `compute_grid_sublimation!`) move from `evapotranspiration_base.jl` to the turbulent flux scheme, since they are the snow-covered tile's turbulent vapor flux and already depend only on `rₐ`, the atmosphere, and the constants.
- The snow-covered tile stays a single saturated surface with conductance `1 / rₐ`; the ground node's `evaporation_factor` and internal resistance do not apply to it.
  This is documented on `GroundNode`, and the stale claim in the current ET docstrings that the ground resistance factor applies to sublimation is dropped.
- `compute_grid_evapotranspiration!` dispatches on the surface alias instead of the ET scheme to form the grid-cell means `(1 − f_snow)·E` of the per-path fluxes.
- `PrescribedSurfaceEnergyBalance` keeps its untiled specializations, with the ET network still evaluated on the `snow_free` namespace at the prescribed skin temperature and aggregated, as today.

No separate snow node is added to the resistance network; snow is represented by tiling, not by a network configuration.
This is the same reason the plan has no "parallel" topology (see change 2): horizontal heterogeneity with distinct surface temperatures is tiling.

### 5. Fused kernel

`solve_surface_energy_balance!(state, grid, surface::LandSurface, constants, atmos, snow)` replaces the current entry point and the ET part of `SurfaceHydrology.compute_auxiliary!` (the separate conductance launches per tile).
Without snow it is one launch; with snow it is the three launches of #330 (snow-free tile, snow-covered tile, aggregation).
Per cell, the snow-free tile kernel:

1. computes the resistances, conductances, and factors of the nodes, and from them the path conductances, into the auxiliary fields (`ground_evaporation_conductance`, `canopy_evaporation_conductance`, `transpiration_conductance`, kept with their current names);
2. runs the skin temperature solve (`ImplicitSaturatedSkin`) or reads the input (`PrescribedSaturatedSkin`) where the residual evaluates the radiative, sensible, latent, and ground heat fluxes from the stored conductances exactly as now;
3. stores the final per-path ET fluxes (`evaporation_ground`, `evaporation_canopy`, `transpiration`) and the four energy fluxes at the converged skin temperature.

The snow-covered tile kernel computes `sublimation_conductance = 1 / rₐ`, solves and caps its skin temperature, and stores the sublimation and energy fluxes, as today.
The `if !isnothing(hydrology)` branch of the current snow-free kernel disappears, since the nodes are always present and the per-alias methods replace the conditional.

The separate `compute_auxiliary!` for the surface keeps only what does not depend on the skin temperature and is needed by other processes before the solve: the interception auxiliaries (through the canopy node), then the runoff (see change 7), and the albedo (through the energy balance).
This resolves the `TODO` in both ET `compute_auxiliary_kernel!`s about merging conductances back into `fields`, since conductances are now computed and consumed in the same kernel.

`compute_surface_energy_fluxes!` (the non-solving variant) is kept for prescribed turbulent fluxes and for diagnostics.

### 6. Prescription

- `radiative_fluxes`, `turbulent_fluxes`, `conductive_heat_flux`, and `albedo` keep their `Prescribed`/`Diagnosed` variants, unchanged in meaning.
- `PrescribedSaturatedSkin` remains available as the `skin` of `SurfaceEnergyBalance`; the paths are still evaluated, only the root solve is skipped.
- `PrescribedTurbulentFluxes` reads `sensible_heat_flux` and `latent_heat_flux` as inputs for the energy balance; the network water fluxes (`ground_evapotranspiration_flux` for the soil sink, the canopy evaporation for the interception store, the sublimation for the snow) are still evaluated from the nodes at the skin temperature, exactly as today.
  The energy and water budgets are therefore not forced to be consistent in this configuration; deriving the water flux from the prescribed latent heat flux was considered and rejected (see Design alternatives).
  `ImplicitSaturatedSkin` with prescribed turbulent fluxes remains a valid configuration, as in the current tests.
- The all-prescribed `PrescribedSurfaceEnergyBalance` alias is kept unchanged, including its `albedo` keyword and untiled specializations; `LandSurface(NF; energy = PrescribedSurfaceEnergyBalance(NF))` replaces the old `LandModel(surface_energy_balance = PrescribedSurfaceEnergyBalance(NF))`.

### 7. Surface runoff is a component of the surface, diagnosed from the ground node's store

`LandSurface` carries `runoff::AbstractSurfaceRunoff` (default `DirectSurfaceRunoff`).
It is independent of the resistance network, and its methods dispatch on the surface alias and the ground node.
The ponded water store `surface_water` (today `surface_excess_water`) belongs to `GroundNode` (see change 2); the runoff scheme reads it, writes the `surface_runoff` and `infiltration` auxiliaries, and computes the store's tendency, with the arithmetic of today's `DirectSurfaceRunoff`.
The runoff files stay in `src/processes/surface/runoff/`.

The surface's auxiliary pass runs the runoff in its own kernel launch after interception, not inside the fused network kernel of change 5, so the kernel fusion problem from #192 does not return.
The surface's tendencies are the interception store (through the canopy node) and the ground's ponded water store (through the runoff).

The runoff has three narrow interfaces, which keep it relocatable (see Future work):

- It reads the water reaching the ground through the existing interface method `soil_surface_water_flux` (today in `canopy_interception.jl`, taking the interception scheme), which moves to the surface and dispatches on the surface alias:
  ```julia
  soil_surface_water_flux(i, j, grid, fields, surface::AbstractLandSurface, snow)
  ```
  The rainfall reaching the ground is `rainfall_ground` of the canopy node's interception for `VegetatedLandSurface` and the atmosphere's `rainfall` for `BareLandSurface` (today supplied by the passthrough of `NoCanopyInterception`).
  The snow-aware part of the function (only the snow-free fraction of the rain reaches the soil directly, plus the snow meltwater outflow) is unchanged.
- It reads the top-layer hydraulic conductivity and saturation from the soil through the existing kernel functions.
- It writes `infiltration`, which the soil uses as its top boundary condition, as now.

The soil closure keeps its optional surface argument (passed by `LandModel` as `surface`) and takes the runoff and the ground's store from it to route excess water into the ponded water pool.
The choice between routing and discarding is made by dispatch on that argument (a method for `AbstractLandSurface` and one for `nothing`) rather than by the `isnothing` ternaries in `closure!`, `invclosure!`, `compute_tendencies!`, and `implicit_closure!` of `soil_coupled.jl`.
Those ternaries are host-side, so this is cleanup for consistency with the dispatch rule, not a kernel requirement.

`ground_evapotranspiration_flux(i, j, grid, fields, surface)` is kept as the soil water sink interface, with the ET scheme argument replaced by the surface.

**Why not `SoilHydrology`.** The deciding reason is scope.
The soil model represents the soil column and the transport processes within it; its top boundary is a flux input, in the same way that its bottom boundary is a drainage flux.
Runoff is what the broader hydrological system does with the water the column does not take, and its natural extensions (lateral routing, saturation-excess runoff over a hillslope, river and lake storage) all lie outside the column.
Keeping runoff out of the soil keeps the soil a column model and leaves catchment-scale hydrology to the surface now and to a top-level hydrology component later (see Future work).

The division of labor at the boundary follows from that scope.
The soil owns `infiltration_capacity`, a property of the soil (top-layer conductivity and saturation).
The surface owns the partitioning of the water arriving at the ground into infiltration, ponding, and runoff, which is a supply-versus-capacity question at the interface.
The realized infiltration flux is the interface between the two: the soil says how much it can take, the surface says how much arrives and what happens to the rest.
The surface therefore does not decide a soil property when it writes `infiltration`; it resolves the boundary.

Several land models (CLM, Noah-MP, JULES) group infiltration and runoff with soil hydrology, and the move is technically feasible here; an earlier version of this plan did it and passed the test suite (see Design alternatives).
The scope argument, not implementation difficulty, is what settles the placement.
Two pieces of that attempt carry over: the dispatch-based routing decision above, and a test that a standalone `SoilModel` declares no runoff state.

**Why not a top-level component.** The components of `LandModel` (ground, snow, vegetation, atmosphere, and the surface) are compartments or interfaces between them; runoff is a process.
A top-level hydrology component holding only runoff would mix those levels of abstraction and would own nothing the surface cannot own just as naturally.
See Future work for when such a component would be warranted.

**Why the store is on the ground node but the scheme is not.** The ponded water is the ground compartment's state, so the ground node declares it, in the same way the canopy node's interception declares the canopy water.
The runoff scheme is not inside the node because it is the process that connects compartments: it needs the throughfall from the canopy above and the meltwater from the snow, and it resolves the boundary with the soil below.
It runs once per grid cell after those inputs are known, whereas the node's network elements are evaluated per tile on the snow-free tile.
Should a top-level hydrology component be created later (see Future work), the runoff scheme relocates and the store stays with the ground.

### 8. Interception stays with the canopy node

`CanopyNode` holds `interception::AbstractCanopyInterception` (default `PALADYNCanopyInterception`; see change 2).
The node's `WetCanopyFraction` reads the saturation of the store, and the interception tendency continues to read the canopy evaporation flux from the turbulent flux auxiliaries; the ET–interception coupling is unchanged.
`NoCanopyInterception` becomes unreachable, since the no-canopy case is `canopy = nothing`, and is deleted along with the vegetation-free compatibility dispatch in `evapotranspiration_base.jl`.

### 9. Model-level changes

- `LandModel`: the `surface_energy_balance` and `surface_hydrology` fields are replaced by one `surface::AbstractLandSurface`.
  Defaults: `LandSurface(NF; canopy = nothing)` when `vegetation === nothing`, else `LandSurface(NF)`.
  The `initialize!`, `compute_auxiliary!`, `compute_boundary_conditions!`, `compute_tendencies!`, `closure!`, and `invclosure!` methods pass `surface` where they currently pass `surface_hydrology` or `surface_energy_balance`.
- `SurfaceEnergyModel` becomes `LandSurfaceModel`, wrapping an `AbstractLandSurface` with a prescribed atmosphere and optional prescribed ground inputs.
  The file `src/models/surface/surface_hydrology_model.jl` is stale dead code (never included in `models.jl`, undefined supertype) and is deleted.
- `compute_snow_interface_fluxes!` and `snow_interfaces.jl` keep taking the energy balance (`surface.energy`), on which `compute_snow_top_fluxes!` dispatches to distinguish the tiled and the prescribed balance.
- `diagnostics/surface_fluxes.jl` dispatches on the surface alias and the tile marker instead of `SurfaceEnergyBalance` and the ET scheme.

### 10. Removed and renamed public names

Exports live in `src/processes/processes.jl` and `src/models/models.jl`.

Removed: `SurfaceHydrology`, `BareGroundEvaporation`, `PALADYNCanopyEvapotranspiration`, `NoCanopyInterception`, `ConstantAerodynamics`, `SoilMoistureResistanceFactor`, `ConstantEvaporationResistanceFactor`, `SurfaceEnergyModel` (and the unexported, never-included `SurfaceHydrologyModel` file).

Removed (abstract): `AbstractSkinTemperature`, `AbstractSurfaceHydrology`, `AbstractEvapotranspiration`, `AbstractAerodynamics`.

Renamed types: `ImplicitSkinTemperature` becomes `ImplicitSaturatedSkin` and `PrescribedSkinTemperature` becomes `PrescribedSaturatedSkin` (see change 2a); `AbstractGroundHeatFlux`, `DiagnosedGroundHeatFlux`, and `PrescribedGroundHeatFlux` become `AbstractConductiveHeatFlux`, `DiagnosedConductiveHeatFlux`, and `PrescribedConductiveHeatFlux` (see change 1a).

Renamed variables: `ground_temperature` becomes `ground_surface_temperature` (see the naming note under change 2), `surface_excess_water` becomes `surface_water` (see change 7), and `ground_heat_flux` becomes `conductive_heat_flux` (see change 1a); `skin_temperature` and `soil_heat_flux` are unchanged.

Added (exported): `LandSurface`, `BareLandSurface` and `VegetatedLandSurface` (type aliases), `GroundNode`, `CanopyNode`, `ConstantDragResistance`, `GroundCanopyResistance`, `SoilMoistureFactor`, `ConstantFactor`, `UnitFactor`, `WetCanopyFraction`, `LandSurfaceModel`.

Added (abstract, not exported): `AbstractLandSurface`, `AbstractSkin`, `AbstractResistance`, `AbstractAerodynamicResistance`, `AbstractConductanceFactor`.
Abstract types are not public names; users extend them by qualified reference (`Terrarium.AbstractLandSurface`).

Renamed keywords and fields: `LandModel(grid; surface_energy_balance = …)` becomes `LandModel(grid; surface = …)`, and `SurfaceEnergyBalance(NF; skin_temperature = …, ground_heat_flux = …)` becomes `SurfaceEnergyBalance(NF; skin = …, conductive_heat_flux = …)`.

The package is pre-1.0 and no deprecation shims are added.
Downstream users known to be affected: `examples/simulations/speedy_wet_land.jl`, `test/reactant/setup.jl`, `benchmark/model_configurations.jl`, `benchmark/profiling/common.jl`, and the NumericalEarth.jl coupling (`ext/NumericalEarthTerrariumExt/terrarium_land_simulations.jl` uses the renamed keywords, `PrescribedSkinTemperature`, and `PrescribedGroundHeatFlux`, and `terrarium_exchanger.jl` reads and writes `state.ground_heat_flux`; handled in that repository).

### 11. Variable ownership after the refactor

| Variable | Owner | Kind |
|---|---|---|
| `skin_temperature` | `SurfaceEnergyBalance.skin` (`ImplicitSaturatedSkin` / `PrescribedSaturatedSkin`) | prognostic / input |
| `ground_surface_temperature` (renamed from `ground_temperature`) | soil energy (auxiliary); the skin scheme (conduction inversion), `VegetatedLandSurface`, and the autotrophic respiration (inputs) | auxiliary / input |
| `*_conductance`, `evaporation_*`, `transpiration` | `DiagnosedTurbulentFluxes` (fluxes replicated in `snow_free` with snow) | auxiliary |
| `snow.sublimation_conductance`, `snow.sublimation`, root `sublimation` | `DiagnosedTurbulentFluxes` (moved from the ET scheme) | auxiliary |
| `snow_free.*`, `snow.*` energy balance variables, `snow.snow_melt_energy_flux` | `SurfaceEnergyBalance` | unchanged |
| `sensible_heat_flux`, `latent_heat_flux` | `DiagnosedTurbulentFluxes` / `PrescribedTurbulentFluxes` | auxiliary / input |
| radiative flux variables | unchanged | unchanged |
| `conductive_heat_flux` (renamed from `ground_heat_flux`, root and both tiles) | `DiagnosedConductiveHeatFlux` / `PrescribedConductiveHeatFlux` | auxiliary / input |
| `canopy_water`, interception auxiliaries | `CanopyNode.interception` | unchanged |
| `surface_water` (renamed from `surface_excess_water`) | `GroundNode` (declared); tendency computed by `runoff` | prognostic |
| `surface_runoff`, `infiltration` | `runoff` | auxiliary |

### 12. Suggested commit sequence

The change is large enough that it should be landed as a sequence of commits on one branch, each leaving the test suite green:

1. Generate and commit the reference values for the equivalence tests from the base revision (a data file under `test/` with the script that produced it, see Testing).
2. Introduce `AbstractResistance`, `AbstractAerodynamicResistance`, `AbstractConductanceFactor`, and the concrete types; migrate `aerodynamic_resistance` callers; remove `ConstantAerodynamics`.
   No behavior change.
3. Introduce `AbstractLandSurface`, `GroundNode`, `CanopyNode`, `LandSurface` with its aliases, the per-tile fused kernels, the node-owned stores, and the moved sublimation; switch `LandModel`, the standalone model, the snow interface, and the diagnostics to the surface type; delete the old types in the same commit.
   The tile plumbing of #330 (`variables(…, snow)`, tile-aware field accessors, the three launches, the aggregation) is written against `AbstractSurfaceHydrology` and `AbstractEvapotranspiration`, so keeping the old types working beside the new ones would mean carrying two copies of it; a single switch-over commit, checked against the stored reference values, avoids that.
4. Rename `ground_temperature` to `ground_surface_temperature`.
5. Update exports, docs, examples, and benchmarks.

Step 2 can be a separate PR since it is independently reviewable.

## Testing and verification

- **Equivalence tests** (step 3, then kept): `LandSurface(NF; canopy = nothing)` reproduces `SurfaceEnergyBalance + BareGroundEvaporation` and `LandSurface(NF)` reproduces `SurfaceEnergyBalance + PALADYNCanopyEvapotranspiration` on the existing `LandModel` test configurations, with and without snow, for the skin temperatures (root and both tiles), all four energy fluxes, the three ET component fluxes, and the sublimation.
  Since the arithmetic is unchanged, the target is bit-for-bit equality, with roundoff tolerance accepted only where the fused kernel reorders a floating-point sum.
  These tests are written against reference values generated at the base revision by a committed script and stored as a data file under `test/`, so the values have provenance and the tests survive deletion of the old types.
- **Unit tests** per resistance and factor type, and for `compute_surface_temperature` of each node on each surface alias.
- **Constructor checks**: `LandSurface` rejects a ground without an internal resistance under a canopy, a ground with one without a canopy, and a canopy with an internal resistance.
- **Prescribed tests**: `PrescribedSurfaceEnergyBalance` as `energy` with and without snow (untiled, ET network evaluated at the prescribed skin); `PrescribedSaturatedSkin` with and without a canopy.
- **Snow tests**: the existing tile tests (`test/surface/surface_tiles.jl`, `test/surface/surface_tiles_solve.jl`, `test/surface/skin_temperature.jl`, `test/surface/turbulent_fluxes.jl`) ported to the new types unchanged in their assertions, including the energy conservation check of the tile aggregation.
- **Runoff tests**: `test/surface/hydrology/surface_runoff_tests.jl` stays with the surface tests and gains tests for `soil_surface_water_flux` on both surface aliases with and without snow, a test that `surface_water` is declared by the ground node and advanced by the runoff, and a test that a standalone `SoilModel` declares no runoff state.
- **Conservation**: the existing coupled water and energy budget checks in `test/coupled_models/land_model_tests.jl` must still pass.
- **Differentiability**: `test/differentiability/prescribed_seb_diff.jl` ported to `LandSurface` with `PrescribedSurfaceEnergyBalance`; a new Enzyme test differentiating `solve_surface_energy_balance!` of the canopy configuration with respect to `Cₕ` and `C_can`.
- **Reactant**: `test/reactant/setup.jl` configurations ported; the fused kernel must raise to StableHLO, which means the path evaluation must contain no reachable throw path.
- **Type stability and allocations**: `@inferred` and zero-allocation checks on the fused kernel function with and without a canopy node, following the existing pattern in `test/surface/seb_tests.jl`.
- Full suite via `Pkg.test()`, Enzyme suite via `Pkg.test(; test_args=["enzyme"])`, draft doc build.

## Documentation changes

- New section `docs/src/processes/land_surface/` replacing both `surface_energy/` and `surface_hydrology/`: overview (compartments and the solver, network concept, nodes and resistances, snow tiles versus network nodes), `LandSurface` and its aliases, `GroundNode` (with the surface water store), `CanopyNode` (with canopy interception), the surface energy balance (skin, radiative, turbulent, and ground heat fluxes, albedo, diagnosed and prescribed, and the tiles), resistances and factors (including `WetCanopyFraction`), skin (temperature and humidity, and which node sits at the skin in each configuration), radiative fluxes, ground heat flux, albedo, and surface runoff.
- `canopy_interception.md` moves under the `CanopyNode` page and `surface_runoff.md` under the land surface section, with a short note on why runoff is a surface process rather than part of the soil hydrology.
- `docs/src/processes/atmosphere/atmosphere.md` loses the aerodynamic resistance subsection, and `docs/src/processes/atmosphere/aerodynamics.md` is removed.
- `docs/src/models/land_model.md`, `docs/src/running/configuring.md`, `docs/src/extending/core_interfaces.md`, and `docs/src/extending/coupling_processes.md` updated for the new field names and interfaces.
- `docs/make.jl` page tree updated accordingly.
- Docstrings for every new type, `initialize!`/`compute_auxiliary!`/`compute_tendencies!` dispatch, and kernel function, per the repository rules.
  The PALADYN citation moves to `LandSurface` and `GroundCanopyResistance`.

## Known limitations

- The path representation covers only networks whose single shared node is the atmosphere.
  A canopy air space (Shuttleworth and Wallace, 1985) needs an internal node with its own temperature and humidity balance and cannot be expressed by adding paths.
  It will require a new surface type with an internal node, not an extension of an existing one.
- The aerodynamic resistance keeps the constant bulk drag coefficient.
  Surface roughness and stability corrections are deferred (see Future work).
- The skin is always saturated at its temperature.
  Sub-saturation is representable only through path factors and series resistances.
- There is one skin temperature per surface tile, so the ground beneath a canopy is always evaluated at the soil temperature.
- The snow-covered tile is a single saturated surface; the canopy does not exist on it and no vapor path other than sublimation is represented there.
- With `PrescribedTurbulentFluxes`, the prescribed latent heat flux and the network water fluxes are not forced to be consistent, as today.
- No deprecation path; downstream code must be updated in lockstep.

## Future work

- **Penman-Monteith** as `PenmanMonteith <: AbstractSurfaceEnergyBalance`, a sibling of `SurfaceEnergyBalance` in the `energy` slot.
  Penman-Monteith is a different closure of the energy balance, not a different solver for the same one: it linearizes the saturation humidity about the air temperature and eliminates the skin temperature with net radiation held fixed, giving `LE = [Δ (Rn − G) + ρ cₚ (q_sat(Tₐ) − qₐ) / rₐ] / [Δ + γ (1 + rₛ / rₐ)]`.
  The implementation holds `radiative_fluxes`, `conductive_heat_flux`, and the aerodynamic resistance, has no `skin` field, computes `LE` from the closed form and `H = Rn − G − LE`, and diagnoses the skin temperature afterwards from `H = ρ cₚ (Tₛ − Tₐ) / rₐ` as an auxiliary rather than a prognostic.
  It reads the same nodes as `SurfaceEnergyBalance`: `rₛ` is the inverse of the summed path conductances of `BareLandSurface`, and the same elimination with the two node temperatures of `VegetatedLandSurface` is the Shuttleworth-Wallace derivation.
  A `LinearizedSkinTemperature <: AbstractSkin` is a separate, optional item: a one-step closed-form solve of the residual of `SurfaceEnergyBalance` linearized about `Tₐ`, with the fluxes then evaluated at that `Tₛ` with the full saturation humidity.
  That is a cheaper solver for the same nonlinear balance, close to but not identical with Penman-Monteith, and it needs the turbulent scheme's `rₐ` and summed conductances inside the skin, so it should only be added if the solver cost of `ImplicitSaturatedSkin` turns out to matter.
- **Ground skin beneath a canopy.** A second solved temperature for the ground compartment under a canopy.
  Requires radiation reaching the ground through the canopy, a ground sensible heat path through `rₐ_can + rₐ`, and a ground energy balance; the turbulent and ground heat fluxes then become per-compartment quantities.
  The partition of radiation between canopy and ground is not a job for the nodes: it belongs to a canopy radiative transfer scheme (Beer's law or two-stream, as in CLM and ClimaLand) in the vegetation model component, and likewise to the snow component for a snowpack, with the surface's `radiative_fluxes` remaining the atmosphere-facing budget.
  The nodes get no radiation hook now that they would later lose.
- Canopy air space surface type with an internal node.
  This is also the natural point to separate the leaf, air space, and ground temperatures.
- **Joint skin state solve.** A new `AbstractSkin` implementation that solves skin temperature and skin humidity together as one fixed point, required once a stability-corrected aerodynamic resistance makes the transfer coefficients depend on the skin humidity.
- **Surface roughness** (deferred from Rev 1 as new physics).
  Roughness is a property of each compartment: bare soil, canopy, and snow have different `z₀ₘ` and `z₀ₕ`.
  Outline: each node (and the snow-covered tile) gains a `roughness` element holding its roughness lengths, and a second `AbstractAerodynamicResistance` implementation, `LogLawDragResistance`, reads the roughness of the topmost node and computes the neutral bulk resistance `rₐ = ln(z_ref / z₀ₘ) ln(z_ref / z₀ₕ) / (κ² Vₐ)` from it and the atmosphere's reference height (`altitude` on `PrescribedAtmosphere`).
  It is a drop-in replacement for `ConstantDragResistance` in `DiagnosedTurbulentFluxes`, which stays as the alternative and ignores the nodes' roughness.
  Since the log law cannot reproduce a constant `Cₕ` at every reference height, that PR should decide the public default and regenerate reference values if it changes.
  A vegetation-dependent canopy roughness (from canopy height) is then a roughness element on the canopy node that reads the vegetation, and an atmosphere coupling needing momentum drag reads the same node property.
  Follow-ups on the same track: stability-corrected (Monin-Obukhov) resistance.
- **Top-level hydrology component.** Soil handles vertical water movement within the column.
  A top-level hydrology component would have a coherent scope of its own if it owned the water that leaves or bypasses the column: surface runoff and ponded water at the top, subsurface drainage or baseflow at the bottom, an aquifer or groundwater store below the soil with its own water table, subgrid redistribution such as TOPMODEL-style saturation-excess runoff, and eventually lateral routing between cells into rivers, lakes, or wetlands.
  Its overlap with the soil would be mostly at boundaries: infiltration and drainage are the soil's top and bottom fluxes, which this component would compute.
  The one real overlap is the water table, which the soil currently diagnoses from saturation; an aquifer model would have to decide which component owns it.
  Criterion for creating it: there is state that no compartment can naturally own, such as an aquifer store, river storage, or anything that couples cells laterally.
  Ponded water does not meet that bar.
  Because the runoff keeps the three narrow interfaces of change 7, moving it from the surface into such a component would be a relocation, not a redesign; the ground's `surface_water` store would stay with the ground node, as ClimaLand's `SurfaceWater` stays a surface quantity.
- Blended canopy/ground albedo when a canopy node is present.

## Design alternatives considered

The design above was reached through several rounds of drafting.
The alternatives below were considered and set aside; each entry records the reason so that the question need not be reopened without new information.

- **Surface runoff in `SoilHydrology`.** Implemented first and reverted: the soil never ran, declared, or used the runoff, which needs throughfall and snowmelt and so ran after the surface and snow, outside the soil's auxiliary call, with its pool declared by `LandModel` on the soil's behalf.
  Those findings are fixable (a second soil entry point and a water influx input on `SoilModel`), so the placement is settled by scope; see "Why not `SoilHydrology`" under change 7.
- **Deriving the water flux from a prescribed latent heat flux.** An earlier revision proposed `E = H_l / (ρ_w L_v)` as the soil sink under `PrescribedTurbulentFluxes`.
  Rejected: it would change the current behavior (the network is evaluated at the skin temperature today), it has no partition into the ground, canopy, and transpiration paths that the soil sink (`ground_evapotranspiration_flux` excludes canopy evaporation), the interception store, and the snow each need, and under snow it would route sublimation into the soil.
- **Albedo on `LandSurface`.** An earlier revision moved `albedo` out of `SurfaceEnergyBalance` because other processes need it before the solve.
  Reverted: the albedo is already diagnosed per tile by the energy balance's own `compute_auxiliary!` before the solve, and moving it would have changed the `PrescribedSurfaceEnergyBalance` alias and its `albedo` keyword for no gain.
- **A data-driven `ResistanceNetwork`.** The first drafts described each surface type's network as data: `ResistancePath` objects holding series resistances and a conductance factor, later refined to field-free paths referring to named components of the surface by `Symbol` type parameters, with a `@generated` evaluator that deduplicated shared elements and a host-side `validate_network`.
  It was implemented with unit tests and then withdrawn as over-engineered: the only two networks in scope are fixed by the surface configuration, the generic topology bought nothing a user needed, and the deduplication it solved was an artifact of the path representation.
  The surviving pieces are the element types (resistances and conductance factors) and the `g / (1 + g rₐ)` treatment of the stomatal conductance.
- **A series/parallel topology switch.** Considered as the user-facing form of the above and rejected.
  Every realistic extension is a series resistance on an existing edge, a new vapor path at an existing node, or a new node; and a bare ground node in parallel with a canopy node is horizontal heterogeneity, which belongs to tiling.
  See "Why no configurable topology" under change 2.
- **Pass-through elements.** `WetCanopyFraction` (reading the interception scheme's canopy saturation) and `CanopyWaterConductance` (reading the vegetation's stomatal conductance) were element types in early drafts and were dropped as single field reads with no alternative implementation.
  Revision 2 reinstated `WetCanopyFraction` as the canopy node's factor, since alternatives (the CLM `(W / W_max)^(2/3)` form, a constant) exist; Revision 3 named the field `wet_fraction` after a review comment that its meaning differs from the ground's moisture limitation.
  `CanopyWaterConductance` stays dropped; an alternative stomatal model belongs in vegetation, not on the surface.
- **A `hydrology` component beside `energy`.** Revision 2 grouped the interception and the runoff into a reshaped `SurfaceHydrology`, on the argument that they form one liquid water pipeline parallel to the energy balance.
  The review of #344 preferred a compartment-oriented layout in which each physical domain owns its prognostic store (canopy water on the canopy, ponded water on the ground), with the energy balance as the solver configuration.
  Revision 3 adopted that: the stores moved to the nodes, the hydrology component was removed, and the runoff scheme stayed a surface component because it is the process that connects compartments (see change 1b and "Why the store is on the ground node but the scheme is not" under change 7).
  The "canopy present if and only if interception present" invariant is again structural.
- **Runoff on the ground node.** The ground node owns the ponded water store; the runoff scheme is not inside the node because it connects compartments and runs once per grid cell, not per tile; see change 7.
- **A `roughness` slot on the surface.** Reserved for a future roughness parameterization in early drafts, then relegated to the aerodynamic resistance implementation.
  Revision 3 made roughness a future property of the nodes, since each compartment has its own roughness lengths (review comment of #344); see change 3 and the surface roughness entry in Future work.
- **A skin scheme per node.** Each node held `skin::Optional{AbstractSkin}`, with `nothing` on the ground under a canopy, so that the node temperatures were stated in data and a ground skin beneath a canopy had an explicit hook.
  Rejected, and raised again in the review of #344: `ImplicitSaturatedSkin` is the solver of the one energy balance, not a property of a node, so almost all combinations were degenerate (a prognostic skin on one node and an implicit one on another) and the "exactly one skin" invariant had to be enforced by hand.
  A second solved temperature needs more than a second skin: radiation reaching the ground through the canopy, a ground sensible heat path through `rₐ_can + rₐ`, and a ground energy balance; see change 1b and the ground skin entry in Future work.
- **`solver` as the field name for the skin scheme.** Considered in Revision 3 to match the "solver configuration" reading of `energy`.
  Kept as `skin`: once the implementations are named for the skin state they close (`ImplicitSaturatedSkin`), `energy.skin` reads naturally and `energy.solver` does not, and the `RootSolver` inside the implicit scheme already has a `solver` field.
- **Where the aerodynamic resistance lives.** Considered on the topmost node (so that the slot moved between types), on a network configuration type, and on the turbulent flux scheme.
  It is on `DiagnosedTurbulentFluxes`, since it is the edge to the atmosphere that the turbulent flux scheme owns and every network has exactly once; nodes hold only internal edges.
- **Flat fields versus containers.** Several groupings of `LandSurface` were tried: the nodes and all flux schemes as sibling fields; separate `BareLandSurface` and `VegetatedLandSurface` *types*; a `sources` configuration type (`BareGround`, `CanopyGround <: AbstractVaporSources`) owning the ground/canopy coupling and its defaults; a `hydrology` component (Revision 2); and the present form with `ground` and `canopy` as compartments owning their stores, the network named by type aliases, `energy` as the solver, and `runoff` as the process between the stores.
  Separate surface types duplicated the shared components.
  The configuration type was tried twice and dropped as over-engineered: it added a level of hierarchy, two type names, and an abstract type to express a coupling that one default and one host-side check cover.
  The energy balance groups the skin with the three flux schemes it closes.
- **Node naming.** The node types were first `GroundSource` and `CanopySource`.
  "Source" describes the common direction of one flux rather than what the objects are (they are sinks under deposition and the canopy also carries the sensible heat path), and a future canopy air space node is not a source at all.
  Renamed `GroundNode` and `CanopyNode`, the vocabulary of resistance network diagrams and of this plan's prose.
- **The resistance network as the interface.** A colleague argued for staying at the level of a balance of fluxes rather than committing to a resistance model, since bulk transfer laws cannot express every evaporation formulation (Priestley-Taylor, supply-limited evaporation).
  Accepted at the interface level: the solver depends on fluxes at a trial skin temperature, and the resistance network is one implementation; see "Flux interface" under change 2.
- **A separate `PrescribedLandSurface` type.** Early drafts removed `PrescribedTurbulentFluxes` from the network types and added an all-prescribed surface type.
  Reusing `AbstractTurbulentFluxes` inside `SurfaceEnergyBalance` keeps the existing `Prescribed`/`Diagnosed` pairs and the `PrescribedSurfaceEnergyBalance` alias, so no second surface type is needed; see change 6.
- **Penman-Monteith as a skin solver.** Early drafts listed `LinearizedSkinTemperature` as the Penman-Monteith route.
  Penman-Monteith is a different closure of the balance rather than a different solver, so it is an `AbstractSurfaceEnergyBalance` implementation; see Future work.
- **A `skin_humidity` auxiliary.** Proposed as a diagnostic of the effective humidity of the atmosphere-facing node and removed as unused by any process.

## Revision log

The plan has not yet been approved; the designs considered during drafting are summarized in the preceding section.

### Revision 1 (2026-12-12), Claude Fable 5.1 (`claude-fable-5-1`), Claude Code (VS Code extension)

> Review the current state of this refactoring plan critically and provide feedback for further revisions.

A review of the plan against the code at the base revision found that it described the surface energy balance as it was before the snow surface tiling of #330, and several smaller factual errors.
Changes:

- Background and changes 2, 4, and 5 rewritten for the snow tiles: one skin temperature per tile, the three launches with snow, the tile namespaces and accessors kept with the energy balance, the ET tile replication and the sublimation kernel functions moved to `DiagnosedTurbulentFluxes`, and the untiled `PrescribedSurfaceEnergyBalance` kept.
- The solve stays in `compute_boundary_conditions!`, where it is called today, instead of becoming the energy balance's `compute_auxiliary!`.
- `albedo` moved back into `SurfaceEnergyBalance` (reviewer decision).
- The derived water flux under `PrescribedTurbulentFluxes` dropped in favor of the current behavior.
- `ground_water_influx` replaced by the existing `soil_surface_water_flux`, moved to the surface.
- The `ground_temperature` rename kept in this PR (reviewer decision) with its full footprint listed; the NumericalEarth.jl coupling is affected by the renamed keywords, not by the variable.
- The `hydrology = nothing` fallback stated as removed, with the `UnitFactor` ground node as its replacement.
- `SurfaceHydrologyModel` recorded as dead code to delete; export locations corrected.
- Commit sequence changed to a single switch-over commit checked against committed reference values, since the tile plumbing cannot be duplicated beside the old types cheaply.
- Sketches use 3D field indexing.

### Revision 2 (2026-12-12), Claude Fable 5.1 (`claude-fable-5-1`), Claude Code (VS Code extension)

> Ok what about re-introducing `SurfaceHydrology` as a `hydrology` field (renaming `energy_balance` to `energy`) and then moving runoff and interception there?
> `CanopyNode` should then also gain `resistance` and `resistance_factor` fields to mirror the ground node.

> Keep the field names `energy` and `hydrology`. I am ok with the name not fully matching the type. Otherwise I am fine with your other suggestions.

Changes:

- `LandSurface` fields are `ground`, `canopy`, `energy`, and `hydrology`; `runoff` is no longer a bare field of the surface.
- `SurfaceHydrology` and `AbstractSurfaceHydrology` are kept; the struct is reshaped to `interception::Optional{AbstractCanopyInterception}` and `runoff` (new change 1b), with a constructor check that interception is present if and only if the canopy node is.
- `CanopyNode` mirrors `GroundNode` with `resistance` (required `nothing` in this PR) and an evaporation factor, the reinstated `WetCanopyFraction` element.
- Element kernel functions gain the surface hydrology as a trailing argument; `soil_surface_water_flux` moves to the hydrology component.
- Superseded by Revision 3.

### Revision 3 (2026-12-16), Claude Fable 5.1 (`claude-fable-5-1`), Claude Code (VS Code extension)

> Take a look at the discussion on this PR here and give your feedback: https://github.com/NumericalEarth/Terrarium.jl/pull/344

> Sounds good, update the plan. Let's make this a revision with reference to the review comments.

Responds to Olivier Bonte's review of #344 (review comments on this document, 2026-12-16) and the decisions taken in the discussion with Brian Groenke.
Changes, each with the review thread it answers:

- **Compartment-oriented layout** (threads on `LandSurface` fields and on `SurfaceEnergyBalance` determining the components): the nodes own their state and parameters, the energy balance owns the single solver (new change 1b).
  Interception moves back to `CanopyNode`; the ponded water store `surface_water` (renamed from `surface_excess_water`) is declared by `GroundNode`; `runoff` is again a top-level component of `LandSurface` that dispatches on the ground node and computes the store's tendency; the `hydrology` component and `SurfaceHydrology` are removed.
  The "canopy present if and only if interception present" check is structural again.
- **Skin scheme in `energy`** (thread on `skin`): kept, with the per-node skin rejected because it invites mixing solvers; recorded as a review-raised alternative.
  The implementations are renamed `ImplicitSaturatedSkin` and `PrescribedSaturatedSkin` for the humidity formulation they encode; `solver` as the field name was considered and `skin` kept.
- **Skin versus surface temperature** (thread on the naming note and on the ground heat flux): the claim that the skin temperature always sets the ground conduction is scoped to this PR; fluxes read the surface temperature of their compartment, and the ground heat flux is documented as reading the ground node's surface temperature.
- **Per-compartment radiative and turbulent fluxes** (threads on `radiative_fluxes` and `turbulent_fluxes`): deferred; the plan records that the radiation partition belongs to canopy and snow radiative transfer schemes in their model components, not to the nodes, and the surface's `radiative_fluxes` stays the atmosphere-facing budget.
- **`wet_fraction`** (thread on `evaporation_factor`): the canopy factor is renamed for its distinct meaning, keeping one abstract type since the kernels treat both factors identically.
- **Roughness per compartment** (thread on `LogLawDragResistance`): roughness becomes a future property of the nodes, read from the topmost node by the aerodynamic resistance; the `roughness` sentences in changes 1 and 3 and in Future work are updated.
- **Snow tiling versus canopy air space** (threads on change 4): Olivier's comparison table of the tiling with HTESSEL, CLM5, and ISBA is added to the Background with attribution, and the canopy air space node with buried vegetation (ISBA-MEB) is recorded as the preferred long-term representation.
- **Runoff and the soil** (threads on change 7 and on the top-level hydrology): unchanged in substance; the store-versus-process split is written out under change 7, and the ClimaLand `SurfaceWater` precedent is noted in Future work.
- The element kernel signature loses the trailing `hydrology` argument of Revision 2; factors are evaluated through their node.
- **`conductive_heat_flux`** (follow-up discussion): the `ground_heat_flux` scheme, types, kernel functions, and variable are renamed so that the `G` slot of the balance names the flux into whatever lies below the skin (ground, snow, or a canopy with heat storage); the snow tile already stores `Gˢⁿ` under the old name.
  `soil_heat_flux` is unchanged, and the root value keeps its snow-free-only meaning.
- A condensing pass removed repeated statements (the per-node skin rejection, the runoff-in-soil history, the `NoCanopyInterception` deletion) from the change sections in favor of one home each, and dropped the stale "explicit snow source" item from Future work, since the review settled on the canopy air space node as the long-term representation.
- Exports, ownership table, tests, docs, and design alternatives updated accordingly.
