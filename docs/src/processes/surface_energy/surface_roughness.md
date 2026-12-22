```@meta
CurrentModule = Terrarium
```

```@setup surface_roughness
using Terrarium
```

# [Surface roughness](@id surface_roughness_page)

!!! warning
    This page is a work in progress. If you have any questions or notice any errors, please [raise an issue](https://github.com/NumericalEarth/Terrarium.jl/issues).
    Roughness does not yet depend on vegetation or snow; it is the same for both snow tiles and over vegetated and bare surfaces, unless it is prescribed spatially.

## Overview

The aerodynamic roughness lengths of the land surface determine the neutral exchange coefficient of the surface layer (see [Aerodynamics](@ref)). Over a rough surface, the logarithmic wind profile is shifted so that momentum and scalars are transported more efficiently. Terrarium uses two roughness lengths: the roughness length for momentum $z_{0m}$ (m) and the roughness length for heat $z_{0h}$ (m), which is typically smaller. For a reference height $z_{\text{ref}}$ they give the neutral exchange coefficient for heat

```math
\begin{equation}
C_{hn} = \frac{\kappa^2}{\ln(z_m / z_{0m}) \ln(z_h / z_{0h})}, \qquad z_x = \max(z_{\text{ref}}, 10 z_{0x}),
\end{equation}
```

with the von Karman constant $\kappa$. The cap at ten roughness lengths is the one used by the neutral transfer coefficient of the `BulkRichardsonDrag` of SpeedyWeather.jl and keeps the logarithms positive for any roughness. No displacement height is used. Roughness lengths enter only through $C_{hn}$ in [`BulkRichardsonAerodynamics`](@ref); other aerodynamics schemes do not use them.

## Implementations

### Constant surface roughness

Constant roughness lengths for momentum and heat. The defaults are those that CLIMBER-X uses for bare soil.

```@docs; canonical = false
Terrarium.ConstantSurfaceRoughness
```

!!! note
    `ConstantSurfaceRoughness` is not exported because SpeedyWeather.jl exports a type of the same name. Use `Terrarium.ConstantSurfaceRoughness`.

### Prescribed surface roughness

The roughness lengths are input fields `momentum_roughness_length` and `heat_roughness_length`, e.g. from a roughness map or from the land roughness of an atmosphere model. Input values that are not positive, such as zeros in masked cells, are replaced by `minimum_roughness_length` (default $10^{-5}$ m), since a zero roughness length gives an infinite logarithm in $C_{hn}$ and NaN adjoints.

```@docs; canonical = false
PrescribedSurfaceRoughness
```

## Methods

```@docs; canonical = false
Terrarium.AbstractSurfaceRoughness
```

## Kernel functions

```@docs; canonical = false
momentum_roughness_length
heat_roughness_length
compute_neutral_exchange_coefficient
```
