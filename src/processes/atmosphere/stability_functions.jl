"""
Base type for the unstable (upward heat flux, negative bulk Richardson number) branch of a
[`PiecewiseStabilityFunction`](@ref).
"""
abstract type AbstractUnstableFunction{NF} end

"""
Base type for the stable (downward heat flux, positive bulk Richardson number) branch of a
[`PiecewiseStabilityFunction`](@ref).
"""
abstract type AbstractStableFunction{NF} end

# Stability functions of BulkRichardsonAerodynamics

"""
    $TYPEDEF

Unstable branch of a [`PiecewiseStabilityFunction`](@ref) with the square-root form

```math
F_u = 1 + b \\left(\\sqrt{-C_{hn} Ri + \\epsilon^2} - \\epsilon\\right)
```

for the bulk Richardson number `Ri < 0` and the neutral exchange coefficient `Cₕₙ`. Without the regularization `ε`,
this is Eq. (28) of PALADYN ([willeitPALADYNV10Comprehensive2016](@cite)), which can be traced to the BATS technical
documentation Eq. 33a ([dickinsonBiosphereatmosphereTransferScheme1986](@cite)). The regularization removes the
infinite slope of the square root at `Ri = 0`, which otherwise carries over to the latent heat flux and the aerodynamic
resistance near neutral stratification and slows the skin temperature solve; the slope at `Ri = 0` is `b Cₕₙ / (2ε)`.
With the default `ε = 10⁻⁴`, `Fᵤ` is at most about 0.2 % smaller than without regularization for `b = 24.5` and
`Cₕₙ = 2.6 × 10⁻³`, and the free-convection limit is kept. `ε` is numerical, not a calibration parameter, and must be
positive.

`Ri` is proportional to the reference height of the atmosphere (see [`compute_bulk_richardson_number`](@ref)),
the height of the forcing. The default `b = 24.5` is the value of Eq. (28) as published; it is an empirical
coefficient, and the reference height for which it was determined was not identified. It is not rescaled, so
it may need to be recalibrated for other forcing reference heights.

Properties:
$FIELDS

# References
* [willeitPALADYNV10Comprehensive2016](@cite) Willeit and Ganopolski, Geoscientific Model Development (2016)
* [dickinsonBiosphereatmosphereTransferScheme1986](@cite) Dickinson et al., NCAR Technical Note NCAR/TN-275-+STR (1986)
"""
@parameterized @kwdef struct SquareRootUnstableFunction{NF} <: AbstractUnstableFunction{NF}
    "Coefficient of the unstable enhancement (dimensionless)"
    @param unstable_coefficient::NF = 24.5 (bounds = Nonnegative,)

    "Regularization of the square root at Ri = 0 (dimensionless)"
    regularization::NF = 1.0e-4
end

function SquareRootUnstableFunction(::Type{NF}; regularization = NF(1.0e-4), kwargs...) where {NF}
    regularization > 0 || throw(ArgumentError("regularization must be positive, got $regularization"))
    return SquareRootUnstableFunction{NF}(; regularization = NF(regularization), kwargs...)
end

"""
    $TYPEDEF

Unstable branch of a [`PiecewiseStabilityFunction`](@ref) with the linear form

```math
F_u = 1 - f_u Ri
```

for the bulk Richardson number `Ri < 0`, as implemented in CLIMBER-X ([willeitEarthSystemModel2022](@cite);
`src/lnd/surface_par_lnd.f90` of `climber-x` commit `8914c70`, labeled "following BATS" in a code comment;
not verified).

`Ri` is proportional to the reference height `z_ref` (see [`compute_bulk_richardson_number`](@ref)), so the
enhancement depends only on the product `f_u z_ref`. CLIMBER-X uses `f_Ri_unstab = 2` (`nml/lnd_par.nml`)
with a reference height of 100 m hard-coded in its Richardson number (`surface_par_lnd.f90`, line 818), i.e.
`f_u z_ref = 200 m`. The default `f_u = 20` reproduces this product for the default reference height
`z_ref = 10` m of [`PrescribedAtmosphere`](@ref) (its `altitude`); for another reference height, the
equivalent value is `f_u = (200 m) / z_ref`. The CLIMBER-X value is an empirical model parameter (its
Richardson number uses 100 m although its forcing is a 2 m air temperature), so `f_u` may need to be
recalibrated for other forcing reference heights rather than only rescaled.

Properties:
$FIELDS

# References
* [willeitEarthSystemModel2022](@cite) Willeit et al., Geoscientific Model Development (2022)
"""
@parameterized @kwdef struct LinearUnstableFunction{NF} <: AbstractUnstableFunction{NF}
    "Factor of the unstable enhancement (dimensionless)"
    @param unstable_factor::NF = 20 (bounds = Nonnegative,)
end

LinearUnstableFunction(::Type{NF}; kwargs...) where {NF} = LinearUnstableFunction{NF}(; kwargs...)

"""
    $TYPEDSIGNATURES

Unstable stability factor `Fᵤ ≥ 1` for `x = min(Ri, 0)`, the unstable part of the bulk Richardson number,
the neutral exchange coefficient `Cₕₙ`, the reference height `z` (m), the roughness length for momentum `z₀ₘ`
(m), and the von Kármán constant `κ`; only the [`LouisUnstableFunction`](@ref) uses the last three. The square root
of [`SquareRootUnstableFunction`](@ref) is regularized and that of [`LouisUnstableFunction`](@ref) guarded, so that
their derivatives are finite at `x = 0` (otherwise `∞ ⋅ 0` gives NaN adjoints).
"""
@inline function unstable_factor(unstable::SquareRootUnstableFunction, x, Cₕₙ, args...)
    b = unstable.unstable_coefficient
    ε = unstable.regularization
    arg = max(-Cₕₙ * x, zero(x))
    root = sqrt(arg + ε^2) - ε
    Fᵤ = 1 + b * root
    return Fᵤ
end

@inline function unstable_factor(unstable::LinearUnstableFunction, x, Cₕₙ, args...)
    fᵤ = unstable.unstable_factor
    Fᵤ = 1 - fᵤ * x
    return Fᵤ
end

"""
    $TYPEDEF

Unstable branch of a [`PiecewiseStabilityFunction`](@ref) with the form of Louis et al. (1982) for heat,

```math
F_u = 1 - \\frac{3 b\\, Ri}{1 + C \\sqrt{-Ri}}, \\qquad
C = 3 b c \\frac{\\kappa^2 \\sqrt{1 + z / z_{0m}}}{[\\ln(1 + z / z_{0m})]^2}
```

for the bulk Richardson number `Ri < 0`, the reference height `z` of the atmosphere, the roughness length for
momentum `z₀ₘ`, and the von Kármán constant `κ`, as stated in Eq. (111) of
[beljaarsParametrizationPlanetaryBoundary1992](@cite), which gives the functions of
[louisShortHistoryPBL1982](@cite) used operationally at ECMWF since December 1981, with `b = c = 5`. The
logarithm uses `1 + z/z₀ₘ` as published, unlike the capped height of
[`compute_neutral_exchange_coefficient`](@ref). For large `|Ri|`, `Fᵤ ≈ 3b √|Ri| / C ∝ 1/V`, so the exchange
`Cₕ V` tends to a free-convection limit that does not depend on the wind speed `V`.

The constants were fitted for the bulk Richardson number between the surface and the lowest level of the
ECMWF model, not for the reference height of the forcing used here. They are not rescaled and may need to be
recalibrated, like the parameters of the other stability functions.

Properties:
$FIELDS

# References
* [louisShortHistoryPBL1982](@cite) Louis, Tiedtke and Geleyn, ECMWF Workshop on Planetary Boundary Layer Parameterization (1982)
* [louisParametricModelVertical1979](@cite) Louis, Boundary-Layer Meteorology (1979)
* [beljaarsParametrizationPlanetaryBoundary1992](@cite) Beljaars, ECMWF Meteorological Training Course Lecture Series (1992)
"""
@parameterized @kwdef struct LouisUnstableFunction{NF} <: AbstractUnstableFunction{NF}
    "Coefficient `b` of the stability function (dimensionless)"
    @param b::NF = 5 (bounds = Positive,)

    "Coefficient `c` of the stability function (dimensionless)"
    @param c::NF = 5 (bounds = Positive,)
end

LouisUnstableFunction(::Type{NF}; kwargs...) where {NF} = LouisUnstableFunction{NF}(; kwargs...)

@inline function unstable_factor(unstable::LouisUnstableFunction, x, Cₕₙ, z, z₀ₘ, κ)
    b = unstable.b
    c = unstable.c
    ζ = 1 + z / z₀ₘ
    C = 3 * b * c * κ^2 * sqrt(ζ) / log(ζ)^2
    arg = -x
    is_unstable = arg > zero(arg)
    safe_arg = ifelse(is_unstable, arg, one(arg))
    root = ifelse(is_unstable, sqrt(safe_arg), zero(arg))
    Fᵤ = 1 - 3 * b * x / (1 + C * root)
    return Fᵤ
end

"""
    $TYPEDEF

Stable branch of a [`PiecewiseStabilityFunction`](@ref) without any stable correction, `Fₛ = 1`. This
is the configuration of the PALADYN paper ([willeitPALADYNV10Comprehensive2016](@cite)), which has no stable
branch, and of CLIMBER-X ([willeitEarthSystemModel2022](@cite)) with `f_Ri_stab = 0`.

# References
* [willeitPALADYNV10Comprehensive2016](@cite) Willeit and Ganopolski, Geoscientific Model Development (2016)
* [willeitEarthSystemModel2022](@cite) Willeit et al., Geoscientific Model Development (2022)
"""
struct NoStableCorrection{NF} <: AbstractStableFunction{NF} end

NoStableCorrection(::Type{NF}) where {NF} = NoStableCorrection{NF}()

"""
    $TYPEDEF

Stable branch of a [`PiecewiseStabilityFunction`](@ref) with the inverse-linear form

```math
F_s = \\frac{1}{1 + f_s Ri}
```

for the bulk Richardson number `Ri ≥ 0`. This is the stable branch of the code of CLIMBER-X
([willeitEarthSystemModel2022](@cite); `surface_par_lnd.f90` of `climber-x` commit `8914c70`) with a nonzero
`f_s`, which CLIMBER-X sets to zero: with its daily time step, CLIMBER-X does not resolve the diurnal cycle and the
day-night variation of stability, and with daily mean variables `f_s` around zero was found by the authors empirically to work best.
That value therefore does not carry over to a model that resolves the diurnal cycle. No published value is established for the definition
of `Ri` used here, which is proportional to the reference height. The default `f_s = 11.5` is taken from BATS [dickinsonBiosphereatmosphereTransferScheme1986](@cite).
Like the other parameters of the stability functions, `f_s` is empirical and needs to be calibrated to match the forcing reference height.

Properties:
$FIELDS

# References
* [willeitEarthSystemModel2022](@cite) Willeit et al., Geoscientific Model Development (2022)
* [dickinsonBiosphereatmosphereTransferScheme1986](@cite) Dickinson et al., NCAR Technical Note NCAR/TN-275-+STR (1986)
"""
@parameterized @kwdef struct InverseLinearStableFunction{NF} <: AbstractStableFunction{NF}
    "Factor of the stable reduction (dimensionless)"
    @param stable_factor::NF = 11.5 (bounds = Positive,)
end

InverseLinearStableFunction(::Type{NF}; kwargs...) where {NF} = InverseLinearStableFunction{NF}(; kwargs...)

"""
    $TYPEDEF

Stable branch of a [`PiecewiseStabilityFunction`](@ref) with the quadratic cutoff form

```math
F_s = \\left(1 - \\frac{\\min(Ri, Ri_c)}{Ri_c}\\right)^2
```

for the bulk Richardson number `Ri ≥ 0` and the critical bulk Richardson number `Ri_c`. This is the stable factor of
the drag coefficient of [friersonGrayRadiationAquaplanetMoist2006](@cite), Eqs. (13)–(14), and the default
`Ri_c = 1` is their value ("critical Richardson number for stable mixing cutoff", Table 1). For `Ri ≥ Ri_c` the factor
is zero, so the exchange coefficient drops to the `minimum_exchange_coefficient` of
[`BulkRichardsonAerodynamics`](@ref). In [friersonGrayRadiationAquaplanetMoist2006](@cite), `Ri` is evaluated at the
lowest model level with virtual potential temperatures, whereas `Ri` here is evaluated at the reference height of the
atmosphere and is proportional to it, so `Ri_c` is empirical and may need to be recalibrated for other forcing
reference heights.

!!! warning
    With this stable function, the sensible heat flux at fixed wind speed, `∝ ΔT (1 − Ri/Ri_c)²` with `Ri ∝ ΔT`,
    decreases as the surface cools for `Ri_c/3 < Ri < Ri_c`. The surface energy balance residual of the skin
    temperature is then not monotonic and can have several roots, and the default solver of
    [`ImplicitSkinTemperature`](@ref) (Newton's method without bracketing) can stall at a local extremum of the residual
    or move away from the root, leaving an unconverged or unphysical skin temperature, notably over cold snow in calm
    or moderate wind. [`InverseLinearStableFunction`](@ref), whose flux does not decrease, does not have this problem.

Properties:
$FIELDS

# References
* [friersonGrayRadiationAquaplanetMoist2006](@cite) Frierson et al., Journal of the Atmospheric Sciences (2006)
"""
@parameterized @kwdef struct QuadraticCutoffStableFunction{NF} <: AbstractStableFunction{NF}
    "Critical bulk Richardson number above which the exchange vanishes (dimensionless)"
    @param critical_richardson_number::NF = 1 (bounds = Positive,)
end

QuadraticCutoffStableFunction(::Type{NF}; kwargs...) where {NF} = QuadraticCutoffStableFunction{NF}(; kwargs...)

"""
    $TYPEDSIGNATURES

Stable stability factor `Fₛ` for `y = max(Ri, 0)`, the stable part of the bulk Richardson number.
"""
@inline stable_factor(::NoStableCorrection, y) = one(y)

@inline function stable_factor(stable::InverseLinearStableFunction, y)
    fₛ = stable.stable_factor
    Fₛ = 1 / (1 + fₛ * y)
    return Fₛ
end

@inline function stable_factor(stable::QuadraticCutoffStableFunction, y)
    Ri_c = stable.critical_richardson_number
    ŷ = min(y, Ri_c)
    r = ŷ / Ri_c
    Fₛ = (1 - r)^2
    return Fₛ
end

"""
    $TYPEDEF

Stable branch of a [`PiecewiseStabilityFunction`](@ref) with the long-tail form of Louis et al. (1982) for
heat,

```math
F_s = \\frac{1}{1 + 3 b\\, Ri \\sqrt{1 + d\\, Ri}}
```

for the bulk Richardson number `Ri ≥ 0`, as stated in Eq. (113) of
[beljaarsParametrizationPlanetaryBoundary1992](@cite), which gives the functions of
[louisShortHistoryPBL1982](@cite) used operationally at ECMWF since December 1981, with `b = d = 5`. The same
function is used by SpeedyWeather.jl's `BulkRichardsonDiffusion` for the gradient Richardson number between
model layers. Unlike [`QuadraticCutoffStableFunction`](@ref), it never vanishes, so the surface stays coupled
to the atmosphere at any `Ri`.

The constants were fitted for the bulk Richardson number between the surface and the lowest level of the
ECMWF model, not for the reference height of the forcing used here. They are not rescaled and may need to be
recalibrated, like the parameters of the other stability functions.

Properties:
$FIELDS

# References
* [louisShortHistoryPBL1982](@cite) Louis, Tiedtke and Geleyn, ECMWF Workshop on Planetary Boundary Layer Parameterization (1982)
* [beljaarsParametrizationPlanetaryBoundary1992](@cite) Beljaars, ECMWF Meteorological Training Course Lecture Series (1992)
"""
@parameterized @kwdef struct LouisStableFunction{NF} <: AbstractStableFunction{NF}
    "Coefficient `b` of the stability function (dimensionless)"
    @param b::NF = 5 (bounds = Positive,)

    "Coefficient `d` of the stability function (dimensionless)"
    @param d::NF = 5 (bounds = Positive,)
end

LouisStableFunction(::Type{NF}; kwargs...) where {NF} = LouisStableFunction{NF}(; kwargs...)

@inline function stable_factor(stable::LouisStableFunction, y)
    b = stable.b
    d = stable.d
    Fₛ = 1 / (1 + 3 * b * y * sqrt(1 + d * y))
    return Fₛ
end

"""
    $TYPEDEF

Stability function of [`BulkRichardsonAerodynamics`](@ref) that is piecewise in the sign of the bulk Richardson
number `Ri`, with independent unstable and stable branches,

```math
F(Ri, C_{hn}) = F_u(\\min(Ri, 0), C_{hn}) F_s(\\max(Ri, 0)),
```

so that any unstable form ([`SquareRootUnstableFunction`](@ref), [`LinearUnstableFunction`](@ref),
[`LouisUnstableFunction`](@ref)) can be combined with any stable form ([`NoStableCorrection`](@ref),
[`InverseLinearStableFunction`](@ref), [`QuadraticCutoffStableFunction`](@ref), [`LouisStableFunction`](@ref)). Evaluating each branch at `min(Ri, 0)` or `max(Ri, 0)` gives
`Fᵤ = 1` for stable and `Fₛ = 1` for unstable stratification without branching. The defaults follow PALADYN
([willeitPALADYNV10Comprehensive2016](@cite)): Eq. (28) on the unstable side and no stable correction.

Properties:
$FIELDS

# References
* [willeitPALADYNV10Comprehensive2016](@cite) Willeit and Ganopolski, Geoscientific Model Development (2016)
"""
@parameterized @kwdef struct PiecewiseStabilityFunction{
        NF,
        UF <: AbstractUnstableFunction{NF},
        SF <: AbstractStableFunction{NF},
    } <: AbstractStabilityFunction{NF}
    "Unstable branch of the stability function"
    @component unstable::UF

    "Stable branch of the stability function"
    @component stable::SF
end

function PiecewiseStabilityFunction(
        ::Type{NF};
        unstable::AbstractUnstableFunction = SquareRootUnstableFunction(NF),
        stable::AbstractStableFunction = NoStableCorrection(NF),
    ) where {NF}
    return PiecewiseStabilityFunction{NF, typeof(unstable), typeof(stable)}(unstable, stable)
end

"""
    $TYPEDSIGNATURES

Stability factor `F = Fᵤ Fₛ` of the [`PiecewiseStabilityFunction`](@ref) for the bulk Richardson number `Ri`,
the neutral exchange coefficient `Cₕₙ`, the reference height `z` (m), the roughness length for momentum `z₀ₘ`
(m), and the von Kármán constant `κ`, from the unstable factor at `x = min(Ri, 0)` and the stable factor at
`y = max(Ri, 0)` (see [`unstable_factor`](@ref) and [`stable_factor`](@ref)).
"""
@inline function stability_factor(stability_function::PiecewiseStabilityFunction, Ri, Cₕₙ, z, z₀ₘ, κ)
    x = min(Ri, zero(Ri))
    y = max(Ri, zero(Ri))
    Fᵤ = unstable_factor(stability_function.unstable, x, Cₕₙ, z, z₀ₘ, κ)
    Fₛ = stable_factor(stability_function.stable, y)
    F = Fᵤ * Fₛ
    return F
end
