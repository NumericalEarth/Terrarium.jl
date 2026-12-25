"""
    implicit_operator(snow::AbstractSnow, state, grid, ::Val{name})

Return the implicit operator of the snow prognostic variable `name`: a [`DiagonalOperator`](@ref) for the
meltwater drainage of `snow_water_equivalent` (see [`linearize!`](@ref)). The fallback throws an
`ArgumentError`.
"""
function implicit_operator(snow::AbstractSnow, state, grid, ::Val{name}) where {name}
    throw(
        ArgumentError(
            "no implicit operator is defined for variable `$name` of $(nameof(typeof(snow))); route the variable explicitly"
        )
    )
end

"""
    $TYPEDSIGNATURES

Allocate the [`DiagonalOperator`](@ref) of the implicit meltwater drainage of `snow_water_equivalent`, solved
in the liquid fraction `snow_liquid_fraction` (see [`implicit_variable`](@ref)).

Drainage removes liquid water at the zero-enthalpy reference (liquid water at 0 °C), so it changes neither the
snow energy `Ū` nor the ice content `W_i = ξ_i W = −Ū / (ρ_w L_f)`, clamped to `[0, W]`, with the liquid and ice
fractions `ξ_w` and `ξ_i = 1 − ξ_w` of the water in the pack. With `Ū⁺` and
`W⁺ = Wⁿ + Δt G_exp` from the explicit stage (snowfall, rain, and sublimation), the backward Euler step of
the drainage `M_r(ξ_w, W)` ([`compute_meltwater_outflow`](@ref)) is a scalar equation per column in the liquid
fraction `ξ_w`, via `W = W_i / (1 − ξ_w)`:

    G(ξ_w) = W_i / (1 − ξ_w) + Δt M_r(ξ_w, W_i / (1 − ξ_w)) − W⁺ = 0.

Each [`Picard`](@ref) iteration takes one Newton step: linearizing `G` about the iterate `ξ_wᵐ`,
`G(ξ_w) ≈ G(ξ_wᵐ) + G′(ξ_wᵐ) (ξ_w − ξ_wᵐ)`, and setting this to zero gives the diagonal system
`G′(ξ_wᵐ) ξ_wᵐ⁺¹ = G′(ξ_wᵐ) ξ_wᵐ − G(ξ_wᵐ)` (see the snow mass balance docs for the convergence argument). Each
iteration calls the hooks:

1. [`linearize!`](@ref): the diagonal `G′(ξ_wᵐ)` and right-hand side `G′(ξ_wᵐ) ξ_wᵐ − G(ξ_wᵐ)`, at the liquid
   fraction `ξ_wᵐ` of the current iterate `Wᵐ`, bounded to `[0, ξ_w⁺]`;
2. [`solve!`](@ref): `ξ_wᵐ⁺¹` in `snow_liquid_fraction`;
3. [`implicit_update!`](@ref): `Wᵐ⁺¹ = W_i / (1 − ξ_wᵐ⁺¹)` with `min(L_c, ξ_w⁺) ≤ ξ_wᵐ⁺¹ ≤ ξ_w⁺`, since the
   iteration starts from `Wⁿ`, which may lie below the root, and `meltwater_flux ← (W⁺ − Wᵐ⁺¹) / Δt`, the
   drainage passed on to the surface hydrology in the next step;
4. [`implicit_closure!`](@ref): the snow closure at the new iterate.

A fully liquid pack (`W_i = 0`, `ξ_w = 1`) drains at `min(K_sat, (1 − L_c) W / τ_m)`, so its step has the exact
solution `max(W⁺ − Δt K_sat, W⁺ / (1 + Δt (1 − L_c) / τ_m))`, independent of the iterate.
"""
implicit_operator(snow::SingleLayerSnow, state, grid, ::Val{:snow_water_equivalent}) = DiagonalOperator(similar(state.snow_water_equivalent))

"""
    $TYPEDSIGNATURES

Return the implicit operator of the snow prognostic variables `names`: a [`BlockOperator`](@ref) of the
per-variable operators, so that the snow variables are iterated together and the hooks of each can read the
explicit stages of all of them.
"""
function implicit_operator(snow::AbstractSnow, state, grid, names::Tuple{Vararg{Symbol}})
    operators = NamedTuple{names}(map(name -> implicit_operator(snow, state, grid, Val(name)), names))
    return BlockOperator(operators)
end

# The meltwater drainage is linearized in the liquid fraction.
implicit_variable(::AbstractVariable{:snow_water_equivalent}) = :snow_liquid_fraction

"""
    $TYPEDSIGNATURES

Fill the diagonal and right-hand side of the Newton step for the liquid fraction of the meltwater drainage
([`compute_implicit_meltwater_coefficients!`](@ref)), given the explicit stage
`W⁺ = explicit_stages.snow_water_equivalent` of the snow block.
"""
function linearize!(
        operator::DiagonalOperator, rhs, state, grid,
        snow::SingleLayerSnow,
        constants::PhysicalConstants,
        explicit_stages::NamedTuple, Δt,
        ::Iteration{:snow_water_equivalent}
    )
    explicit_water = explicit_stages.snow_water_equivalent
    out = (; diagonal = operator.diagonal, rhs)
    fields = get_fields(state, snow)
    launch!(grid, XY, compute_implicit_meltwater_coefficients_kernel!, out, fields, explicit_water, snow, constants, Δt)
    return nothing
end

"""
    $TYPEDSIGNATURES

Update `snow_water_equivalent` from the solved liquid fraction and store the drainage of the step in
`meltwater_flux` ([`compute_implicit_snow_water_update!`](@ref)), given the explicit stage
`W⁺ = explicit_stages.snow_water_equivalent` of the snow block.
"""
function implicit_update!(
        state, grid,
        snow::SingleLayerSnow,
        constants::PhysicalConstants,
        operator::DiagonalOperator,
        explicit_stages::NamedTuple, Δt,
        ::Iteration{:snow_water_equivalent}
    )
    explicit_water = explicit_stages.snow_water_equivalent
    out = (; state.snow_water_equivalent, state.meltwater_flux)
    fields = get_fields(state, snow)
    launch!(grid, XY, compute_implicit_snow_water_update_kernel!, out, fields, explicit_water, snow, constants, Δt)
    return nothing
end


# Kernel functions

"""
    $TYPEDSIGNATURES

Ice content `W_i = −Ū⁺ / (ρ_w L_f)` (m SWE) of the snowpack at grid cell `i, j`, clamped to `[0, W⁺]`, from the
explicit stage `W⁺ = explicit_water` and the snow energy `Ū⁺`; unchanged by the meltwater drainage.
"""
@propagate_inbounds function compute_snow_ice_content(i, j, grid, fields, explicit_water, constants::PhysicalConstants)
    ρ_w = constants.material.density_water
    L_f = constants.thermodynamics.latent_heat_fusion
    W⁺ = explicit_water[i, j]
    Ū⁺ = fields.snow_energy[i, j]
    return clamp(-Ū⁺ / (ρ_w * L_f), zero(W⁺), max(W⁺, zero(W⁺)))
end

"""
    $TYPEDSIGNATURES

Whether the ice content `W_i` of a pack of `W⁺` (m SWE) is resolvable in the number format, and the liquid
fraction `ξ_w⁺ = 1 − W_i / W⁺` of the pack. A pack has ice only if `W_i > 0` and `ξ_w⁺ < 1` after rounding: when
`W_i / W⁺` falls below the floating-point resolution of one (about `6e-8` in `Float32`, as a trace pack of
`1e-7` m melts out), `ξ_w⁺` rounds to exactly one and the Newton update `W = W_i / (1 − ξ_w)` would divide by zero.
Such a pack is treated as fully liquid, with `ξ_w⁺ = 1`.
"""
@inline function has_resolvable_ice(W_i::NF, W⁺::NF) where {NF}
    ξ_w⁺ = one(NF) - W_i / ifelse(W_i > zero(NF), W⁺, one(NF))
    has_ice = (W_i > zero(NF)) & (ξ_w⁺ < one(NF))
    return has_ice, ifelse(has_ice, ξ_w⁺, one(NF))
end

"""
    $TYPEDSIGNATURES

Diagonal `G′(ξ_wᵐ)` and right-hand side `G′(ξ_wᵐ) ξ_wᵐ − G(ξ_wᵐ)` at grid cell `i, j` of the Newton step for the liquid
fraction, with `G(ξ_w) = W_i / (1 − ξ_w) + Δt M_r(ξ_w, W_i / (1 − ξ_w)) − W⁺`, the storage-limited outflow `M_r`
([`compute_meltwater_outflow`](@ref)), the ice content `W_i`
([`compute_snow_ice_content`](@ref)), and `W⁺ = explicit_water`. The linearization point is the liquid fraction
`1 − W_i / Wᵐ` of the current iterate, bounded to `[0, ξ_w⁺]`. The coefficients are the identity for a pack
without ice or snow, which [`compute_implicit_snow_water_update!`](@ref) treats separately.
"""
@propagate_inbounds function compute_implicit_meltwater_coefficients!(
        out, i, j, grid, fields, explicit_water,
        snow::SingleLayerSnow{NF},
        constants::PhysicalConstants,
        Δt
    ) where {NF}
    hydraulics = snow.hydraulic_properties
    W⁺ = explicit_water[i, j]
    Wᵐ = fields.snow_water_equivalent[i, j]
    W_i = compute_snow_ice_content(i, j, grid, fields, explicit_water, constants)
    has_ice, ξ_w⁺ = has_resolvable_ice(W_i, W⁺)
    # liquid fraction of the current iterate
    ξ_wᵐ = one(NF) - W_i / ifelse(Wᵐ > zero(NF), Wᵐ, W⁺)
    # ξ_w < 1 for a pack with ice; a pack without ice (ξ_w⁺ = 1), whose coefficients are unused, is evaluated at ξ_w = 0
    # so that no branch divides by zero
    ξ_w = ifelse(has_ice, clamp(ξ_wᵐ, zero(NF), ξ_w⁺), zero(NF))
    ξ_i = one(NF) - ξ_w
    W = W_i / ξ_i
    G = W + Δt * compute_meltwater_outflow(hydraulics, ξ_w, W) - W⁺
    ∂G∂ξ_w = W_i / ξ_i^2 + Δt * compute_meltwater_outflow_derivative(hydraulics, ξ_w, W_i)
    out.diagonal[i, j, end] = ifelse(has_ice, ∂G∂ξ_w, one(NF))
    out.rhs[i, j, end] = ifelse(has_ice, ∂G∂ξ_w * ξ_w - G, ξ_w⁺)
    return nothing
end

"""
    $TYPEDSIGNATURES

Snow water equivalent `W = W_i / (1 − ξ_w)` at grid cell `i, j` from the solved liquid fraction
`ξ_w = snow_liquid_fraction`, bounded to `[min(L_c, ξ_w⁺), ξ_w⁺]` with the capillary retention `L_c`, so that
`W ≤ W⁺ = explicit_water` and a Newton step that undershoots the root at the switch between the branches of the
outflow drains neither ice nor capillary water, and the drainage `meltwater_flux = (W⁺ − W) / Δt`. A pack
without ice (`W_i = 0`) takes the exact solution `W = max(W⁺ − Δt K_sat, W⁺ / (1 + Δt (1 − L_c) / τ_m))` of its
step, and a step without snow (`W⁺ ≤ 0`) leaves `W = W⁺`.
"""
@propagate_inbounds function compute_implicit_snow_water_update!(
        out, i, j, grid, fields, explicit_water,
        snow::SingleLayerSnow{NF},
        constants::PhysicalConstants,
        Δt
    ) where {NF}
    hydraulics = snow.hydraulic_properties
    W⁺ = explicit_water[i, j]
    W_i = compute_snow_ice_content(i, j, grid, fields, explicit_water, constants)
    has_ice, ξ_w⁺ = has_resolvable_ice(W_i, W⁺)
    ξ_w_min = min(hydraulics.capillary_retention, ξ_w⁺)
    ξ_w = clamp(fields.snow_liquid_fraction[i, j], ξ_w_min, ξ_w⁺)
    W_newton = W_i / ifelse(has_ice, one(NF) - ξ_w, one(NF))
    # fully liquid pack: drainage min(K_sat, (1 − L_c) W / τ_m), solved exactly
    K_sat = hydraulics.saturated_conductivity
    storage_rate = (one(NF) - hydraulics.capillary_retention) / hydraulics.drainage_timescale
    W_liquid = max(W⁺ - Δt * K_sat, W⁺ / (one(NF) + Δt * storage_rate))
    W = ifelse(W⁺ > zero(NF), ifelse(has_ice, W_newton, W_liquid), W⁺)
    out.snow_water_equivalent[i, j, end] = W
    out.meltwater_flux[i, j, end] = (W⁺ - W) / Δt
    return nothing
end

# Kernels

@kernel inbounds = true function compute_implicit_meltwater_coefficients_kernel!(out, grid, fields, explicit_water, snow::SingleLayerSnow, args...)
    i, j = @index(Global, NTuple)
    compute_implicit_meltwater_coefficients!(out, i, j, grid, fields, explicit_water, snow, args...)
end

@kernel inbounds = true function compute_implicit_snow_water_update_kernel!(out, grid, fields, explicit_water, snow::SingleLayerSnow, args...)
    i, j = @index(Global, NTuple)
    compute_implicit_snow_water_update!(out, i, j, grid, fields, explicit_water, snow, args...)
end
