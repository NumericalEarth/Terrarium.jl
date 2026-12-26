"""
    implicit_operator(snow::AbstractSnow, state, grid, ::Val{name})

Return the implicit operator of the snow prognostic variable `name`. The fallback throws an `ArgumentError`.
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

Allocate the [`DiagonalOperator`](@ref) of the implicit meltwater drainage, solved in `snow_liquid_fraction`
(see [Implicit meltwater drainage](@ref)).
"""
implicit_operator(snow::SingleLayerSnow, state, grid, ::Val{:snow_water_equivalent}) = DiagonalOperator(similar(state.snow_water_equivalent))

"""
    $TYPEDSIGNATURES

Allocate the [`DiagonalOperator`](@ref) of the implicit snow heat conduction, solved in `snow_temperature`
(see [Implicit heat conduction](@ref snow-implicit-heat-conduction)).
"""
implicit_operator(snow::SingleLayerSnow, state, grid, ::Val{:snow_energy}) = DiagonalOperator(similar(state.snow_energy))

"""
    $TYPEDSIGNATURES

Return the [`BlockOperator`](@ref) of the snow prognostic variables `names`, in sweep order.
"""
function implicit_operator(snow::AbstractSnow, state, grid, names::Tuple{Vararg{Symbol}})
    operators = NamedTuple{names}(map(name -> implicit_operator(snow, state, grid, Val(name)), names))
    return BlockOperator(operators)
end

# The meltwater drainage is linearized in the liquid fraction.
implicit_variable(::AbstractVariable{:snow_water_equivalent}) = :snow_liquid_fraction

"""
    $TYPEDSIGNATURES

Assemble the Newton step of the meltwater drainage in `snow_liquid_fraction`
([`compute_implicit_meltwater_coefficients!`](@ref)).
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

Update `snow_water_equivalent` and `meltwater_flux` from the solved liquid fraction
([`compute_implicit_snow_water_update!`](@ref)).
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


"""
    $TYPEDSIGNATURES

Assemble the implicit snow heat conduction ([`compute_implicit_snow_energy_coefficients!`](@ref)). With
`soil = nothing`, the prescribed `snow_basal_heat_flux` is applied explicitly.
"""
function linearize!(
        operator::DiagonalOperator, rhs, state, grid,
        snow::SingleLayerSnow,
        soil::Optional{AbstractSoil},
        constants::PhysicalConstants,
        explicit_stages::NamedTuple, Δt,
        ::Iteration{:snow_energy}
    )
    out = (; diagonal = operator.diagonal, rhs)
    fields = snow_conduction_fields(state, snow, soil)
    launch!(
        grid, XY, compute_implicit_snow_energy_coefficients_kernel!,
        out, fields, explicit_stages.snow_energy, explicit_stages.snow_water_equivalent, snow, soil, constants, Δt
    )
    return nothing
end

"""
    $TYPEDSIGNATURES

Update `snow_energy` and `snow_temperature` from the solved temperature
([`compute_implicit_snow_energy_update!`](@ref)). With a soil, the final iteration also applies
[`compute_implicit_snow_basal_flux_correction!`](@ref).
"""
function implicit_update!(
        state, grid,
        snow::SingleLayerSnow,
        soil::Optional{AbstractSoil},
        constants::PhysicalConstants,
        operator::DiagonalOperator,
        explicit_stages::NamedTuple, Δt,
        ::Iteration{:snow_energy}
    )
    update_implicit_snow_energy!(state, grid, snow, soil, constants, explicit_stages, Δt)
    return nothing
end

function implicit_update!(
        state, grid,
        snow::SingleLayerSnow,
        soil::AbstractSoil,
        constants::PhysicalConstants,
        operator::DiagonalOperator,
        explicit_stages::NamedTuple, Δt,
        ::Iteration{:snow_energy, target, true}
    ) where {target}
    update_implicit_snow_energy!(state, grid, snow, soil, constants, explicit_stages, Δt)
    # once per step: the soil receives the basal flux at the new snow temperature
    out = (; state.internal_energy, state.snow_basal_heat_flux, state.soil_heat_flux)
    fields = snow_conduction_fields(state, snow, soil)
    launch!(
        grid, XY, compute_implicit_snow_basal_flux_correction_kernel!,
        out, fields, explicit_stages.snow_water_equivalent, snow, soil, constants, Δt
    )
    return nothing
end

function update_implicit_snow_energy!(state, grid, snow::SingleLayerSnow, soil, constants, explicit_stages::NamedTuple, Δt)
    out = (; state.snow_energy, state.snow_temperature)
    fields = snow_conduction_fields(state, snow, soil)
    launch!(
        grid, XY, compute_implicit_snow_energy_update_kernel!,
        out, fields, explicit_stages.snow_energy, explicit_stages.snow_water_equivalent, snow, soil, constants, Δt
    )
    return nothing
end

# Fields of the implicit snow heat conduction: the snow and soil fields.
snow_conduction_fields(state, snow, soil) = get_fields(state, snow, soil)
snow_conduction_fields(state, snow, ::Nothing) = get_fields(state, snow)

# Kernel functions

"""
    $TYPEDSIGNATURES

Return the coefficients `(Λ, A, d_eff)` of the basal heat flux `Q_base(T) = A − Λ T` (W/m²) at grid cell `i, j`,
with `Λ = f κ_base / Δz_base` and `A = Λ T_soilⁿ` (see [`compute_snow_basal_heat_flux`](@ref)). `Λ` and `A` are zero
for a pack that is empty at `tⁿ`.
"""
@propagate_inbounds function compute_implicit_snow_heat_conduction_coefficients(
        i, j, grid, fields, explicit_water,
        snow::SingleLayerSnow{NF},
        soil::AbstractSoil,
        constants::PhysicalConstants
    ) where {NF}
    # snow cover and depth of tⁿ (stored)
    f = snow_cover_fraction(i, j, grid, fields, snow)
    has_snow = snow_depth(i, j, grid, fields, snow) > zero(NF)
    ρ_snow = compute_snow_density(i, j, grid, fields, snow.density)
    κ_snow = compute_thermal_conductivity(snow, constants.material, ρ_snow)
    d_eff = compute_implicit_snow_heat_conduction_thickness(i, j, grid, fields, explicit_water, snow, constants)
    # snow–soil interface conductivity and lagged soil temperature
    κ_soil = compute_soil_top_thermal_conductivity(i, j, grid, fields, soil)
    Δz_soil = soil_top_thickness(i, j, grid)
    κ_base = compute_snow_basal_thermal_conductivity(κ_soil, κ_snow, Δz_soil, d_eff)
    Δz_base = (Δz_soil + d_eff) / 2
    T_soil = fields.ground_temperature[i, j]
    Λ = f * κ_base / Δz_base
    A = Λ * T_soil
    return (ifelse(has_snow, Λ, zero(NF)), ifelse(has_snow, A, zero(NF)), d_eff)
end

"""
    $TYPEDSIGNATURES

Return the coefficients `(0, Q_baseⁿ, d_eff)` at grid cell `i, j` without a soil, with the prescribed basal flux
`Q_baseⁿ = snow_basal_heat_flux`. `A` is zero for a pack that is empty at `tⁿ`.
"""
@propagate_inbounds function compute_implicit_snow_heat_conduction_coefficients(
        i, j, grid, fields, explicit_water,
        snow::SingleLayerSnow{NF},
        ::Nothing,
        constants::PhysicalConstants
    ) where {NF}
    has_snow = snow_depth(i, j, grid, fields, snow) > zero(NF)
    d_eff = compute_implicit_snow_heat_conduction_thickness(i, j, grid, fields, explicit_water, snow, constants)
    Q_base = fields.snow_basal_heat_flux[i, j, end]
    return (zero(NF), ifelse(has_snow, Q_base, zero(NF)), d_eff)
end

"""
    $TYPEDSIGNATURES

Return the conduction thickness `d_eff = max(d⁺, d_min)` (m) at grid cell `i, j`, with the depth `d⁺` of
`explicit_water` and `d_min` from [`min_snow_conduction_thickness`](@ref).
"""
@propagate_inbounds function compute_implicit_snow_heat_conduction_thickness(
        i, j, grid, fields, explicit_water,
        snow::SingleLayerSnow,
        constants::PhysicalConstants
    )
    ρ_w = constants.material.density_water
    ρ_snow = compute_snow_density(i, j, grid, fields, snow.density)
    d⁺ = compute_snow_depth(snow, explicit_water[i, j], ρ_snow, ρ_w)
    return max(d⁺, min_snow_conduction_thickness(i, j, grid, fields, snow))
end

"""
    $TYPEDSIGNATURES

Store the diagonal `d_eff C_i + Δt Λ` and right-hand side `Ū⁺ + d_eff ρ_snow L_f + Δt A` of the implicit snow
heat conduction at grid cell `i, j`, with `Ū⁺ = explicit_energy`.
"""
@propagate_inbounds function compute_implicit_snow_energy_coefficients!(
        out, i, j, grid, fields, explicit_energy, explicit_water,
        snow::SingleLayerSnow{NF},
        soil::Optional{AbstractSoil},
        constants::PhysicalConstants,
        Δt
    ) where {NF}
    L_f = constants.thermodynamics.latent_heat_fusion
    Λ, A, d_eff = compute_implicit_snow_heat_conduction_coefficients(i, j, grid, fields, explicit_water, snow, soil, constants)
    ρ_snow = compute_snow_density(i, j, grid, fields, snow.density)
    C_i = compute_snow_volumetric_heat_capacity(snow, constants, ρ_snow, zero(NF))
    Ū⁺ = explicit_energy[i, j]
    out.diagonal[i, j, end] = d_eff * C_i + Δt * Λ
    out.rhs[i, j, end] = Ū⁺ + d_eff * ρ_snow * L_f + Δt * A
    return nothing
end

"""
    $TYPEDSIGNATURES

Set `snow_temperature` to `Tⁿ⁺¹ = min(T*, 0)` and `snow_energy` to `Ū⁺ + Δt (A − Λ Tⁿ⁺¹)` at grid cell `i, j`,
with the solved temperature `T* = snow_temperature` and `Ū⁺ = explicit_energy`.
"""
@propagate_inbounds function compute_implicit_snow_energy_update!(
        out, i, j, grid, fields, explicit_energy, explicit_water,
        snow::SingleLayerSnow{NF},
        soil::Optional{AbstractSoil},
        constants::PhysicalConstants,
        Δt
    ) where {NF}
    Λ, A, _ = compute_implicit_snow_heat_conduction_coefficients(i, j, grid, fields, explicit_water, snow, soil, constants)
    T = min(fields.snow_temperature[i, j], zero(NF))
    out.snow_temperature[i, j, end] = T
    out.snow_energy[i, j, end] = explicit_energy[i, j] + Δt * (A - Λ * T)
    return nothing
end

"""
    $TYPEDSIGNATURES

Correct the `internal_energy` of the uppermost soil cell at grid cell `i, j` by `−Δt (Q_baseⁿ⁺¹ − Q_baseⁿ) / Δz_soil`,
with `Q_baseⁿ = snow_basal_heat_flux` and `Q_baseⁿ⁺¹ = A − Λ Tⁿ⁺¹`, and update `snow_basal_heat_flux` and
`soil_heat_flux` to `Q_baseⁿ⁺¹`.
"""
@propagate_inbounds function compute_implicit_snow_basal_flux_correction!(
        out, i, j, grid, fields, explicit_water,
        snow::SingleLayerSnow{NF},
        soil::AbstractSoil,
        constants::PhysicalConstants,
        Δt
    ) where {NF}
    Λ, A, _ = compute_implicit_snow_heat_conduction_coefficients(i, j, grid, fields, explicit_water, snow, soil, constants)
    ground_grid = ground_domain(grid)
    k = ground_grid.Nz
    Δz_soil = Δzᵃᵃᶜ(i, j, k, ground_grid)
    T = fields.snow_temperature[i, j]
    Q_base_old = fields.snow_basal_heat_flux[i, j, end]
    # basal flux at the new snow temperature: f κ_base (T_soilⁿ − Tⁿ⁺¹) / Δz_base
    Q_base_new = A - Λ * T
    ΔQ_base = Q_base_new - Q_base_old
    out.internal_energy[i, j, k] -= Δt * ΔQ_base / Δz_soil
    out.snow_basal_heat_flux[i, j, end] = Q_base_new
    out.soil_heat_flux[i, j, end] += ΔQ_base
    return nothing
end

"""
    $TYPEDSIGNATURES

Return the ice content `W_i = −Ū / (ρ_w L_f)` (m SWE) at grid cell `i, j`, clamped to `[0, W⁺]`, with
`Ū = snow_energy` and `W⁺ = explicit_water`.
"""
@propagate_inbounds function compute_snow_ice_content(i, j, grid, fields, explicit_water, constants::PhysicalConstants)
    ρ_w = constants.material.density_water
    L_f = constants.thermodynamics.latent_heat_fusion
    W⁺ = explicit_water[i, j]
    Ū = fields.snow_energy[i, j]
    return clamp(-Ū / (ρ_w * L_f), zero(W⁺), max(W⁺, zero(W⁺)))
end

"""
    $TYPEDSIGNATURES

Return whether the ice content `W_i` of a pack of `W⁺` (m SWE) is resolvable in the number format, i.e.
`W_i > 0` and `ξ_w⁺ = 1 − W_i / W⁺ < 1` after rounding, and `ξ_w⁺` (one if not).
"""
@inline function has_resolvable_ice(W_i::NF, W⁺::NF) where {NF}
    ξ_w⁺ = one(NF) - W_i / ifelse(W_i > zero(NF), W⁺, one(NF))
    has_ice = (W_i > zero(NF)) & (ξ_w⁺ < one(NF))
    return has_ice, ifelse(has_ice, ξ_w⁺, one(NF))
end

"""
    $TYPEDSIGNATURES

Store the diagonal `G′(ξ_wᵐ)` and right-hand side `G′(ξ_wᵐ) ξ_wᵐ − G(ξ_wᵐ)` of the Newton step of the meltwater
drainage at grid cell `i, j`, with `W⁺ = explicit_water`. The coefficients are the identity for a pack without ice.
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

Set `snow_water_equivalent` to `W = W_i / (1 − ξ_w)` and `meltwater_flux` to `(W⁺ − W) / Δt` at grid cell `i, j`,
with the solved `ξ_w = snow_liquid_fraction` bounded to `[min(L_c, ξ_w⁺), ξ_w⁺]` and `W⁺ = explicit_water`. A pack
without ice takes the exact solution of its step.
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

@kernel inbounds = true function compute_implicit_snow_energy_coefficients_kernel!(out, grid, fields, explicit_energy, explicit_water, snow::SingleLayerSnow, args...)
    i, j = @index(Global, NTuple)
    compute_implicit_snow_energy_coefficients!(out, i, j, grid, fields, explicit_energy, explicit_water, snow, args...)
end

@kernel inbounds = true function compute_implicit_snow_energy_update_kernel!(out, grid, fields, explicit_energy, explicit_water, snow::SingleLayerSnow, args...)
    i, j = @index(Global, NTuple)
    compute_implicit_snow_energy_update!(out, i, j, grid, fields, explicit_energy, explicit_water, snow, args...)
end

@kernel inbounds = true function compute_implicit_snow_basal_flux_correction_kernel!(out, grid, fields, explicit_water, snow::SingleLayerSnow, args...)
    i, j = @index(Global, NTuple)
    compute_implicit_snow_basal_flux_correction!(out, i, j, grid, fields, explicit_water, snow, args...)
end
