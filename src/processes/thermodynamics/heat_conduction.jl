# Kernel functions

"""
    $TYPEDSIGNATURES

Compute the internal energy tendency `∂U∂t` as the divergence of the diffusive and advective heat
fluxes,

    ∂U∂t = -∂z(q_diff + q_adv),

where `q_diff` is the [`diffusive_heat_flux`](@ref) and `q_adv` the [`advective_heat_flux`](@ref)
(zero unless the soil water flows).
"""
@propagate_inbounds function compute_energy_tendency(
        i, j, k, grid, fields,
        energy::AbstractThermodynamics,
        args...
    )
    # Operators require the underlying Oceananigans grid
    ground_grid = ground_domain(grid)

    # Divergence of heat fluxes
    ∂U∂t = -∂zᵃᵃᶜ(i, j, k, ground_grid, diffusive_heat_flux, fields, energy, args...) +
        compute_advective_energy_tendency(i, j, k, grid, fields, energy, args...)
    return ∂U∂t
end

"""
    $TYPEDSIGNATURES

Compute the part `-∂z(q_adv)` of the internal energy tendency at `i, j, k` that is due to the
divergence of the [`advective_heat_flux`](@ref) `q_adv`, through all faces of the cell. When the
heat fluxes are integrated implicitly, only the part due to the boundary faces is treated explicitly
([`compute_boundary_advective_energy_tendency`](@ref)).
"""
@propagate_inbounds function compute_advective_energy_tendency(
        i, j, k, grid, fields,
        energy::AbstractThermodynamics,
        args...
    )
    ground_grid = ground_domain(grid)
    return -∂zᵃᵃᶜ(i, j, k, ground_grid, advective_heat_flux, fields, energy, args...)
end

"""
    $TYPEDSIGNATURES

Advective heat flux (W/m², positive upward) at the cell face `i, j, k`. The default is zero, i.e. no
heat is transported by a moving medium; see the method for soil water flow following the Richards
equation.
"""
@inline advective_heat_flux(i, j, k, grid, fields, energy::AbstractThermodynamics, args...) = zero(grid)

"""
    $TYPEDSIGNATURES

Internal energy tendency `∂U∂t` at `i, j, k` from the [`diffusive_heat_flux`](@ref) `q` through the
boundary faces of the column only (bottom of `k = 1`, top of `k = Nz`):

    ∂U∂t = -(δ_{k,Nz} q_{k+½} - δ_{k,1} q_{k-½}) / Δz_k.

`temperature_bcs` is the `NamedTuple` `(bottom, top)` of the boundary conditions on `temperature`. Each
boundary flux is evaluated from the halo by [`compute_explicit_boundary_flux`](@ref): zero for flux and
no-flux conditions, whose halos have zero gradient (flux conditions are added separately), the
prescribed flux for a gradient condition on `temperature`, and zero for a value condition, whose flux
is carried by the implicit operator (see [`ImplicitBoundaryFlux`](@ref)).
"""
@propagate_inbounds function compute_boundary_energy_tendency(
        i, j, k, grid, fields,
        energy::AbstractThermodynamics,
        temperature_bcs::NamedTuple,
        args...
    )
    ground_grid = ground_domain(grid)
    Nz = size(ground_grid, 3)
    # Diffusive heat fluxes through the bottom (1) and top (Nz + 1) faces of the column
    q_bottom = compute_explicit_boundary_flux(i, j, 1, ground_grid, temperature_bcs.bottom, diffusive_heat_flux, fields, energy, args...)
    q_top = compute_explicit_boundary_flux(i, j, Nz + 1, ground_grid, temperature_bcs.top, diffusive_heat_flux, fields, energy, args...)
    # Keep only the fluxes through the boundary faces of cell k
    q_bottom_k = ifelse(k == 1, q_bottom, zero(q_bottom))
    q_top_k = ifelse(k == Nz, q_top, zero(q_top))
    ∂U∂t = -(q_top_k - q_bottom_k) / Δzᵃᵃᶜ(i, j, k, ground_grid)
    return ∂U∂t
end

"""
    compute_explicit_boundary_flux(i, j, k, grid, bc, flux, args...)

Flux through the boundary face `k` (`1` or `Nz + 1`) of column `i, j` that stays explicit when the
interior fluxes are integrated implicitly, given the boundary condition `bc` of the closure variable
at that face: the flux `flux(i, j, k, grid, args...)` evaluated from the halo (e.g.
[`diffusive_heat_flux`](@ref) or [`darcy_flux`](@ref)), or zero for a value condition
(`BoundaryCondition{<:Value}`), whose flux is part of the implicit operator (see
[`ImplicitBoundaryFlux`](@ref)).
"""
@propagate_inbounds compute_explicit_boundary_flux(i, j, k, grid, bc, flux, args...) = flux(i, j, k, grid, args...)

@inline compute_explicit_boundary_flux(i, j, k, grid, ::BoundaryCondition{<:Value}, flux, args...) = zero(grid)

"""
    $TYPEDSIGNATURES

Compute the part of the internal energy tendency `∂U∂t` at `i, j, k` due to the advective heat flux
through the boundary faces of the column that remains explicit when the interior fluxes are
integrated implicitly (see [`BackwardEuler`](@ref)). The default is zero, i.e. no heat is transported by a
moving medium; see the method for soil water flow following the Richards equation.
"""
@inline compute_boundary_advective_energy_tendency(i, j, k, grid, fields, energy::AbstractThermodynamics, args...) = zero(grid)

# Diffusive heat flux term passed to ∂z operator
"""
    $TYPEDSIGNATURES

Compute the diffusive (Fourier) heat flux `q = -κ ∂T/∂z` at the cell face `i, j, k`, with the face
thermal conductivity `κ` of [`compute_face_thermal_conductivity`](@ref).
"""
@propagate_inbounds function diffusive_heat_flux(
        i, j, k, grid, fields,
        energy::AbstractThermodynamics,
        args...
    )
    # Get temperature field
    T = fields.temperature
    # Thermal conductivity at the cell face
    κ = compute_face_thermal_conductivity(i, j, k, grid, fields, energy, args...)
    # Fourier's law: q = -κ ∂T/∂z
    q = -κ * ∂zᵃᵃᶠ(i, j, k, grid, T)
    return q
end

"""
    $TYPEDSIGNATURES

Compute the thermal conductivity at face `k` of the column `i, j`, i.e. between the cells `k - 1` and `k`,
as the arithmetic mean of the cell conductivities ([`compute_thermal_conductivity`](@ref)),

    κ_{k-½} = (κ_{k-1} + κ_k) / 2,

with the cell indices clamped to `1, …, Nz`. At the bottom (`k = 1`) and top (`k = Nz + 1`) boundary faces,
it is therefore the conductivity of the adjacent boundary cell, since the composition of the halo cells
is not defined. This is the face conductivity of both the explicit [`diffusive_heat_flux`](@ref) and the
implicit heat operator ([`compute_implicit_conductivity!`](@ref)).
"""
@propagate_inbounds function compute_face_thermal_conductivity(
        i, j, k, grid, fields,
        energy::AbstractThermodynamics,
        args...
    )
    Nz = size(grid, 3)
    k_lower = max(k - 1, one(k))
    k_upper = min(k, Nz)
    κ_lower = compute_thermal_conductivity(i, j, k_lower, grid, fields, energy, args...)
    κ_upper = compute_thermal_conductivity(i, j, k_upper, grid, fields, energy, args...)
    κ = (κ_lower + κ_upper) / 2
    return κ
end

""" $TYPEDSIGNATURES """
@propagate_inbounds function compute_thermal_conductivity(
        i, j, k, grid, fields,
        energy::AbstractThermodynamics,
        args...
    )
    return compute_thermal_conductivity(energy.thermal_properties)
end
