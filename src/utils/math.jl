"""
    $SIGNATURES

Evaluates `x / (y + eps(NF))` if and only if `y != zero(y)`; returns `Inf` otherwise.
"""
safediv(x::NF, y::NF) where {NF} = ifelse(iszero(y), NF(Inf), x / (y + eps(NF)))

"""
    $TYPEDSIGNATURES

Return the weighted mean `w·X₁ + (1 − w)·X₂` of the two values `X₁` and `X₂` for the weight `0 ≤ w ≤ 1` of `X₁`,
e.g. the area-weighted mean of two surface tiles for the area fraction `w` of the first.
"""
@inline weighted_mean(w, X₁, X₂) = w * X₁ + (1 - w) * X₂

"""
    $SIGNATURES

Return a function `f(z)` that linearly interpolates between the given `knots`.
"""
function piecewise_linear(knots::Pair{<:LengthQuantity}...; extrapolation = Interpolations.Flat())
    # extract coordinates and strip units
    zs = collect(map(ustrip ∘ first, knots))
    ys = collect(map(last, knots))
    @assert issorted(zs, rev = true) "depths must be sorted in descending order"
    interp = Interpolations.interpolate((reverse(zs),), reverse(ys), Interpolations.Gridded(Interpolations.Linear()))
    return Interpolations.extrapolate(interp, extrapolation)
end

@kwdef struct QuadraticFunction{NF}
    "Quadratic coefficient"
    a::NF = 1.0
    "Linear coefficient"
    b::NF = 1.0
    "Constant coefficient"
    c::NF = 0.0
end

function (func::QuadraticFunction{NF})(x::NF) where {NF}
    (; a, b, c) = func
    y = a * x^2 + b * x + c
    return y
end
