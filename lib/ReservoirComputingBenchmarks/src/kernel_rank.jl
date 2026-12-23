function _effective_rank(state_matrix::AbstractMatrix; threshold::Real = 0.01)
    isfinite(threshold) && threshold > 0 ||
        throw(ArgumentError("threshold must be finite and positive, got $threshold"))
    isempty(state_matrix) && return 0
    _require_finite(state_matrix, "states")
    singular_values = svdvals(state_matrix)
    max_singular = isempty(singular_values) ? zero(eltype(singular_values)) :
        maximum(singular_values)
    max_singular <= 0 && return 0
    return count(>(threshold * max_singular), singular_values)
end

@doc raw"""
    kernel_rank(states; threshold=0.01)

Compute the **kernel rank** of a reservoir, defined as the numerical rank of a
matrix whose columns are reservoir final states reached after driving the
reservoir with `n` distinct random input streams.

A higher kernel rank indicates a richer separation property: the reservoir
maps different inputs to linearly independent state vectors, which is a
prerequisite for high computational power.

## Arguments

  - `states::AbstractMatrix`: matrix of size `(n_features, n)` whose columns
    are final reservoir states from `n` independent driving runs.

## Keyword Arguments

  - `threshold::Real=0.01`: positive relative threshold on singular values.

## Returns

  - `Int`: numerical rank, in `[0, min(n_features, n)]`.

## References

  - Legenstein, R. & Maass, W. (2007). "Edge of chaos and prediction of
    computational performance for neural circuit models." *Neural Networks*,
    20(3), 323–334.
"""
function kernel_rank(states::AbstractMatrix; threshold::Real = 0.01)
    return _effective_rank(states; threshold = threshold)
end

@doc raw"""
    generalization_rank(states; threshold=0.01)

Compute the **generalization rank** of a reservoir, defined as the numerical
rank of a matrix whose columns are reservoir final states reached after
driving the reservoir with `n` slightly perturbed copies of a common input
stream.

A *lower* generalization rank indicates that the reservoir collapses similar
inputs to similar states (good generalization). The difference
`kernel_rank - generalization_rank` peaks at the *edge of chaos* and predicts
computational performance (Legenstein & Maass, 2007).

## Arguments

  - `states::AbstractMatrix`: matrix of size `(n_features, n)` whose columns
    are final reservoir states from `n` perturbed driving runs.

## Keyword Arguments

  - `threshold::Real=0.01`: positive relative threshold on singular values.

## Returns

  - `Int`: numerical rank, in `[0, min(n_features, n)]`.

## References

  - Legenstein, R. & Maass, W. (2007). "Edge of chaos and prediction of
    computational performance for neural circuit models." *Neural Networks*,
    20(3), 323–334.
"""
function generalization_rank(states::AbstractMatrix; threshold::Real = 0.01)
    return _effective_rank(states; threshold = threshold)
end
