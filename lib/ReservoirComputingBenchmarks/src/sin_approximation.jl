@doc raw"""
    sin_approximation(input, states; freq=π, train_ratio=0.8, reg=1.0,
                      metric=nmse, washout::Integer=0)

Evaluate how well a reservoir approximates ``\sin(\omega\, u(t))``.

The readout has a bias term, which `reg` does not penalize. Use
[`nonlinear_transformation`](@ref) directly for custom transformations.

## Arguments

  - `input::AbstractVector`: driving input signal of length `T`.
  - `states::AbstractMatrix`: reservoir state matrix of size `(n_features, T)`.

## Keyword Arguments

  - `freq::Real=π`: angular frequency ``\omega``.
  - `train_ratio::Real=0.8`: fraction of valid data used for training.
  - `reg::Real=1.0`: non-negative ridge regression regularization coefficient.
    With `reg = 0`, redundant features give the minimum-norm least-squares readout.
  - `metric`: error metric `(y_true, y_pred) -> score`. Built-ins:
    [`nmse`](@ref), [`rnmse`](@ref), [`mse`](@ref).
  - `washout::Integer=0`: number of initial time steps discarded before
    training/testing.

## Returns

A `NamedTuple` with fields:

  - `score::Real`: error metric on the test split.
  - `target::Vector{<:Real}`: full target signal `sin.(freq .* input)`. See
    [`nonlinear_transformation`](@ref) for the element-type rule.
"""
function sin_approximation(
        input::AbstractVector,
        states::AbstractMatrix;
        freq::Real = π,
        train_ratio::Real = 0.8,
        reg::Real = 1.0,
        metric = nmse,
        washout::Integer = 0,
    )
    return nonlinear_transformation(
        input,
        states;
        f = x -> sin(freq * x),
        train_ratio = train_ratio,
        reg = reg,
        metric = metric,
        washout = washout,
    )
end
