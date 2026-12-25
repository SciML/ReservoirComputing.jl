@doc raw"""
    nonlinear_transformation(input, states; f=x->sin(π*x), train_ratio=0.8,
                             reg=1.0, metric=nmse, washout::Integer=0)

Evaluate how well a reservoir reproduces a memoryless nonlinear transformation
``f(u(t))`` of the current input.

A ridge regression readout is trained from `states` to the target `f.(input)`,
and the metric is reported on a held-out tail of the trajectory. The readout has
a bias term, which `reg` does not penalize, so that targets with a nonzero mean
can be fitted.

## Arguments

  - `input::AbstractVector`: driving input signal of length `T`.
  - `states::AbstractMatrix`: reservoir state matrix of size `(n_features, T)`.

## Keyword Arguments

  - `f`: scalar nonlinearity applied element-wise to `input`. Default ``\sin(\pi x)``.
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
  - `target::Vector{<:Real}`: full target signal `f.(input)`. The element type
    is derived from `float(promote_type(eltype(f.(input)), eltype(states), typeof(reg)))`.

## References

  - Lukoševičius, M. (2012). "A practical guide to applying echo state networks."
    *Neural Networks: Tricks of the Trade*, Springer.
"""
function nonlinear_transformation(
        input::AbstractVector,
        states::AbstractMatrix;
        f = x -> sin(π * x),
        train_ratio::Real = 0.8,
        reg::Real = 1.0,
        metric = nmse,
        washout::Integer = 0,
    )
    n_steps = length(input)
    size(states, 2) == n_steps || throw(
        DimensionMismatch(
            "states must have $n_steps columns (time steps), got $(size(states, 2))"
        )
    )
    _require_finite(input, "input")
    _require_finite(states, "states")
    0 <= washout < n_steps ||
        throw(ArgumentError("washout must be in [0, $n_steps), got $washout"))

    valid = (washout + 1):n_steps
    n_valid = length(valid)
    n_valid >= 2 ||
        throw(ArgumentError("Not enough samples after washout: $n_valid"))

    transformed = f.(input)
    _require_finite(transformed, "transformed target")

    work_type = float(promote_type(eltype(transformed), eltype(states), typeof(reg)))
    target = convert(Vector{work_type}, transformed)

    design_matrix = Matrix{work_type}(undef, n_valid, size(states, 1))
    copyto!(design_matrix, view(states, :, valid)')

    train_idx, test_idx = _train_test_split(n_valid, train_ratio)

    target_valid = view(target, valid)
    prediction = _biased_ridge_prediction(
        view(design_matrix, train_idx, :),
        view(target_valid, train_idx),
        view(design_matrix, test_idx, :);
        reg = convert(work_type, reg),
    )
    # A copy, so that a mutating metric cannot alter the returned target.
    score = metric(target_valid[test_idx], prediction)

    return (score = score, target = target)
end
