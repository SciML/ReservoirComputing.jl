@doc raw"""
    memory_capacity(input, states; max_delay=30, train_ratio=0.8, reg=1.0)

Compute the linear memory capacity of a reservoir following Jaeger (2002).

For each delay ``k = 1, \ldots, K``, a ridge regression readout is trained to
reconstruct the input delayed by ``k`` steps. The per-delay capacity is the
squared Pearson correlation between the true delayed input and the prediction:

```math
MC_k = \frac{\text{cov}^2(u(t-k),\, \hat{u}_k(t))}
            {\text{var}(u(t-k))\;\text{var}(\hat{u}_k(t))}
```

The total memory capacity is ``MC = \sum_{k=1}^{K} MC_k``. In the population
limit, ``MC`` is bounded above by the number of reservoir nodes ``N``
(Jaeger, 2002); finite held-out estimates can exceed ``N``. A finite constant
target or prediction yields `0` with a warning, while nonfinite inputs or a
held-out split with fewer than 3 samples throw `ArgumentError`.

## Arguments

  - `input::AbstractVector`: input signal of length `T` (typically i.i.d.
    uniform in ``[-1, 1]``).
  - `states::AbstractMatrix`: reservoir state matrix of size `(n_features, T)`.

## Keyword Arguments

  - `max_delay::Int=30`: maximum delay ``K`` to evaluate.
  - `train_ratio::Real=0.8`: fraction of valid data used for training. The
    held-out split must contain at least 3 samples.
  - `reg::Real=1.0`: non-negative ridge regression regularization coefficient ``\lambda``.
    With `reg = 0`, redundant features give the minimum-norm least-squares readout.

## Returns

A `NamedTuple` with fields:

  - `total::Real`: total memory capacity ``MC``.
  - `delays::Vector{<:Real}`: per-delay capacities ``MC_k`` for
    ``k = 1, \ldots, K``. The element type is derived from
    `float(promote_type(eltype(input), eltype(states), typeof(reg)))`.

## References

  - Jaeger, H. (2002). "Short term memory in echo state networks."
    GMD Report 152.
"""
function memory_capacity(
        input::AbstractVector,
        states::AbstractMatrix;
        max_delay::Int = 30,
        train_ratio::Real = 0.8,
        reg::Real = 1.0,
    )
    n_steps = length(input)
    size(states, 2) == n_steps || throw(
        DimensionMismatch(
            "states must have $n_steps columns (time steps), got $(size(states, 2))"
        )
    )
    _require_finite(input, "input")
    _require_finite(states, "states")
    max_delay >= 1 || throw(ArgumentError("max_delay must be >= 1, got $max_delay"))
    max_delay < n_steps || throw(
        ArgumentError("max_delay ($max_delay) must be less than signal length ($n_steps)")
    )

    work_type = float(promote_type(eltype(input), eltype(states), typeof(reg)))
    input_work = convert(Vector{work_type}, input)

    valid = (max_delay + 1):n_steps
    n_valid = length(valid)
    design_matrix = Matrix{work_type}(undef, n_valid, size(states, 1))
    copyto!(design_matrix, view(states, :, valid)')

    train_idx, test_idx = _train_test_split(n_valid, train_ratio; min_test = 3)
    design_train = view(design_matrix, train_idx, :)
    design_test = view(design_matrix, test_idx, :)

    ridge = _ridge_factor(design_train; reg = convert(work_type, reg))
    is_static = _is_static(design_test)

    delay_capacities = zeros(work_type, max_delay)

    @inbounds for delay in 1:max_delay
        target = view(input_work, valid .- delay)
        target_train = view(target, train_idx)
        target_test = view(target, test_idx)

        weights = _ridge_solve!(ridge, target_train)
        prediction = _predict(design_test, weights, is_static)

        delay_capacities[delay] = _squared_correlation(target_test, prediction)
    end

    return (total = sum(delay_capacities), delays = delay_capacities)
end
