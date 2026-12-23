@doc raw"""
    nonlinear_memory(input, states; f=x->x^2, max_delay=30, train_ratio=0.8, reg=1.0)

Compute the nonlinear memory capacity of a reservoir following Inubushi &
Yoshimura (2017). For each delay ``k = 1, \ldots, K``, a ridge regression
readout is trained to reconstruct ``f(u(t-k))`` from the reservoir state at
time ``t``. The per-delay capacity is the squared Pearson correlation between
target and prediction, and the total capacity is the sum.

When ``f(x) = x`` this reduces to the linear [`memory_capacity`](@ref). In the
population limit, the total capacity is bounded above by the number of
reservoir nodes ``N``; finite held-out estimates can exceed ``N``. A finite
constant target or prediction yields `0` with a warning, while nonfinite inputs
or a held-out split with fewer than 3 samples throw `ArgumentError`.

```math
NMC_k = \frac{\text{cov}^2(f(u(t-k)),\, \hat{y}_k(t))}
              {\text{var}(f(u(t-k)))\;\text{var}(\hat{y}_k(t))}
```

## Arguments

  - `input::AbstractVector`: input signal of length `T` (typically i.i.d.
    uniform in ``[-1, 1]``).
  - `states::AbstractMatrix`: reservoir state matrix of size `(n_features, T)`.

## Keyword Arguments

  - `f`: scalar nonlinearity applied to the delayed input. Default ``x \mapsto x^2``.
  - `max_delay::Int=30`: maximum delay ``K``.
  - `train_ratio::Real=0.8`: fraction of valid data used for training. The
    held-out split must contain at least 3 samples.
  - `reg::Real=1.0`: non-negative ridge regression regularization coefficient.
    With `reg = 0`, redundant features give the minimum-norm least-squares readout.

## Returns

A `NamedTuple` with fields:

  - `total::Real`: total nonlinear memory capacity.
  - `delays::Vector{<:Real}`: per-delay capacities ``NMC_k``. The element type
    is derived from `float(promote_type(eltype(f.(input)), eltype(states), typeof(reg)))`.

## References

  - Inubushi, M. & Yoshimura, K. (2017). "Reservoir computing beyond
    memory-nonlinearity trade-off." *Scientific Reports*, 7, 10199.
"""
function nonlinear_memory(
        input::AbstractVector,
        states::AbstractMatrix;
        f = x -> x^2,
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

    transformed = f.(input)
    _require_finite(transformed, "transformed target")

    work_type = float(promote_type(eltype(transformed), eltype(states), typeof(reg)))
    transformed_work = convert(Vector{work_type}, transformed)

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
        target = view(transformed_work, valid .- delay)
        target_train = view(target, train_idx)
        target_test = view(target, test_idx)

        weights = _ridge_solve!(ridge, target_train)
        prediction = _predict(design_test, weights, is_static)

        delay_capacities[delay] = _squared_correlation(target_test, prediction)
    end

    return (total = sum(delay_capacities), delays = delay_capacities)
end
