const _NARMA_2 = (alpha = 0.4, beta = 0.4, gamma = 0.6, delta = 0.1)
const _NARMA_10 = (alpha = 0.3, beta = 0.05, gamma = 1.5, delta = 0.1)
const _NARMA_30 = (alpha = 0.2, beta = 0.04, gamma = 1.5, delta = 0.001)

@inline function _narma_coeffs(order::Int)
    order == 2 && return _NARMA_2
    order == 10 && return _NARMA_10
    order == 30 && return _NARMA_30
    return nothing
end

@doc raw"""
    generate_narma(input; order=10, alpha=nothing, beta=nothing, gamma=nothing,
                   delta=nothing, normalize=true, input_bounds=nothing)

Generate a NARMA target signal from the given input.

For `order == 2` (Atiya & Parlos 2000, Eq. 12):

```math
y(k{+}1) = \alpha\, y(k) + \beta\, y(k)\, y(k{-}1)
       + \gamma\, u(k)^3 + \delta
```

For `order >= 3` (Atiya & Parlos 2000, general NARMA-N):

```math
y(t{+}1) = \alpha\, y(t) + \beta\, y(t) \sum_{i=0}^{N-1} y(t{-}i)
            + \gamma\, u(t{-}N{+}1)\, u(t) + \delta
```

## Arguments

  - `input::AbstractVector`: driving input signal of length `T`.

## Keyword Arguments

  - `order::Int=10`: NARMA system order ``N``. Must be ``\geq 2``.
  - `alpha`, `beta`, `gamma`, `delta`: recurrence coefficients. When `nothing`
    (default), standard values are used for orders 2, 10, and 30. All four
    must be provided explicitly for other orders.
  - `normalize::Bool=true`: linearly map input to ``[0, 0.5]`` before
    computing the recurrence.
  - `input_bounds::Union{Nothing, Tuple{Real, Real}}=nothing`: optional fixed
    `(lower, upper)` domain bounds used when `normalize=true`. When `nothing`,
    the extrema of `input` are used.

## Returns

  - `Vector{<:Real}`: NARMA target signal of length `T`. The element type is
    inferred from `float(promote_type(...))` across `input` and any explicitly
    supplied coefficients or `input_bounds`.

## References

  - Atiya, A.F. & Parlos, A.G. (2000). "New results on recurrent network
    training." *IEEE Trans. Neural Networks*, 11(3).
  - Schrauwen, B. et al. (2008). "Improving reservoirs using intrinsic
    plasticity." *Neurocomputing*, 71(7–9).
"""
function generate_narma(
        input::AbstractVector;
        order::Int = 10,
        alpha::Union{Real, Nothing} = nothing,
        beta::Union{Real, Nothing} = nothing,
        gamma::Union{Real, Nothing} = nothing,
        delta::Union{Real, Nothing} = nothing,
        normalize::Bool = true,
        input_bounds::Union{Nothing, Tuple{Real, Real}} = nothing,
    )
    order >= 2 || throw(ArgumentError("NARMA order must be >= 2, got $order"))
    _require_finite(input, "input")

    preset = _narma_coeffs(order)
    if preset !== nothing
        alpha_raw = something(alpha, preset.alpha)
        beta_raw = something(beta, preset.beta)
        gamma_raw = something(gamma, preset.gamma)
        delta_raw = something(delta, preset.delta)
    elseif isnothing(alpha) || isnothing(beta) || isnothing(gamma) || isnothing(delta)
        throw(
            ArgumentError(
                "No default coefficients for NARMA-$order. " *
                    "Provide alpha, beta, gamma, delta explicitly."
            )
        )
    else
        alpha_raw, beta_raw, gamma_raw, delta_raw = alpha, beta, gamma, delta
    end

    all(isfinite, (alpha_raw, beta_raw, gamma_raw, delta_raw)) || throw(
        ArgumentError(
            "NARMA coefficients must be finite, got " *
                "(alpha=$alpha_raw, beta=$beta_raw, gamma=$gamma_raw, delta=$delta_raw)"
        )
    )

    n_steps = length(input)
    n_steps > order || throw(
        ArgumentError("Input length ($n_steps) must be greater than order ($order)")
    )

    promoted_type = eltype(input)
    for value in (alpha, beta, gamma, delta)
        value === nothing || (promoted_type = promote_type(promoted_type, typeof(value)))
    end
    if input_bounds !== nothing
        promoted_type = promote_type(
            promoted_type, typeof(input_bounds[1]), typeof(input_bounds[2])
        )
    end
    work_type = float(promoted_type)

    alpha_w = convert(work_type, alpha_raw)
    beta_w = convert(work_type, beta_raw)
    gamma_w = convert(work_type, gamma_raw)
    delta_w = convert(work_type, delta_raw)

    scaled_input = if normalize
        _normalize(
            input,
            zero(work_type),
            convert(work_type, 1 // 2);
            input_bounds = input_bounds,
        )
    else
        convert(Vector{work_type}, input)
    end
    target = zeros(work_type, n_steps)

    if order == 2
        @inbounds for step in 3:n_steps
            target[step] = alpha_w * target[step - 1] +
                beta_w * target[step - 1] * target[step - 2] +
                gamma_w * scaled_input[step - 1]^3 +
                delta_w
        end
    else
        @inbounds for step in (order + 1):n_steps
            target[step] = alpha_w * target[step - 1] +
                beta_w * target[step - 1] * sum(@view target[(step - order):(step - 1)]) +
                gamma_w * scaled_input[step - order] * scaled_input[step - 1] +
                delta_w
        end
    end

    idx = findfirst(!isfinite, target)
    if idx !== nothing
        @warn "NARMA-$order target diverged at time step $idx (value: $(target[idx])). " *
            "Consider using normalize=true or adjusting coefficients."
    end

    return target
end

@doc raw"""
    narma(input, states; order=10, metric=nmse, train_ratio=0.8, reg=1.0,
          washout=nothing, normalize=true, input_bounds=nothing,
          alpha=nothing, beta=nothing, gamma=nothing, delta=nothing)

Evaluate reservoir performance on the NARMA-N task.

Determines the temporal train/test split first, generates the NARMA target from
`input`, trains a ridge regression readout from `states` to the target, and
computes the error metric on held-out data. The readout has a bias term, which
`reg` does not penalize, because the NARMA target has a nonzero mean.

When `normalize=true` and `input_bounds=nothing`, input extrema are fit on the
training prefix `input[1:train_end]` only so held-out inputs cannot leak into
training labels. Pass `input_bounds=(lo, hi)` to use fixed scaling across
datasets.

## Arguments

  - `input::AbstractVector`: driving input signal of length `T`.
  - `states::AbstractMatrix`: reservoir state matrix of size `(n_features, T)`.

## Keyword Arguments

  - `order::Int=10`: NARMA system order.
  - `metric=nmse`: any callable with the signature `(y_true, y_pred) -> score`.
    Built-in options: [`nmse`](@ref), [`rnmse`](@ref), [`mse`](@ref).
  - `train_ratio::Real=0.8`: fraction of valid data used for training.
  - `reg::Real=1.0`: non-negative ridge regression regularization coefficient.
    With `reg = 0`, redundant features give the minimum-norm least-squares readout.
  - `washout::Union{Int,Nothing}=nothing`: number of initial time steps to
    discard. Defaults to `order`.
  - `normalize::Bool=true`: linearly map input to ``[0, 0.5]`` before
    computing the recurrence.
  - `input_bounds::Union{Nothing, Tuple{Real, Real}}=nothing`: optional fixed
    `(lower, upper)` bounds for normalization.
  - `alpha`, `beta`, `gamma`, `delta`: optional NARMA recurrence coefficients.

## Returns

A `NamedTuple` with fields:

  - `score::Real`: the computed error metric.
  - `target::Vector{<:Real}`: the full NARMA target signal (see
    [`generate_narma`](@ref) for its element type).

## Examples

```julia
using ReservoirComputingBenchmarks
using Statistics: mean

input = rand(1000)
states = randn(50, 1000)

result = narma(input, states; order=10, metric=nmse)

custom_metric(y_true, y_pred) = mean(abs.(y_true .- y_pred))
result = narma(input, states; order=10, metric=custom_metric)
```
"""
function narma(
        input::AbstractVector,
        states::AbstractMatrix;
        order::Int = 10,
        metric = nmse,
        train_ratio::Real = 0.8,
        reg::Real = 1.0,
        washout::Union{Int, Nothing} = nothing,
        normalize::Bool = true,
        input_bounds::Union{Nothing, Tuple{Real, Real}} = nothing,
        alpha::Union{Real, Nothing} = nothing,
        beta::Union{Real, Nothing} = nothing,
        gamma::Union{Real, Nothing} = nothing,
        delta::Union{Real, Nothing} = nothing,
    )
    n_steps = length(input)
    size(states, 2) == n_steps || throw(
        DimensionMismatch(
            "states must have $n_steps columns (time steps), got $(size(states, 2))"
        )
    )
    _require_finite(input, "input")
    _require_finite(states, "states")
    order >= 2 || throw(ArgumentError("NARMA order must be >= 2, got $order"))
    n_steps > order || throw(
        ArgumentError("Input length ($n_steps) must be greater than order ($order)")
    )

    washout_steps = something(washout, order)
    0 <= washout_steps < n_steps ||
        throw(ArgumentError("washout must be in [0, $n_steps), got $washout_steps"))
    valid = (washout_steps + 1):n_steps
    n_valid = length(valid)

    train_idx, test_idx = _train_test_split(n_valid, train_ratio)
    resolved_bounds = if normalize && input_bounds === nothing
        train_end = valid[last(train_idx)]
        extrema(view(input, 1:train_end))
    else
        input_bounds
    end

    target = generate_narma(
        input;
        order = order,
        alpha = alpha,
        beta = beta,
        gamma = gamma,
        delta = delta,
        normalize = normalize,
        input_bounds = resolved_bounds,
    )

    work_type = float(promote_type(eltype(target), eltype(states), typeof(reg)))

    design_matrix = Matrix{work_type}(undef, n_valid, size(states, 1))
    copyto!(design_matrix, view(states, :, valid)')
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
