@doc raw"""
    RecursiveLeastSquares(; forgetting_factor=1.0, reg=1.0e-3)

Recursive least squares (RLS) objective for readout training [Jaeger2002](@cite).

Processes the training samples in order and gives recent samples more weight than old
ones. After sample ``n`` the readout weights are

```math
\mathbf{W}_n
=
\arg\min_{\mathbf{W}}
\sum_{t=1}^{n} \lambda^{n-t}
\left\| \mathbf{y}(t) - \mathbf{W}\,\mathbf{x}(t) \right\|^2
+ \lambda^{n} \, \mathrm{reg} \left\| \mathbf{W} - \mathbf{W}_0 \right\|^2
```

where ``\lambda`` is `forgetting_factor` and ``\mathbf{W}_0`` are the initial weights.

Pass a `RecursiveLeastSquares` to [`train`](@ref) to fit one sequence, starting from
``\mathbf{W}_0 = \mathbf{0}``. To keep adapting the readout as new data arrives, pass a
[`RecursiveLeastSquaresState`](@ref) instead.

## Keyword arguments

  - `forgetting_factor`: ``\lambda \in (0, 1]``. With `1.0` all samples count equally
    and the result is ridge regression. Smaller values follow a changing system faster
    but give noisier weights: the memory is about `1 / (1 - forgetting_factor)` samples,
    which should exceed the number of readout features. Default `1.0`.
  - `reg`: regularization of the initial weights. Must be positive. It is forgotten
    together with the old samples when `forgetting_factor < 1`, down to a tiny value that
    keeps the weights of silent or duplicate features bounded. Default `1.0e-3`.

The element type of the fitted weights is promoted from the features, the targets, and
both hyperparameters. For `Float32` data, pass `Float32` hyperparameters to compute in
`Float32`.

## Throws

  - `ArgumentError`: if `forgetting_factor` is not in ``(0, 1]``, or if `reg` is not
    positive and finite.

## Example

```julia
ps, st = train(model, input_data, target_data, ps, st;
    objective = RecursiveLeastSquares(forgetting_factor = 0.999))
```
"""
struct RecursiveLeastSquares{F <: Real, R <: Real}
    forgetting_factor::F
    reg::R

    function RecursiveLeastSquares(;
            forgetting_factor::F = 1.0, reg::R = 1.0e-3
        ) where {F <: Real, R <: Real}
        0 < forgetting_factor ≤ 1 || throw(
            ArgumentError(
                "RecursiveLeastSquares forgetting_factor must be in (0, 1], " *
                    "got forgetting_factor=$forgetting_factor"
            )
        )
        0 < reg < Inf || throw(
            ArgumentError(
                "RecursiveLeastSquares reg must be positive and finite, got reg=$reg"
            )
        )
        return new{F, R}(forgetting_factor, reg)
    end
end

@doc raw"""
    RecursiveLeastSquaresState(objective, n_features => n_outputs)
    RecursiveLeastSquaresState(objective, initial_weight)

Running state of a [`RecursiveLeastSquares`](@ref) fit, used to train a readout online.

Pass it as the `objective` of [`train`](@ref). Each call continues from the samples seen
so far, so training on consecutive chunks of a sequence gives, up to rounding, the same
weights as training on the whole sequence at once. A chunk can be a single time step.

!!! note

    `train` updates the `RecursiveLeastSquaresState` in place. Create a new one to start
    over, and use a separate one for every readout. Use `deepcopy` to keep a checkpoint.

## Arguments

  - `objective`: the [`RecursiveLeastSquares`](@ref) hyperparameters.
  - `n_features => n_outputs`: size of the readout, starting from zero weights.
    `n_features` counts the features after any state modifiers.
  - `initial_weight`: matrix of size `(n_outputs, n_features)` to start from, for example
    the weights of a readout that has already been trained. `reg` then penalizes the
    distance from these weights.

## Example

```julia
objective = RecursiveLeastSquares(forgetting_factor = 0.999)
recursion = RecursiveLeastSquaresState(objective, 100 => 3)

for (input_chunk, target_chunk) in stream
    ps, st = train(model, input_chunk, target_chunk, ps, st; objective = recursion)
end
```
"""
struct RecursiveLeastSquaresState{
        O <: RecursiveLeastSquares, F <: AbstractMatrix, S <: AbstractVector,
    }
    objective::O
    # `[L; U]` with `L` lower triangular. `L * L'` is the weighted correlation matrix of
    # the features, and the readout weights solve `weight * L = U`.
    factor::F
    # Largest magnitude of each feature, decayed like the samples.
    feature_scale::S

    function RecursiveLeastSquaresState(
            objective::O, initial_weight::AbstractMatrix{<:Real}
        ) where {O <: RecursiveLeastSquares}
        all(isfinite, initial_weight) || throw(
            ArgumentError("initial_weight must contain only finite values")
        )
        T = float(
            promote_type(
                eltype(initial_weight), typeof(objective.forgetting_factor),
                typeof(objective.reg)
            )
        )
        n_features = size(initial_weight, 2)
        factor = [Matrix{T}(I, n_features, n_features); convert(Matrix{T}, initial_weight)]
        factor .*= sqrt(T(objective.reg))
        feature_scale = zeros(T, n_features)
        return new{O, typeof(factor), typeof(feature_scale)}(
            objective, factor, feature_scale
        )
    end
end

function RecursiveLeastSquaresState(
        objective::RecursiveLeastSquares,
        (n_features, n_outputs)::Pair{<:IntegerType, <:IntegerType}
    )
    return RecursiveLeastSquaresState(
        objective, zeros(typeof(objective.reg), Int(n_outputs), Int(n_features))
    )
end

function Base.show(io::IO, recursion::RecursiveLeastSquaresState)
    n_rows, n_features = size(recursion.factor)
    print(io, "RecursiveLeastSquaresState($(n_features) => $(n_rows - n_features)")
    print(io, ", forgetting_factor=$(recursion.objective.forgetting_factor)")
    return print(io, ", reg=$(recursion.objective.reg))")
end

# Returns the decayed diagonal of one column of `factor` and the decay of its other entries.
#
# Forgetting also fades `reg`. A feature that copies other features, as saturated neurons
# do, would then be left with rounding errors only, and its weights would diverge. Its
# diagonal therefore stops at a small fraction of the feature's magnitude, which acts like a
# tiny ridge penalty. The other entries keep decaying. If they stopped too, the column would
# remember its old targets forever.
function __decay_column(diagonal::T, feature_scale::T, decay::T) where {T <: Real}
    # a silent feature keeps its weights, so its whole column stops before it underflows
    column_decay = clamp(sqrt(floatmin(T)) / diagonal, decay, one(T))
    smallest_diagonal = min(diagonal, sqrt(eps(T)) * feature_scale)
    return max(column_decay * diagonal, smallest_diagonal), column_decay
end

# Adds one sample to `factor` with a plane rotation per feature. The usual form of RLS
# updates the inverse correlation matrix by subtraction, which loses positive definiteness
# in finite precision and diverges for the ill-conditioned states of a reservoir. Rotations
# of the factor cannot, and they read and write half as much memory.
function __rotate_sample!(
        factor::AbstractMatrix{T}, feature_scale::AbstractVector{T},
        sample::AbstractVector{T}, decay::T
    ) where {T <: Real}
    n_rows, n_features = size(factor)
    length(sample) == n_rows || throw(
        DimensionMismatch("sample has length $(length(sample)), expected $n_rows")
    )
    # before the loop, which overwrites `sample`
    feature_scale .= max.(decay .* feature_scale, abs.(view(sample, 1:n_features)))
    @inbounds for j in 1:n_features
        diagonal, column_decay = __decay_column(factor[j, j], feature_scale[j], decay)
        radius = hypot(diagonal, sample[j])
        cosine = diagonal / radius
        sine = sample[j] / radius
        factor[j, j] = radius
        @simd for i in (j + 1):n_rows
            factor_entry = column_decay * factor[i, j]
            sample_entry = sample[i]
            factor[i, j] = muladd(cosine, factor_entry, sine * sample_entry)
            sample[i] = muladd(cosine, sample_entry, -sine * factor_entry)
        end
    end
    return factor
end

# Same update as rotating the samples in one by one, done with one QR factorization. This is
# several times faster once there are at least as many samples as features.
function __factorize_samples!(
        factor::AbstractMatrix{T}, feature_scale::AbstractVector{T},
        samples::AbstractMatrix{T}, decay::T
    ) where {T <: Real}
    n_rows, n_features = size(factor)
    n_samples = size(samples, 2)
    rows = similar(factor, n_features + n_samples, n_rows)
    sample_rows = view(rows, (n_features + 1):(n_features + n_samples), :)
    sample_decay = decay .^ ((n_samples - 1):-1:0)
    sample_rows .= sample_decay .* transpose(samples)
    block_decay = decay^n_samples
    for j in 1:n_features
        feature_scale[j] = max(
            block_decay * feature_scale[j], maximum(abs, view(sample_rows, :, j))
        )
        diagonal, column_decay = __decay_column(
            factor[j, j], feature_scale[j], block_decay
        )
        rows[j, :] .= column_decay .* view(factor, :, j)
        rows[j, j] = diagonal
    end
    triangle = qr!(rows).R
    for j in 1:n_features
        # QR leaves the sign of each row open, the rotations need a positive diagonal
        factor[:, j] .= copysign(one(T), triangle[j, j]) .* view(triangle, j, :)
    end
    return factor
end

function __add_samples!(
        recursion::RecursiveLeastSquaresState,
        states::AbstractMatrix, target_data::AbstractMatrix
    )
    (; factor, feature_scale) = recursion
    T = eltype(factor)
    n_features = size(factor, 2)
    n_samples = size(states, 2)
    decay = sqrt(convert(T, recursion.objective.forgetting_factor))
    # Decaying `factor` by much more than 1/10 at once would round away what it knows about
    # features that are silent in the block. This allows blocks of about 4.6 times the
    # memory `1 / (1 - forgetting_factor)`.
    longest_block = abs(log(T(0.1)) / log(decay))
    # Blocks longer than `16 * n_features` would take more memory without being faster.
    block_length = max(1, floor(Int, min(n_samples, longest_block, 16 * n_features)))
    for block in Iterators.partition(1:n_samples, block_length)
        block_samples = convert(
            Matrix{T}, [view(states, :, block); view(target_data, :, block)]
        )
        if length(block) < n_features
            for sample in eachcol(block_samples)
                __rotate_sample!(factor, feature_scale, sample, decay)
            end
        else
            __factorize_samples!(factor, feature_scale, block_samples, decay)
        end
    end
    return recursion
end

# `T` can have a smaller range than the data, for example `Float32` for `Float64` data.
__all_finite(::Type{T}, data) where {T <: Real} = all(x -> isfinite(T(x)), data)

function __readout_weight(recursion::RecursiveLeastSquaresState)
    (; factor) = recursion
    n_rows, n_features = size(factor)
    lower = LowerTriangular(view(factor, 1:n_features, 1:n_features))
    weight_transpose = permutedims(view(factor, (n_features + 1):n_rows, :))
    return permutedims(ldiv!(lower', weight_transpose))
end

function __fit_readout(
        recursion::RecursiveLeastSquaresState,
        states::AbstractMatrix, target_data::AbstractMatrix;
        solver = nothing, kwargs...
    )
    solver === nothing || throw(
        ArgumentError(
            "solver is not supported for recursive least squares; omit the solver keyword."
        )
    )
    isempty(kwargs) || throw(
        ArgumentError(
            "unsupported keyword arguments for recursive least squares: " *
                "$(Tuple(keys(kwargs)))"
        )
    )
    n_samples = size(states, 2)
    n_target_samples = size(target_data, 2)
    n_samples == n_target_samples || throw(
        DimensionMismatch(
            "states has $n_samples samples, targets has $n_target_samples"
        )
    )
    n_samples > 0 || throw(
        ArgumentError("recursive least squares requires at least one training sample")
    )
    (; factor) = recursion
    n_features = size(factor, 2)
    n_outputs = size(factor, 1) - n_features
    (size(states, 1), size(target_data, 1)) == (n_features, n_outputs) || throw(
        DimensionMismatch(
            "RecursiveLeastSquaresState expects $n_features features and $n_outputs " *
                "outputs, got $(size(states, 1)) features and $(size(target_data, 1)) " *
                "outputs"
        )
    )
    # Checked before the first update because a NaN could never be removed from the factor.
    T = eltype(factor)
    __all_finite(T, states) && __all_finite(T, target_data) || throw(
        ArgumentError("recursive least squares requires finite features and targets")
    )
    __add_samples!(recursion, states, target_data)
    return __readout_weight(recursion)
end

function __fit_readout(
        objective::RecursiveLeastSquares,
        states::AbstractMatrix, target_data::AbstractMatrix; kwargs...
    )
    T = promote_type(eltype(states), eltype(target_data))
    initial_weight = zeros(T, size(target_data, 1), size(states, 1))
    recursion = RecursiveLeastSquaresState(objective, initial_weight)
    return __fit_readout(recursion, states, target_data; kwargs...)
end
