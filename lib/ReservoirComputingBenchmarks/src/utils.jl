# Reusable ridge factorization. With the thin factors of `[X; sqrt(reg) * I]`
# stored as `left * lower * right'`, the weights for a target `y` are
# `right * (lower \ (left' * y))`.
struct _RidgeFactor{T <: AbstractFloat}
    left::Matrix{T}
    lower::LowerTriangular{T, Matrix{T}}
    right::Matrix{T}
    rhs_buf::Vector{T}
    weight_buf::Vector{T}
end

function _require_finite(values::AbstractArray, name::AbstractString)
    all(isfinite, values) ||
        throw(ArgumentError("$name must contain only finite values"))
    return nothing
end

function _require_matching_vectors(y_true::AbstractVector, y_pred::AbstractVector)
    length(y_true) == length(y_pred) || throw(
        DimensionMismatch(
            "y_true has length $(length(y_true)), y_pred has length $(length(y_pred))"
        )
    )
    isempty(y_true) && throw(ArgumentError("Input vectors must be non-empty"))
    return nothing
end

# Factorizing the augmented design instead of `X'X + reg * I` avoids squaring the
# condition number. Column pivoting exposes redundant features, and the second QR
# then selects the minimum-norm weights.
function _ridge_factor(design_matrix::AbstractMatrix; reg::Real = 1.0)
    isfinite(reg) && reg >= 0 || throw(
        ArgumentError("Regularization coefficient must be finite and >= 0, got $reg")
    )
    # Float16 rounding noise is too coarse to tell redundant features from real ones.
    work_type = promote_type(float(promote_type(eltype(design_matrix), typeof(reg))), Float32)
    n_samples, n_features = size(design_matrix)
    n_features >= 1 || throw(
        ArgumentError("states must have at least 1 feature row, got $n_features")
    )
    augmented = Matrix{work_type}(undef, n_samples + n_features, n_features)
    fill!(augmented, zero(work_type))
    copyto!(view(augmented, 1:n_samples, :), design_matrix)
    penalty = sqrt(convert(work_type, reg))
    @inbounds for idx in 1:n_features
        augmented[n_samples + idx, idx] = penalty
    end

    # `min(size...) * eps` is below the rounding noise of tall designs, so exact
    # duplicates would pass as independent; `max(size...) * eps` would discard
    # genuine low-amplitude Float32 features.
    cutoff = work_type(2 * sqrt(length(augmented)) * eps(work_type))
    pivoted = qr!(augmented, ColumnNorm())
    pivots = abs.(diag(pivoted.R))
    n_kept = count(>(cutoff * first(pivots)), pivots)

    row_factor = qr!(permutedims(pivoted.R[1:n_kept, :]))
    left = Matrix(pivoted.Q)[1:n_samples, 1:n_kept]
    lower = LowerTriangular(permutedims(row_factor.R))
    right = Matrix{work_type}(undef, n_features, n_kept)
    right[pivoted.p, :] = Matrix(row_factor.Q)
    rhs_buf = Vector{work_type}(undef, n_kept)
    weight_buf = Vector{work_type}(undef, n_features)
    return _RidgeFactor(left, lower, right, rhs_buf, weight_buf)
end

# Returns the internal buffer, which the next solve overwrites.
function _ridge_solve!(ridge::_RidgeFactor, target::AbstractVector)
    mul!(ridge.rhs_buf, ridge.left', target)
    ldiv!(ridge.lower, ridge.rhs_buf)
    return mul!(ridge.weight_buf, ridge.right, ridge.rhs_buf)
end

function _ridge_regression(
        design_matrix::AbstractMatrix, target::AbstractVector; reg::Real = 1.0
    )
    work_type = float(promote_type(eltype(design_matrix), eltype(target), typeof(reg)))
    design_work = convert(Matrix{work_type}, design_matrix)
    ridge = _ridge_factor(design_work; reg = reg)
    weights = _ridge_solve!(ridge, convert(Vector{work_type}, target))
    return convert(Vector{work_type}, weights)
end

# Measured from the first value, so that the mean of identical values is exact.
function _mean(values::AbstractVector)
    offset = first(values)
    return offset + sum(value -> value - offset, values) / length(values)
end

# Ridge readout with a bias term. Centering on the training means leaves the bias out
# of the penalty, so `reg` does not pull predictions towards zero.
function _biased_ridge_prediction(
        design_train::AbstractMatrix{T},
        target_train::AbstractVector,
        design_test::AbstractMatrix{T};
        reg::Real = 1.0,
    ) where {T <: AbstractFloat}
    target_work = convert(Vector{T}, target_train)
    target_mean = _mean(target_work)
    feature_means = permutedims(T[_mean(feature) for feature in eachcol(design_train)])
    weights = _ridge_regression(
        design_train .- feature_means, target_work .- target_mean; reg = reg
    )
    return (design_test .- feature_means) * weights .+ target_mean
end

# Predictions from features that never change are constant, but the matrix product may
# round rows differently, and that noise would be scored as signal.
function _predict(design_matrix::AbstractMatrix, weights::AbstractVector, is_static::Bool)
    prediction = design_matrix * weights
    is_static && fill!(prediction, first(prediction))
    return prediction
end

_is_static(design_matrix::AbstractMatrix) =
    all(feature -> all(==(first(feature)), feature), eachcol(design_matrix))

# Exact for integers: distinct large values can round to the same float.
_exact_integer(value::Integer) = signed(widen(value))
_exact_integer(value::Bool) = Int(value)

# `(minuend - subtrahend) / scale` without losing integer precision or overflowing
# on finite floats. `scale` must be a power of two so that dividing by it is exact.
function _scaled_difference(
        ::Type{T}, minuend::Integer, subtrahend::Integer, scale::T
    ) where {T <: Real}
    return T(_exact_integer(minuend) - _exact_integer(subtrahend)) / scale
end
function _scaled_difference(
        ::Type{T}, minuend::Real, subtrahend::Real, scale::T
    ) where {T <: Real}
    return T(minuend) / scale - T(subtrahend) / scale
end

# Largest power of two not above `magnitude`, which must be finite and positive.
_binary_scale(magnitude::Real) = ldexp(one(magnitude), exponent(magnitude))

function _squared_correlation(y_true::AbstractVector, y_pred::AbstractVector)
    _require_matching_vectors(y_true, y_pred)
    n_samples = length(y_true)
    n_samples >= 3 || throw(
        ArgumentError("Squared correlation requires at least 3 samples, got $n_samples")
    )
    _require_finite(y_true, "y_true")
    _require_finite(y_pred, "y_pred")
    work_type = float(promote_type(eltype(y_true), eltype(y_pred)))
    first_true = work_type(first(y_true))
    first_pred = work_type(first(y_pred))
    if all(val -> work_type(val) == first_true, y_true) ||
            all(val -> work_type(val) == first_pred, y_pred)
        @warn "Squared correlation is 0 for constant target or prediction."
        return zero(work_type)
    end
    mag_true = maximum(val -> abs(work_type(val)), y_true)
    mag_pred = maximum(val -> abs(work_type(val)), y_pred)
    if iszero(mag_true) || iszero(mag_pred)
        @warn "Squared correlation is 0 for constant target or prediction."
        return zero(work_type)
    end
    mag_true = _binary_scale(mag_true)
    mag_pred = _binary_scale(mag_pred)
    mean_true = sum(val -> work_type(val) / mag_true, y_true) / n_samples
    mean_pred = sum(val -> work_type(val) / mag_pred, y_pred) / n_samples
    scale_true = maximum(val -> abs(work_type(val) / mag_true - mean_true), y_true)
    scale_pred = maximum(val -> abs(work_type(val) / mag_pred - mean_pred), y_pred)
    if iszero(scale_true) || iszero(scale_pred)
        @warn "Squared correlation is 0 for constant target or prediction."
        return zero(work_type)
    end
    cross_sum = zero(work_type)
    true_sq = zero(work_type)
    pred_sq = zero(work_type)
    @inbounds for idx in eachindex(y_true, y_pred)
        true_dev = (work_type(y_true[idx]) / mag_true - mean_true) / scale_true
        pred_dev = (work_type(y_pred[idx]) / mag_pred - mean_pred) / scale_pred
        cross_sum += true_dev * pred_dev
        true_sq += true_dev * true_dev
        pred_sq += pred_dev * pred_dev
    end
    return clamp(
        (cross_sum * cross_sum) / (true_sq * pred_sq), zero(work_type), one(work_type)
    )
end

function _ipc_capacity(y_true::AbstractVector, y_pred::AbstractVector)
    _require_matching_vectors(y_true, y_pred)
    _require_finite(y_true, "y_true")
    _require_finite(y_pred, "y_pred")
    work_type = float(promote_type(eltype(y_true), eltype(y_pred)))
    scale = maximum(val -> abs(work_type(val)), y_true)
    if iszero(scale)
        @warn "IPC capacity is 0 for an identically zero basis target."
        return zero(work_type)
    end
    scale = _binary_scale(scale)
    sse_scaled = zero(work_type)
    energy_scaled = zero(work_type)
    @inbounds for idx in eachindex(y_true, y_pred)
        true_scaled = work_type(y_true[idx]) / scale
        diff_scaled = _scaled_difference(work_type, y_true[idx], y_pred[idx], scale)
        sse_scaled += diff_scaled * diff_scaled
        energy_scaled += true_scaled * true_scaled
    end
    return one(work_type) - sse_scaled / energy_scaled
end

function _nmse(y_true::AbstractVector, y_pred::AbstractVector)
    _require_matching_vectors(y_true, y_pred)
    work_type = float(promote_type(eltype(y_true), eltype(y_pred)))
    if !all(isfinite, y_true) || !all(isfinite, y_pred)
        return work_type(NaN)
    end
    n_samples = length(y_true)
    if n_samples < 2
        @warn "NMSE is undefined for fewer than 2 samples."
        return work_type(NaN)
    end
    first_true = first(y_true)
    if all(==(first_true), y_true)
        @warn "NMSE: target variance is zero. NMSE is undefined for constant targets."
        return work_type(NaN)
    end
    # Deviations are taken from the first sample, so a large common offset cancels
    # before it can absorb the variation.
    scale = _binary_scale(maximum(val -> abs(work_type(val)), y_true))
    deviation(val) = _scaled_difference(work_type, val, first_true, scale)
    mean_dev = sum(deviation, y_true) / n_samples
    rel_scale = maximum(val -> abs(deviation(val) - mean_dev), y_true)
    if iszero(rel_scale)
        @warn "NMSE: target variance is zero. NMSE is undefined for constant targets."
        return work_type(NaN)
    end
    sse_scaled = zero(work_type)
    var_scaled = zero(work_type)
    @inbounds for idx in eachindex(y_true, y_pred)
        diff_scaled =
            _scaled_difference(work_type, y_true[idx], y_pred[idx], scale) / rel_scale
        dev_scaled = (deviation(y_true[idx]) - mean_dev) / rel_scale
        sse_scaled += diff_scaled * diff_scaled
        var_scaled += dev_scaled * dev_scaled
    end
    return (sse_scaled / n_samples) / (var_scaled / (n_samples - 1))
end

function _train_test_split(n_samples::Int, train_ratio::Real; min_test::Int = 1)
    isfinite(train_ratio) && 0 < train_ratio < 1 ||
        throw(ArgumentError("train_ratio must be in (0, 1), got $train_ratio"))
    split = floor(Int, n_samples * train_ratio)
    split >= 1 || throw(
        ArgumentError(
            "Training set is empty (n=$n_samples, train_ratio=$train_ratio). Provide more data."
        )
    )
    n_samples - split >= min_test || throw(
        ArgumentError(
            "Test set needs at least $min_test samples, got $(n_samples - split) " *
                "(n=$n_samples, train_ratio=$train_ratio). Reduce train_ratio or provide more data."
        )
    )
    return 1:split, (split + 1):n_samples
end

function _normalize(
        values::AbstractVector,
        target_lo::Real,
        target_hi::Real;
        input_bounds::Union{Nothing, Tuple{Real, Real}} = nothing,
    )
    source_lo, source_hi = if input_bounds === nothing
        extrema(values)
    else
        bounds_lo, bounds_hi = input_bounds
        isfinite(bounds_lo) && isfinite(bounds_hi) && bounds_lo <= bounds_hi || throw(
            ArgumentError(
                "input_bounds must be finite with lower <= upper, got $input_bounds"
            )
        )
        bounds_lo, bounds_hi
    end
    work_type = float(
        promote_type(
            eltype(values),
            typeof(target_lo),
            typeof(target_hi),
            typeof(source_lo),
            typeof(source_hi),
        )
    )
    target_lo_c = convert(work_type, target_lo)
    target_hi_c = convert(work_type, target_hi)
    source_lo_c = convert(work_type, source_lo)
    source_hi_c = convert(work_type, source_hi)
    if source_lo_c == source_hi_c
        return fill(target_lo_c, length(values))
    end
    scale = (target_hi_c - target_lo_c) / (source_hi_c - source_lo_c)
    return @. (work_type(values) - source_lo_c) * scale + target_lo_c
end

@doc raw"""
    nmse(y_true, y_pred)

Normalized Mean Squared Error: ``\text{mean}((y_\text{true} - y_\text{pred})^2) / \text{var}(y_\text{true})``.

Computed in scale-invariant floating-point arithmetic. Differences between
integers are taken exactly before converting to floating point, so small
residuals survive a large common offset. Returns `NaN` with a
warning when `y_true` is constant or has fewer than 2 samples, and `NaN`
without a warning when either input contains nonfinite values.
"""
function nmse(y_true::AbstractVector, y_pred::AbstractVector)
    return _nmse(y_true, y_pred)
end

@doc raw"""
    rnmse(y_true, y_pred)

Root Normalized Mean Squared Error: ``\sqrt{\text{nmse}(y_\text{true}, y_\text{pred})}``.

Returns `NaN` when [`nmse`](@ref) returns `NaN`, and `0` if numerical rounding
produces a negative value.
"""
function rnmse(y_true::AbstractVector, y_pred::AbstractVector)
    nmse_val = nmse(y_true, y_pred)
    isnan(nmse_val) && return nmse_val
    return nmse_val < 0 ? zero(nmse_val) : sqrt(nmse_val)
end

@doc raw"""
    mse(y_true, y_pred)

Mean Squared Error: ``\text{mean}((y_\text{true} - y_\text{pred})^2)``.

Accumulates squared residuals in floating-point arithmetic derived from the
input element types, scaled so that intermediate sums do not overflow. Residuals
between integers are taken exactly before converting to floating point. Throws
`DimensionMismatch` on unequal lengths and `ArgumentError` on empty vectors.
"""
function mse(y_true::AbstractVector, y_pred::AbstractVector)
    _require_matching_vectors(y_true, y_pred)
    work_type = float(promote_type(eltype(y_true), eltype(y_pred)))
    residual(idx) = _scaled_difference(
        work_type, y_true[idx], y_pred[idx], one(work_type)
    )
    largest = maximum(idx -> abs(residual(idx)), eachindex(y_true, y_pred))
    isfinite(largest) && !iszero(largest) || return largest
    scale = _binary_scale(largest)
    mean_scaled = sum(idx -> abs2(residual(idx) / scale), eachindex(y_true, y_pred)) /
        length(y_true)
    return mean_scaled * scale * scale
end
