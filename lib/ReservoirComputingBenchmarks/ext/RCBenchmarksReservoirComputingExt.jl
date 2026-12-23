module RCBenchmarksReservoirComputingExt

using Random: AbstractRNG, default_rng
using ReservoirComputing: collectstates
using ReservoirComputingBenchmarks: ReservoirComputingBenchmarks,
    memory_capacity, nonlinear_memory,
    nonlinear_transformation, sin_approximation,
    narma, ipc,
    kernel_rank, generalization_rank,
    nmse

@inline function _uniform_input(rng::AbstractRNG, n_steps::Integer, lo::Real, hi::Real)
    n_steps >= 2 || throw(ArgumentError("Signal length T must be >= 2, got $n_steps"))
    hi > lo || throw(ArgumentError("Require hi > lo, got lo=$lo, hi=$hi"))
    return rand(rng, n_steps) .* (hi - lo) .+ lo
end

@inline function _resolve_input(
        rng::AbstractRNG, n_steps::Integer, input::Union{Nothing, AbstractVector}
    )
    signal = input === nothing ? _uniform_input(rng, n_steps, -1.0, 1.0) : input
    length(signal) >= 2 ||
        throw(ArgumentError("input must have at least 2 samples, got $(length(signal))"))
    return signal
end

@inline function _collect_scalar_states(rc, signal::AbstractVector, ps, st::NamedTuple)
    data = reshape(signal, 1, length(signal))
    states, _ = collectstates(rc, data, ps, deepcopy(st))
    return states
end

function _collect_final_states(
        rc, ps, st::NamedTuple, streams::Function, n_streams::Integer
    )
    n_streams >= 1 || throw(ArgumentError("n_streams must be >= 1, got $n_streams"))
    first_states = _collect_scalar_states(rc, streams(1), ps, st)
    first_final = view(first_states, :, size(first_states, 2))
    n_features = length(first_final)
    final_states = Matrix{eltype(first_final)}(undef, n_features, n_streams)
    final_states[:, 1] .= first_final
    for stream_idx in 2:n_streams
        states = _collect_scalar_states(rc, streams(stream_idx), ps, st)
        final_state = view(states, :, size(states, 2))
        length(final_state) == n_features || throw(
            DimensionMismatch(
                "Final state size changed across runs ($(length(final_state)) vs $n_features)"
            )
        )
        final_states[:, stream_idx] .= final_state
    end
    return final_states
end

@doc raw"""
    memory_capacity(rc, ps, st::NamedTuple;
                    T=3000, rng=Random.default_rng(),
                    input=nothing, kwargs...)

Linear memory capacity of a reservoir computing model. Generates a uniform
``[-1, 1]`` input (unless `input` is supplied), drives `rc` via
[`collectstates`](@ref), and forwards remaining keywords (`max_delay`,
`train_ratio`, `reg`) to the array-based [`memory_capacity`](@ref).

The model must accept scalar inputs (shape `(1, T)`).

A generated input is `Float64`, and so are the results. To evaluate a `Float32`
model in `Float32`, pass both `input` and `reg` as `Float32`.
"""
function ReservoirComputingBenchmarks.memory_capacity(
        rc, ps, st::NamedTuple;
        T::Integer = 3000,
        rng::AbstractRNG = default_rng(),
        input::Union{Nothing, AbstractVector} = nothing,
        kwargs...,
    )
    signal = _resolve_input(rng, T, input)
    states = _collect_scalar_states(rc, signal, ps, st)
    return memory_capacity(signal, states; kwargs...)
end

@doc raw"""
    nonlinear_memory(rc, ps, st::NamedTuple;
                     T=3000, rng=Random.default_rng(),
                     input=nothing, kwargs...)

Nonlinear memory capacity of a reservoir computing model. Generates a uniform
``[-1, 1]`` input (unless `input` is supplied), drives `rc` via
[`collectstates`](@ref), and forwards remaining keywords (`f`, `max_delay`,
`train_ratio`, `reg`) to the array-based [`nonlinear_memory`](@ref).

The model must accept scalar inputs (shape `(1, T)`).

A generated input is `Float64`, and so are the results. To evaluate a `Float32`
model in `Float32`, pass both `input` and `reg` as `Float32`.
"""
function ReservoirComputingBenchmarks.nonlinear_memory(
        rc, ps, st::NamedTuple;
        T::Integer = 3000,
        rng::AbstractRNG = default_rng(),
        input::Union{Nothing, AbstractVector} = nothing,
        kwargs...,
    )
    signal = _resolve_input(rng, T, input)
    states = _collect_scalar_states(rc, signal, ps, st)
    return nonlinear_memory(signal, states; kwargs...)
end

@doc raw"""
    nonlinear_transformation(rc, ps, st::NamedTuple;
                             T=3000, rng=Random.default_rng(),
                             input=nothing, kwargs...)

Memoryless nonlinear transformation benchmark on a reservoir computing model.
Generates a uniform ``[-1, 1]`` input (unless `input` is supplied), drives `rc`
via [`collectstates`](@ref), and forwards remaining keywords (`f`,
`train_ratio`, `reg`, `metric`, `washout`) to the array-based
[`nonlinear_transformation`](@ref), whose readout includes a bias term.

The model must accept scalar inputs (shape `(1, T)`).

A generated input is `Float64`, and so are the results. To evaluate a `Float32`
model in `Float32`, pass both `input` and `reg` as `Float32`.
"""
function ReservoirComputingBenchmarks.nonlinear_transformation(
        rc, ps, st::NamedTuple;
        T::Integer = 3000,
        rng::AbstractRNG = default_rng(),
        input::Union{Nothing, AbstractVector} = nothing,
        kwargs...,
    )
    signal = _resolve_input(rng, T, input)
    states = _collect_scalar_states(rc, signal, ps, st)
    return nonlinear_transformation(signal, states; kwargs...)
end

@doc raw"""
    sin_approximation(rc, ps, st::NamedTuple;
                      T=3000, rng=Random.default_rng(), input=nothing,
                      freq=π, train_ratio=0.8, reg=1.0, metric=nmse, washout=0)

Sin-approximation benchmark on a reservoir computing model. Generates a
uniform ``[-1, 1]`` input (unless `input` is supplied), drives `rc` via
[`collectstates`](@ref), and delegates to the array-based
[`sin_approximation`](@ref), whose readout includes a bias term.

Use [`nonlinear_transformation`](@ref) directly for custom transformations.
The model must accept scalar inputs (shape `(1, T)`).

A generated input is `Float64`, and so are the results. To evaluate a `Float32`
model in `Float32`, pass both `input` and `reg` as `Float32`.
"""
function ReservoirComputingBenchmarks.sin_approximation(
        rc, ps, st::NamedTuple;
        T::Integer = 3000,
        rng::AbstractRNG = default_rng(),
        input::Union{Nothing, AbstractVector} = nothing,
        freq::Real = π,
        train_ratio::Real = 0.8,
        reg::Real = 1.0,
        metric = nmse,
        washout::Integer = 0,
    )
    signal = _resolve_input(rng, T, input)
    states = _collect_scalar_states(rc, signal, ps, st)
    return sin_approximation(
        signal,
        states;
        freq = freq,
        train_ratio = train_ratio,
        reg = reg,
        metric = metric,
        washout = washout,
    )
end

@doc raw"""
    narma(rc, ps, st::NamedTuple;
          T=3000, rng=Random.default_rng(),
          input=nothing, kwargs...)

Evaluate a reservoir computing model on the NARMA-N task. Generates a uniform
``[-1, 1]`` input (unless `input` is supplied), drives `rc` via
[`collectstates`](@ref), and forwards remaining keywords (`order`, `metric`,
`train_ratio`, `reg`, `washout`, `normalize`, `input_bounds`, and NARMA
coefficients) to the array-based [`narma`](@ref), whose readout includes a bias
term.

When `normalize=true` and `input_bounds=nothing`, input scaling is fit on the
training prefix only. Pass `input_bounds=(-1.0, 1.0)` for fixed scaling on the
generated uniform signal. The model must accept scalar inputs (shape `(1, T)`).

A generated input is `Float64`, and so are the results. To evaluate a `Float32`
model in `Float32`, pass both `input` and `reg` as `Float32`.
"""
function ReservoirComputingBenchmarks.narma(
        rc, ps, st::NamedTuple;
        T::Integer = 3000,
        rng::AbstractRNG = default_rng(),
        input::Union{Nothing, AbstractVector} = nothing,
        kwargs...,
    )
    signal = _resolve_input(rng, T, input)
    states = _collect_scalar_states(rc, signal, ps, st)
    return narma(signal, states; kwargs...)
end

@doc raw"""
    ipc(rc, ps, st::NamedTuple;
        T=3000, rng=Random.default_rng(),
        input=nothing, kwargs...)

Information Processing Capacity of a reservoir computing model. Generates a
uniform ``[-1, 1]`` input (unless `input` is supplied), drives `rc` via
[`collectstates`](@ref), and forwards remaining keywords (`max_delay`,
`max_degree`, `max_total_degree`, `cross_terms`, `train_ratio`, `reg`) to the
array-based [`ipc`](@ref).

The model must accept scalar inputs (shape `(1, T)`).

A generated input is `Float64`, and so are the results. To evaluate a `Float32`
model in `Float32`, pass both `input` and `reg` as `Float32`.
"""
function ReservoirComputingBenchmarks.ipc(
        rc, ps, st::NamedTuple;
        T::Integer = 3000,
        rng::AbstractRNG = default_rng(),
        input::Union{Nothing, AbstractVector} = nothing,
        kwargs...,
    )
    signal = _resolve_input(rng, T, input)
    states = _collect_scalar_states(rc, signal, ps, st)
    return ipc(signal, states; kwargs...)
end

@doc raw"""
    kernel_rank(rc, ps, st::NamedTuple;
                n_streams=500, stream_length=100,
                rng=Random.default_rng(), threshold=0.01)

Drive `rc` with `n_streams` independent uniform ``[-1, 1]`` input streams of
length `stream_length`, collect the final state of each run via
[`collectstates`](@ref), and return the numerical rank of the resulting matrix.

Each stream receives an independent `deepcopy(st)` snapshot, so mutable model
state does not leak across trials and the caller-owned `st` is left unchanged.
The model must accept scalar inputs (shape `(1, stream_length)`).

The generated streams are `Float64`, so a `Float32` model also runs in `Float64`.
"""
function ReservoirComputingBenchmarks.kernel_rank(
        rc, ps, st::NamedTuple;
        n_streams::Integer = 500,
        stream_length::Integer = 100,
        rng::AbstractRNG = default_rng(),
        threshold::Real = 0.01,
    )
    stream_length >= 2 ||
        throw(ArgumentError("stream_length must be >= 2, got $stream_length"))
    streams = _ -> _uniform_input(rng, stream_length, -1.0, 1.0)
    state_matrix = _collect_final_states(rc, ps, st, streams, n_streams)
    return kernel_rank(state_matrix; threshold = threshold)
end

@doc raw"""
    generalization_rank(rc, ps, st::NamedTuple;
                        n_streams=500, stream_length=100,
                        perturbation=0.01, base_input=nothing,
                        rng=Random.default_rng(), threshold=0.01)

Drive `rc` with `n_streams` slightly perturbed copies of a common base input
stream of length `stream_length`, collect the final state of each run via
[`collectstates`](@ref), and return the numerical rank of the resulting matrix.

The base stream is sampled uniformly in ``[-1, 1]`` unless supplied via
`base_input`; perturbations are i.i.d. Gaussian noise with standard deviation
`perturbation`. Each stream receives an independent `deepcopy(st)` snapshot, so
mutable model state does not leak across trials and the caller-owned `st` is
left unchanged. The model must accept scalar inputs (shape `(1, stream_length)`).

The perturbations are `Float64`, so a `Float32` model runs in `Float64` even with a
`Float32` `base_input`.
"""
function ReservoirComputingBenchmarks.generalization_rank(
        rc, ps, st::NamedTuple;
        n_streams::Integer = 500,
        stream_length::Integer = 100,
        perturbation::Real = 0.01,
        base_input::Union{Nothing, AbstractVector} = nothing,
        rng::AbstractRNG = default_rng(),
        threshold::Real = 0.01,
    )
    stream_length >= 2 ||
        throw(ArgumentError("stream_length must be >= 2, got $stream_length"))
    isfinite(perturbation) && perturbation >= 0 || throw(
        ArgumentError("perturbation must be finite and >= 0, got $perturbation")
    )
    base = base_input === nothing ?
        _uniform_input(rng, stream_length, -1.0, 1.0) : base_input
    length(base) == stream_length || throw(
        DimensionMismatch(
            "base_input length ($(length(base))) must equal stream_length ($stream_length)"
        )
    )
    all(isfinite, base) ||
        throw(ArgumentError("base_input must contain only finite values"))
    streams = _ -> base .+ perturbation .* randn(rng, stream_length)
    state_matrix = _collect_final_states(rc, ps, st, streams, n_streams)
    return generalization_rank(state_matrix; threshold = threshold)
end

end # module
