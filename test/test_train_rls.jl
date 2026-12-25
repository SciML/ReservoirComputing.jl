using Test
using Random
using LinearAlgebra
using Serialization
using SparseArrays
using ReservoirComputing
using LuxCore: setup

# Recursive least squares readout training (#305).

"""
Reference solution of the exponentially weighted least squares problem in the
`RecursiveLeastSquares` docstring, from its normal equations in `BigFloat`.
"""
function reference_rls(
        states::AbstractMatrix, targets::AbstractMatrix, forgetting_factor, reg;
        initial_weight = zeros(size(targets, 1), size(states, 1))
    )
    n_features, n_samples = size(states)
    λ = big(forgetting_factor)
    sample_weights = Diagonal([λ^(n_samples - t) for t in 1:n_samples])
    prior = λ^n_samples * big(reg)
    X, Y = big.(states), big.(targets)
    gram = X * sample_weights * X' + prior * I(n_features)
    cross = Y * sample_weights * X' + prior * big.(initial_weight)
    return Matrix((gram \ cross')')
end

function random_problem(
        rng::AbstractRNG, ::Type{T}, n_features::Integer, n_samples::Integer,
        n_outputs::Integer
    ) where {T}
    states = randn(rng, T, n_features, n_samples)
    targets = randn(rng, T, n_outputs, n_features) * states +
        T(0.1) * randn(rng, T, n_outputs, n_samples)
    return states, targets
end

nmse(output, target) =
    sum(abs2, output .- target) / sum(abs2, target .- sum(target) / length(target))

fit(objective, states, targets; kwargs...) =
    ReservoirComputing.__fit_readout(objective, states, targets; kwargs...)

"""Fit one sample at a time, which never uses the block update for several features."""
function fit_samplewise(objective, states, targets)
    initial_weight = zeros(eltype(states), size(targets, 1), size(states, 1))
    recursion = RecursiveLeastSquaresState(objective, initial_weight)
    for t in axes(states, 2)
        fit(recursion, states[:, t:t], targets[:, t:t])
    end
    return ReservoirComputing.__readout_weight(recursion)
end

relative_error(output, target) = norm(output - target) / norm(target)

@testset "RecursiveLeastSquares constructor" begin
    objective = RecursiveLeastSquares()
    @test objective.forgetting_factor === 1.0
    @test objective.reg === 1.0e-3

    objective = RecursiveLeastSquares(forgetting_factor = 0.99f0, reg = 1)
    @test objective.forgetting_factor === 0.99f0
    @test objective.reg === 1

    for forgetting_factor in (0.0, -0.5, 1.0 + eps(), Inf, NaN)
        @test_throws ArgumentError RecursiveLeastSquares(; forgetting_factor)
    end
    for reg in (0.0, -1.0, Inf, NaN)
        @test_throws ArgumentError RecursiveLeastSquares(; reg)
    end
    @test_throws MethodError RecursiveLeastSquares(0.99, 1.0e-3)
end

@testset "RecursiveLeastSquaresState constructor and show" begin
    objective = RecursiveLeastSquares(forgetting_factor = 0.99, reg = 4.0)
    recursion = RecursiveLeastSquaresState(objective, 3 => 2)
    @test recursion.factor == [2 * I(3); zeros(2, 3)]
    @test ReservoirComputing.__readout_weight(recursion) == zeros(2, 3)
    @test sprint(show, recursion) ==
        "RecursiveLeastSquaresState(3 => 2, forgetting_factor=0.99, reg=4.0)"

    initial_weight = Float32[1 2 3; 4 5 6]
    warm = RecursiveLeastSquaresState(objective, initial_weight)
    @test eltype(warm.factor) === Float64
    @test ReservoirComputing.__readout_weight(warm) == initial_weight

    single = RecursiveLeastSquares(forgetting_factor = 0.99f0, reg = 1.0f-3)
    @test eltype(RecursiveLeastSquaresState(single, 3 => 2).factor) === Float32
    @test eltype(RecursiveLeastSquaresState(single, initial_weight).factor) === Float32
    integers = RecursiveLeastSquares(forgetting_factor = 1, reg = 1)
    @test eltype(RecursiveLeastSquaresState(integers, 3 => 2).factor) === Float64

    @test_throws ArgumentError RecursiveLeastSquaresState(objective, [1.0 NaN])
    @test_throws MethodError RecursiveLeastSquaresState(objective, [1.0im 2.0])
end

@testset "RLS matches the weighted least squares definition" begin
    rng = MersenneTwister(42)
    for (n_features, n_samples, n_outputs) in ((1, 1, 1), (6, 3, 2), (8, 60, 1), (12, 150, 4)),
            forgetting_factor in (1.0, 0.99, 0.8), reg in (1.0e-6, 1.0e-2, 10.0)

        states, targets = random_problem(rng, Float64, n_features, n_samples, n_outputs)
        weights = fit(RecursiveLeastSquares(; forgetting_factor, reg), states, targets)
        @test size(weights) == (n_outputs, n_features)
        # with fewer samples than features a small `reg` makes the problem ill-conditioned
        rtol = n_samples < n_features ? 1.0e-8 : 1.0e-11
        @test weights ≈ reference_rls(states, targets, forgetting_factor, reg) rtol = rtol
    end
end

@testset "RLS with almost no memory fits the last sample" begin
    states, targets = random_problem(MersenneTwister(5), Float64, 6, 20, 2)
    for forgetting_factor in (nextfloat(0.0), 1.0e-300, 1.0e-20)
        weights = fit(RecursiveLeastSquares(; forgetting_factor), states, targets)
        @test weights * states[:, end] ≈ targets[:, end] rtol = 1.0e-6
    end
end

@testset "RLS without forgetting is ridge regression" begin
    rng = MersenneTwister(7)
    states, targets = random_problem(rng, Float64, 15, 200, 3)
    for reg in (1.0e-4, 1.0e-1)
        ridge = fit(RidgeRegression(reg), states, targets)
        @test fit(RecursiveLeastSquares(; reg), states, targets) ≈ ridge rtol = 1.0e-12
    end
end

@testset "RLS keeps a small reg as it is" begin
    # With fewer distinct samples than features, `reg` selects the smallest weights that fit
    # them. That fails if it is changed by a different amount for each feature.
    rng = MersenneTwister(9)
    states = exp10.(range(-2, 1; length = 6)) .* randn(rng, 6, 3)
    targets = randn(rng, 2, 3)
    objective = RecursiveLeastSquares(reg = 1.0e-18)
    for n_repeats in (1, 4) # fewer and more samples than features
        weights = fit(objective, repeat(states, 1, n_repeats), repeat(targets, 1, n_repeats))
        @test weights ≈ targets * pinv(states) rtol = 1.0e-5
    end
end

@testset "RLS works for every real element type" begin
    rng = MersenneTwister(11)
    states, targets = random_problem(rng, Float64, 5, 40, 2)
    for T in (Float16, Float32, Float64, BigFloat)
        objective = RecursiveLeastSquares(forgetting_factor = T(0.95), reg = T(0.01))
        weights = fit(objective, T.(states), T.(targets))
        reference = reference_rls(T.(states), T.(targets), T(0.95), T(0.01))
        @test eltype(weights) === T
        @test weights ≈ reference rtol = 200 * eps(T)
    end

    # default hyperparameters are Float64, as for RidgeRegression
    default = RecursiveLeastSquares()
    @test eltype(fit(default, Float32.(states), Float32.(targets))) === Float64
    @test eltype(fit(RecursiveLeastSquares(forgetting_factor = 1, reg = 1), [1 2; 3 5], [1 2])) ===
        Float64
end

@testset "RLS accepts any array type and does not modify the data" begin
    rng = MersenneTwister(13)
    states, targets = random_problem(rng, Float64, 5, 30, 2)
    states[abs.(states) .< 0.5] .= 0
    expected = fit(RecursiveLeastSquares(forgetting_factor = 0.9), states, targets)
    states_copy, targets_copy = copy(states), copy(targets)

    for wrapped in (
            view(states, :, :), view(hcat(states, states), 1:5, 1:30),
            permutedims(states)', sparse(states),
        )
        @test fit(RecursiveLeastSquares(forgetting_factor = 0.9), wrapped, targets) == expected
    end
    @test states == states_copy
    @test targets == targets_copy
end

@testset "RecursiveLeastSquaresState continues from earlier samples" begin
    rng = MersenneTwister(17)
    n_samples = 120
    states, targets = random_problem(rng, Float32, 9, n_samples, 3)
    objective = RecursiveLeastSquares(forgetting_factor = 0.98, reg = 1.0e-2)
    whole = fit(objective, states, targets)

    for chunks in (
            [t:t for t in 1:n_samples], [1:50, 51:51, 52:120], [1:n_samples],
        )
        recursion = RecursiveLeastSquaresState(objective, zeros(Float32, 3, 9))
        weights = map(chunk -> fit(recursion, states[:, chunk], targets[:, chunk]), chunks)
        @test last(weights) ≈ whole rtol = 1.0e-12
        for (chunk, weight) in zip(chunks, weights)
            seen = 1:last(chunk)
            @test weight ≈ fit(objective, states[:, seen], targets[:, seen]) rtol = 1.0e-9
        end
    end
end

@testset "RLS block and sample updates agree" begin
    rng = MersenneTwister(18)
    n_features = 12
    for T in (Float32, Float64), forgetting_factor in (1.0, 0.999, 0.9, 0.5),
            n_samples in (1, n_features - 1, n_features, n_features + 1, 45, 400)

        states, targets = random_problem(rng, T, n_features, n_samples, 2)
        # many more samples than one block may hold for the smaller forgetting factors
        objective = RecursiveLeastSquares(
            forgetting_factor = T(forgetting_factor), reg = T(1.0e-2)
        )
        whole = RecursiveLeastSquaresState(objective, n_features => 2)
        samplewise = RecursiveLeastSquaresState(objective, n_features => 2)
        fit(whole, states, targets)
        for t in 1:n_samples
            fit(samplewise, states[:, t:t], targets[:, t:t])
        end
        # the triangular factor is unique, so the whole state has to match
        @test whole.factor ≈ samplewise.factor rtol = 2.0e3 * eps(T)
        @test whole.feature_scale ≈ samplewise.feature_scale rtol = 2.0e3 * eps(T)
        @test all(>(0), diag(whole.factor))
        @test istril(whole.factor)
    end
end

@testset "RecursiveLeastSquaresState starts from the initial weights" begin
    rng = MersenneTwister(19)
    states, targets = random_problem(rng, Float64, 6, 20, 2)
    initial_weight = randn(rng, 2, 6)
    original = copy(initial_weight)
    for forgetting_factor in (1.0, 0.9), reg in (1.0e-2, 1.0e4)
        objective = RecursiveLeastSquares(; forgetting_factor, reg)
        recursion = RecursiveLeastSquaresState(objective, initial_weight)
        weights = fit(recursion, states, targets)
        @test weights ≈
            reference_rls(states, targets, forgetting_factor, reg; initial_weight) rtol = 1.0e-10
    end
    @test initial_weight == original

    # samples that the initial weights already explain leave them unchanged
    recursion = RecursiveLeastSquaresState(RecursiveLeastSquares(), initial_weight)
    @test fit(recursion, states, initial_weight * states) ≈ initial_weight rtol = 1.0e-10
end

@testset "RecursiveLeastSquaresState can be checkpointed and serialized" begin
    rng = MersenneTwister(23)
    states, targets = random_problem(rng, Float64, 5, 40, 2)
    recursion = RecursiveLeastSquaresState(
        RecursiveLeastSquares(forgetting_factor = 0.95), 5 => 2
    )
    returned = fit(recursion, states[:, 1:20], targets[:, 1:20])
    returned_copy = copy(returned)

    io = IOBuffer()
    serialize(io, recursion)
    seekstart(io)
    restored = deserialize(io)
    checkpoint = deepcopy(recursion)

    continued = fit(recursion, states[:, 21:40], targets[:, 21:40])
    @test returned == returned_copy
    @test fit(checkpoint, states[:, 21:40], targets[:, 21:40]) == continued
    @test fit(restored, states[:, 21:40], targets[:, 21:40]) == continued
end

@testset "RLS rejects invalid data without changing the state" begin
    states, targets = random_problem(MersenneTwister(29), Float64, 4, 10, 2)
    recursion = RecursiveLeastSquaresState(RecursiveLeastSquares(), 4 => 2)
    fit(recursion, states, targets)
    before = deepcopy(recursion)

    with_nan, with_inf = copy(states), copy(targets)
    with_nan[2, 7] = NaN
    with_inf[1, 9] = Inf

    for objective in (recursion, RecursiveLeastSquares())
        @test_throws ArgumentError fit(objective, with_nan, targets)
        @test_throws ArgumentError fit(objective, states, with_inf)
        @test_throws DimensionMismatch fit(objective, states, targets[:, 1:9])
        @test_throws ArgumentError fit(objective, states[:, 1:0], targets[:, 1:0])
        @test_throws ArgumentError fit(objective, states, targets; solver = QRFactorization())
        @test_throws ArgumentError fit(objective, states, targets; verbose = true)
    end
    @test_throws DimensionMismatch fit(recursion, states[1:3, :], targets)
    @test_throws DimensionMismatch fit(recursion, states, targets[1:1, :])
    @test_throws DimensionMismatch fit(recursion, vcat(states, states), targets)
    single = RecursiveLeastSquares(forgetting_factor = 0.9f0, reg = 1.0f-3)
    single_recursion = RecursiveLeastSquaresState(single, 4 => 2)
    too_large = copy(states)
    too_large[3, 10] = 1.0e300 # finite, but not in the `Float32` of the state
    @test_throws ArgumentError fit(single_recursion, too_large, targets)
    @test single_recursion.factor == RecursiveLeastSquaresState(single, 4 => 2).factor

    @test recursion.factor == before.factor
    @test recursion.feature_scale == before.feature_scale
    @test fit(recursion, states, targets; solver = nothing) ==
        fit(before, states, targets)

    message = try
        fit(recursion, states[1:3, :], targets)
    catch err
        sprint(showerror, err)
    end
    @test occursin("expects 4 features and 2 outputs", message)
    @test occursin("got 3 features and 2 outputs", message)
end

@testset "RLS stays accurate for ill-conditioned features ($T)" for T in (Float32, Float64)
    # Reservoir states are strongly correlated. The covariance form of RLS diverges here.
    rng = MersenneTwister(31)
    n_features, n_samples = 40, 4000
    singular_values = exp10.(range(0, T == Float32 ? -4 : -7; length = n_features))
    mixing = Matrix(qr(randn(rng, n_features, n_features)).Q) * Diagonal(singular_values)
    states = mixing * randn(rng, n_features, n_samples)
    targets = randn(rng, 1, n_features) * states .+ 1.0e-3 .* randn(rng, 1, n_samples)
    held_out = mixing * randn(rng, n_features, 200)

    for forgetting_factor in (1.0, 0.99)
        objective = RecursiveLeastSquares(
            forgetting_factor = T(forgetting_factor), reg = T(1.0e-6)
        )
        weights = fit(objective, T.(states), T.(targets))
        reference = reference_rls(
            T.(states), T.(targets), T(forgetting_factor), T(1.0e-6)
        )
        error = norm((weights - reference) * held_out) / norm(reference * held_out)
        @test error < 5.0e4 * eps(T)
    end
end

@testset "RLS survives features without information ($T)" for T in (Float32, Float64)
    # The memory is short, so `reg` is forgotten many times over within each test.
    rng = MersenneTwister(37)
    n_features, n_outputs = 6, 2
    true_weights = randn(rng, n_outputs, n_features)
    objective = RecursiveLeastSquares(forgetting_factor = T(0.8), reg = T(1.0e-2))
    learn!(recursion, states) = fit(recursion, T.(states), T.(true_weights * states))

    @testset "a feature that is always zero" begin
        states = randn(rng, n_features, 5000)
        states[3, :] .= 0
        initial_weight = zeros(T, n_outputs, n_features)
        initial_weight[:, 3] .= T(0.5)
        active = [1, 2, 4, 5, 6]
        for chunk_length in (1, 5000)
            recursion = RecursiveLeastSquaresState(objective, initial_weight)
            for chunk in Iterators.partition(1:5000, chunk_length)
                learn!(recursion, states[:, chunk])
            end
            weights = ReservoirComputing.__readout_weight(recursion)
            @test weights[:, active] ≈ true_weights[:, active] rtol = 1.0e3 * eps(T)
            @test weights[:, 3] ≈ [0.5, 0.5]
        end
    end

    @testset "a feature that falls silent" begin
        states = randn(rng, n_features, 5000)
        states[2, 500:end] .= 0
        # nothing contradicts the weight that was learned while the feature was active
        @test fit(objective, T.(states), T.(true_weights * states)) ≈ true_weights rtol =
            1.0e3 * eps(T)
        @test fit_samplewise(objective, T.(states), T.(true_weights * states)) ≈
            true_weights rtol = 1.0e3 * eps(T)
    end

    @testset "a long silence of all features" begin
        recursion = RecursiveLeastSquaresState(objective, n_features => n_outputs)
        before = learn!(recursion, randn(rng, n_features, 200))
        during = learn!(recursion, zeros(n_features, 5000))
        @test during ≈ before rtol = 1.0e3 * eps(T)
        for _ in 1:2000
            during = learn!(recursion, zeros(n_features, 1))
        end
        @test during ≈ before rtol = 1.0e4 * eps(T)
        @test all(!issubnormal, diag(recursion.factor))
        after = learn!(recursion, randn(rng, n_features, 200))
        @test after ≈ true_weights rtol = 1.0e3 * eps(T)
    end

    @testset "duplicate and saturated features" begin
        # Only rounding errors tell such features apart, so their weights are arbitrary, but
        # they must stay bounded and the predictions must stay correct.
        informative = randn(rng, n_features, 5200)
        saturated = repeat([1.0, -1.0], 3) .* ones(6, 5200)
        states = [
            informative; saturated; informative[1:1, :]; 100 .* informative[1:1, :];
            informative[2:2, :] .+ informative[3:3, :]
        ]
        states = states[randperm(rng, size(states, 1)), :]
        targets = true_weights * informative .+ 0.5 .+ 0.1 .* randn(rng, n_outputs, 5200)
        fitted, held_out = 1:5000, 5001:5200
        expected = fit(
            RecursiveLeastSquares(forgetting_factor = 0.95, reg = 1.0e-8),
            [informative; ones(1, 5200)][:, fitted], targets[:, fitted]
        ) * [informative; ones(1, 5200)][:, held_out]
        copies = RecursiveLeastSquares(forgetting_factor = T(0.95), reg = T(1.0e-8))
        for fit_function in (fit, fit_samplewise)
            weights = fit_function(copies, T.(states[:, fitted]), T.(targets[:, fitted]))
            @test maximum(abs, weights) < 1.0e4
            @test relative_error(weights * states[:, held_out], expected) < 1.0e4 * eps(T)
        end
    end

    @testset "very large and very small features" begin
        for scale in (sqrt(floatmax(T)), sqrt(floatmin(T))), fit_function in (fit, fit_samplewise)
            states = scale .* T.(randn(rng, n_features, 100))
            targets = T.(true_weights) * states
            tiny_reg = RecursiveLeastSquares(forgetting_factor = T(0.9), reg = floatmin(T))
            weights = fit_function(tiny_reg, states, targets)
            @test all(isfinite, weights)
            scale > 1 && @test weights ≈ true_weights rtol = 1.0e3 * eps(T)
        end
    end
end

rotation_allocations(args...) = @allocated ReservoirComputing.__rotate_sample!(args...)

@testset "RLS update is type stable and does not allocate" begin
    for T in (Float32, Float64)
        factor = Matrix{T}(I, 12, 10)
        scale = ones(T, 10)
        sample = ones(T, 12)
        rotation_allocations(factor, scale, sample, T(0.99))
        @test rotation_allocations(factor, scale, sample, T(0.99)) == 0
        @test_throws DimensionMismatch ReservoirComputing.__rotate_sample!(
            factor, scale, sample[1:11], T(0.99)
        )

        objective = RecursiveLeastSquares(forgetting_factor = T(0.99), reg = T(0.1))
        recursion = @inferred RecursiveLeastSquaresState(objective, 10 => 2)
        for n_samples in (5, 50)
            states, targets = random_problem(MersenneTwister(41), T, 10, n_samples, 2)
            @test (@inferred fit(recursion, states, targets)) isa Matrix{T}
            @test (@inferred fit(objective, states, targets)) isa Matrix{T}
        end
    end
end

@testset "train: RLS on every kind of model" begin
    rng = MersenneTwister(43)
    in_dims, out_dims, n_steps = 3, 2, 60
    train_data = randn(rng, Float32, in_dims, n_steps)
    target_data = randn(rng, Float32, out_dims, n_steps)
    objective = RecursiveLeastSquares(forgetting_factor = 0.98, reg = 1.0e-2)

    models = (
        "ESN" => ESN(in_dims, 12, out_dims),
        "ESN with modifiers" => ESN(
            in_dims, 12, out_dims; state_modifiers = (NLAT2, Extend(Collect()))
        ),
        "DeepESN" => DeepESN(in_dims, [8, 10], out_dims),
        "DelayESN" => InputDelayESN(in_dims, 12, out_dims; num_delays = 1),
        "HybridESN" => HybridESN(identity, in_dims, in_dims, 12, out_dims),
        "NGRC" => NGRC(
            in_dims, out_dims; num_delays = 1, features = (x -> x .^ 2,), ro_dims = 12
        ),
        "ReservoirChain" => ReservoirChain(
            StatefulLayer(ESNCell(in_dims => 12)), LinearReadout(12 => out_dims)
        ),
    )
    for (name, model) in models
        @testset "$name" begin
            ps, st = setup(MersenneTwister(1), model)
            (ps_whole, st_whole), states = train(
                model, train_data, target_data, ps, st; objective, return_states = true
            )
            output, _ = predict(model, train_data, ps_whole, st)
            expected = fit(objective, states, target_data) * states
            @test output ≈ expected rtol = 1.0e-5

            recursion = RecursiveLeastSquaresState(objective, size(states, 1) => out_dims)
            ps_online, st_online = ps, st
            for chunk in (1:10, 11:11, 12:n_steps)
                ps_online, st_online = train(
                    model, train_data[:, chunk], target_data[:, chunk], ps_online, st_online;
                    objective = recursion
                )
            end
            next_input = randn(MersenneTwister(2), Float32, in_dims, 5)
            @test first(predict(model, next_input, ps_online, st_online)) ≈
                first(predict(model, next_input, ps_whole, st_whole)) rtol = 1.0e-5
        end
    end
end

@testset "train: RLS on a Conceptor" begin
    rng = MersenneTwister(45)
    train_data = randn(rng, Float32, 1, 40)
    target_data = randn(rng, Float32, 1, 40)
    model = Conceptor(ESN(1, 10, 1))
    ps, st = setup(rng, model)
    objective = RecursiveLeastSquares(forgetting_factor = 0.98)
    ps_whole, _ = train(model, train_data, target_data, ps, st; objective)

    recursion = RecursiveLeastSquaresState(objective, 10 => 1)
    for chunk in (1:15, 16:40)
        ps, st = train(
            model, train_data[:, chunk], target_data[:, chunk], ps, st; objective = recursion
        )
    end
    @test ps.model.readout.weight ≈ ps_whole.model.readout.weight rtol = 1.0e-8
end

@testset "train: RLS keywords and errors" begin
    rng = MersenneTwister(47)
    train_data = randn(rng, Float32, 2, 40)
    target_data = randn(rng, Float32, 1, 40)
    model = ESN(2, 10, 1)
    ps, st = setup(rng, model)
    objective = RecursiveLeastSquares(forgetting_factor = 0.95)

    ((ps_trained, _), states) = train(
        model, train_data, target_data, ps, st; objective, washout = 7, return_states = true
    )
    @test size(states) == (10, 33)
    @test ps_trained.readout.weight == fit(objective, states, target_data[:, 8:end])

    @test_throws ArgumentError train(
        model, train_data, target_data, ps, st; objective, solver = QRSolver()
    )
    @test_throws DimensionMismatch train(
        model, train_data, target_data, ps, st;
        objective = RecursiveLeastSquaresState(objective, 9 => 1)
    )
    svm_model = ReservoirComputer(StatefulLayer(ESNCell(2 => 10)), SVMReadout(10 => 1))
    svm_ps, svm_st = setup(rng, svm_model)
    @test_throws ArgumentError train(svm_model, train_data, target_data, svm_ps, svm_st; objective)
end

@testset "RLS tracks a changing system ($T)" for T in (Float32, Float64)
    # The task of the original paper: a NARMA-10 system whose parameters jump.
    rng = MersenneTwister(53)
    n_steps, jump = 4000, 2000
    input = rand(rng, n_steps) ./ 2
    output = zeros(n_steps)
    for t in 10:(n_steps - 1)
        a, b, c, d = t < jump ? (0.3, 0.05, 1.5, 0.1) : (0.2, 0.07, 1.0, 0.14)
        output[t + 1] = tanh(
            a * output[t] + b * output[t] * sum(view(output, (t - 9):t)) +
                c * input[t - 9] * input[t] + d
        )
    end
    train_data = T.(reshape(input[1:(end - 1)], 1, :))
    target_data = T.(reshape(output[2:end], 1, :))

    model = ESN(
        1, 100, 1; init_reservoir = rand_sparse(; radius = T(0.8), sparsity = T(0.1)),
        init_input = scaled_rand(; scaling = T(0.1)), state_modifiers = ExtendedSquare
    )
    ps, st = setup(MersenneTwister(1), model)
    objective = RecursiveLeastSquares(forgetting_factor = T(0.995), reg = T(1.0e-4))
    n_features = size(first(collectstates(model, train_data[:, 1:1], ps, st)), 1)
    recursion = RecursiveLeastSquaresState(objective, n_features => 1)

    # predict each chunk before training on it, as in online use
    chunk_errors = Float64[]
    for chunk in Iterators.partition(1:(n_steps - 1), 100)
        inputs, targets = train_data[:, chunk], target_data[:, chunk]
        prediction, _ = predict(model, inputs, ps, st)
        push!(chunk_errors, nmse(prediction, targets))
        ps, st = train(model, inputs, targets, ps, st; objective = recursion)
        @test eltype(ps.readout.weight) === T
    end
    @test all(<(0.1), chunk_errors[17:20])
    @test chunk_errors[21] > 5 * chunk_errors[20]
    @test all(<(0.1), chunk_errors[37:39])
end

"""
Train online on a system whose targets are scaled by -2 at `jump`. Return the prediction
error of the last 1000 samples before the jump and of the last 1000 samples overall.
"""
function errors_around_jump(::Type{T}, states, targets, jump, chunk_length) where {T}
    n_samples = size(states, 2)
    states = T.(states)
    targets = T.(hcat(targets[:, 1:jump], -2 .* targets[:, (jump + 1):end]))
    objective = RecursiveLeastSquares(forgetting_factor = T(0.99), reg = T(1.0e-4))
    recursion = RecursiveLeastSquaresState(objective, size(states, 1) => size(targets, 1))
    predictions = zero(targets)
    weights = zeros(T, size(targets, 1), size(states, 1))
    for chunk in Iterators.partition(1:n_samples, chunk_length)
        # predict each chunk before training on it, as in online use
        predictions[:, chunk] = weights * states[:, chunk]
        weights = fit(recursion, states[:, chunk], targets[:, chunk])
    end
    return map(((jump - 999):jump, (n_samples - 999):n_samples)) do samples
        relative_error(predictions[:, samples], targets[:, samples])
    end
end

@testset "RLS forgets the old system completely ($T)" for T in (Float32, Float64)
    # Some of these features depend on each other almost exactly, so the memory of the old
    # system hides in combinations of them that the new samples barely touch.
    rng = MersenneTwister(59)
    n_samples, jump = 12000, 6000
    informative = randn(rng, 6, n_samples)
    copies = [informative; informative[1:3, :]; ones(2, n_samples)]

    signal = [sin(0.05 * t) + 0.5 * sin(0.013 * t) for t in 1:(n_samples + 1)]
    model = ESN(
        1, 40, 2; init_reservoir = rand_sparse(; radius = 1.2, sparsity = 0.1),
        use_bias = true, init_bias = (rng, dims...) -> 2 .* rand(rng, Float32, dims...) .- 1
    )
    ps, st = setup(rng, model)
    reservoir_states, _ = collectstates(model, Float32.(signal[1:n_samples]'), ps, st)

    for (states, targets) in (
                (copies, randn(rng, 2, 6) * informative),
                (reservoir_states, [signal[2:end]'; signal[1:n_samples]' .^ 2]),
            ), chunk_length in (1, 50)
        before, after = errors_around_jump(T, states, targets, jump, chunk_length)
        @test before < 1.0e-2
        @test after < 5 * before
    end
end
