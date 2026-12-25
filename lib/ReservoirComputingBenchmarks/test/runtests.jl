using ReservoirComputingBenchmarks
using Test
using LinearAlgebra
using Random
using Statistics
using ReservoirComputing

@testset "ReservoirComputingBenchmarks" begin
    rng = Random.MersenneTwister(42)

    @testset "Memory Capacity" begin
        T = 2000
        n_features = 50
        input = rand(rng, T) .* 2 .- 1

        states = zeros(n_features, T)
        for t in 2:T
            states[1, t] = input[t - 1]
            for i in 2:n_features
                states[i, t] = states[i - 1, t - 1]
            end
        end

        result = memory_capacity(input, states; max_delay = 20, reg = 1.0e-6)
        @test haskey(result, :total)
        @test haskey(result, :delays)
        @test length(result.delays) == 20
        @test all(d -> 0 <= d <= 1.001, result.delays)
        @test result.delays[1] > 0.99
        @test result.delays[5] > 0.99
        @test result.total > 19

        # Constant states warn and return 0 capacity
        constant_states = ones(4, 100)
        constant_input = rand(Random.MersenneTwister(3), 100) .* 2 .- 1
        res_const = @test_logs (:warn, r"constant") match_mode = :any memory_capacity(
            constant_input, constant_states; max_delay = 2, reg = 1.0
        )
        @test res_const.total == 0.0
        @test all(iszero, res_const.delays)

        # Reject < 3 held-out samples and NaN confined to test tail
        @test_throws ArgumentError memory_capacity(
            constant_input[1:10], randn(rng, 2, 10); max_delay = 2, train_ratio = 0.8
        )
        @test_throws ArgumentError memory_capacity(
            constant_input[1:12], randn(rng, 2, 12); max_delay = 2, train_ratio = 0.8
        )
        nan_states = randn(rng, 4, 100)
        nan_states[1, end] = NaN
        @test_throws ArgumentError memory_capacity(
            constant_input, nan_states; max_delay = 2, reg = 1.0e-3
        )
    end

    @testset "NARMA Target Generation" begin
        # Exact recurrence oracles with distinct lagged inputs
        u2 = [0.25, 0.5, 0.0, 0.25, 0.5]
        y2_oracle = generate_narma(u2; order = 2, normalize = false)
        @test y2_oracle ≈ [0.0, 0.0, 0.175, 0.17, 0.189275] atol = 1.0e-12

        u10 = [i == 1 ? 0.2 : (i == 10 ? 0.5 : (i == 2 ? 0.4 : 0.1)) for i in 1:12]
        y10_oracle = generate_narma(u10; order = 10, normalize = false)
        @test all(iszero, y10_oracle[1:10])
        @test y10_oracle[11] ≈ 0.25 atol = 1.0e-12
        @test y10_oracle[12] ≈ 0.238125 atol = 1.0e-12

        u30 = zeros(32)
        u30[1] = 0.2
        u30[2] = 0.4
        u30[30] = 0.5
        u30[31] = 0.25
        y30_oracle = generate_narma(u30; order = 30, normalize = false)
        @test all(iszero, y30_oracle[1:30])
        @test y30_oracle[31] ≈ 0.151 atol = 1.0e-12
        @test y30_oracle[32] ≈ 0.18211204 atol = 1.0e-12

        # Float32 input keeps Float32 with preset coefficients
        u32 = rand(Random.MersenneTwister(11), Float32, 100)
        y32 = generate_narma(u32; order = 10)
        @test eltype(y32) === Float32
        @test all(isfinite, y32)

        # Fixed input_bounds
        y_bounded = generate_narma(
            u10; order = 10, normalize = true, input_bounds = (0.0, 1.0)
        )
        @test y_bounded ≈ generate_narma(u10 .* 0.5; order = 10, normalize = false)
        @test_throws ArgumentError generate_narma(
            u10; order = 10, normalize = true, input_bounds = (1.0, 0.0)
        )

        # Custom coefficients & validation
        @test_throws ArgumentError generate_narma(u10; order = 5)
        y5 = generate_narma(
            u10; order = 5, alpha = 0.3, beta = 0.05, gamma = 1.5, delta = 0.1,
            normalize = false,
        )
        @test length(y5) == length(u10)
        @test_throws ArgumentError generate_narma(u10; order = 1)
        @test_throws ArgumentError generate_narma([0.1, NaN, 0.2]; order = 2)
        @test_throws ArgumentError generate_narma(u10; order = 2, alpha = NaN)
        @test_throws ArgumentError generate_narma(u10; order = 2, gamma = Inf)
    end

    @testset "NARMA Evaluation and Leakage Invariance" begin
        T = 1000
        n_features = 100
        input = rand(rng, T)
        states = randn(rng, n_features, T)

        result = narma(input, states; order = 10, metric = nmse, reg = 1.0)
        @test isfinite(result.score)
        @test result.score >= 0
        @test length(result.target) == T

        @test isfinite(narma(input, states; order = 10, metric = rnmse, reg = 1.0).score)
        @test isfinite(narma(input, states; order = 10, metric = mse, reg = 1.0).score)

        custom_metric(y_true, y_pred) = mean(abs.(y_true .- y_pred))
        @test isfinite(
            narma(input, states; order = 10, metric = custom_metric, reg = 1.0).score
        )

        # Changing only the final held-out input must not alter training labels
        # or the held-out score under default normalize=true
        rng_leak = Random.MersenneTwister(99)
        u_base = rand(rng_leak, 100) .* 0.5
        u_base[end] = 0.25
        u_tail = copy(u_base)
        u_tail[end] = 10.0
        s_leak = randn(rng_leak, 5, 100)

        r_base = narma(
            u_base, s_leak; order = 2, washout = 2, train_ratio = 0.8,
            reg = 1.0e-3, metric = mse,
        )
        r_tail = narma(
            u_tail, s_leak; order = 2, washout = 2, train_ratio = 0.8,
            reg = 1.0e-3, metric = mse,
        )
        train_end = 2 + floor(Int, 98 * 0.8)
        @test r_base.target[1:train_end] == r_tail.target[1:train_end]
        @test r_base.score == r_tail.score
    end

    @testset "Readout bias" begin
        rng_bias = Random.MersenneTwister(31)
        u = rand(rng_bias, 400)
        states = randn(rng_bias, 5, 400)
        for (benchmark, washout) in (
                (narma, 10),
                (sin_approximation, 0),
                ((args...; kw...) -> nonlinear_transformation(args...; f = abs2, kw...), 0),
            )
            target = benchmark(u, states).target

            # A feature that differs from the target only by an offset fits it exactly
            shifted = permutedims(target .- 5)
            @test benchmark(u, shifted; reg = 0.0).score < 1.0e-20

            # Offsets in the states change nothing, whatever the penalty
            for reg in (0.0, 1.0, 1.0e3)
                @test benchmark(u, states .+ 10; reg = reg).score ≈
                    benchmark(u, states; reg = reg).score
            end

            # Without information, or with an overwhelming penalty, the readout predicts
            # the training mean
            n_train = floor(Int, (400 - washout) * 0.8)
            train = washout .+ (1:n_train)
            held_out = target[(last(train) + 1):end]
            baseline = nmse(held_out, fill(mean(target[train]), length(held_out)))
            @test benchmark(u, fill(0.1, 4, 400)).score ≈ baseline
            @test benchmark(u, states; reg = 1.0e12).score ≈ baseline rtol = 1.0e-6
        end

        # A plain reservoir beats the mean on NARMA-10
        model = ESN(1, 50, 1)
        ps, st = setup(Random.MersenneTwister(32), model)
        score = narma(
            model, ps, st; T = 1000, reg = 1.0e-4, rng = Random.MersenneTwister(33)
        ).score
        @test score < 1
    end

    @testset "IPC Analytic Controls" begin
        rng_ipc = Random.MersenneTwister(7)
        n_steps = 200
        input = rand(rng_ipc, n_steps) .* 2 .- 1

        # Exact delay-1 feature: basis [(1, 1)] scores ≈ 1, orthogonal terms ≈ 0
        delay_states = zeros(1, n_steps)
        delay_states[1, 2:end] .= input[1:(end - 1)]
        res_exact = ipc(
            input, delay_states; max_delay = 3, max_degree = 2,
            cross_terms = false, train_ratio = 0.5, reg = 0.0,
        )
        by_terms = Dict(entry.terms => entry.capacity for entry in res_exact.basis_capacities)
        @test res_exact.theoretical_max == 1
        @test by_terms[[(1, 1)]] ≈ 1.0 atol = 1.0e-12
        @test abs(by_terms[[(1, 2)]]) < 0.2
        @test abs(by_terms[[(2, 1)]]) < 0.2
        @test res_exact.total ≈ res_exact.linear + res_exact.nonlinear atol = 1.0e-12

        # Sign-reversed held-out feature: 1 - SSE/SS_target = 1 - 4 = -3.0
        n_flip = 120
        u_flip = rand(rng_ipc, n_flip) .* 2 .- 1
        valid = 2:n_flip
        split = floor(Int, length(valid) * 0.5)
        train_end = valid[split]
        flip_states = zeros(1, n_flip)
        for t in 2:train_end
            flip_states[1, t] = u_flip[t - 1]
        end
        for t in (train_end + 1):n_flip
            flip_states[1, t] = -u_flip[t - 1]
        end
        res_flip = ipc(
            u_flip, flip_states; max_delay = 1, max_degree = 1,
            cross_terms = false, train_ratio = 0.5, reg = 0.0,
        )
        @test res_flip.basis_capacities[1].terms == [(1, 1)]
        @test res_flip.basis_capacities[1].capacity ≈ -3.0 atol = 1.0e-12
        @test res_flip.linear ≈ -3.0 atol = 1.0e-12
        @test res_flip.total ≈ -3.0 atol = 1.0e-12

        # Reject < 3 held-out samples and NaN in test tail
        @test_throws ArgumentError ipc(
            u_flip[1:10], flip_states[:, 1:10]; max_delay = 1, max_degree = 1,
            train_ratio = 0.8, reg = 1.0e-3,
        )
        nan_flip = copy(flip_states)
        nan_flip[1, end] = NaN
        @test_throws ArgumentError ipc(
            u_flip, nan_flip; max_delay = 1, max_degree = 1, reg = 1.0e-3
        )
        @test_throws ArgumentError ipc(
            u_flip, flip_states; max_delay = 2, max_degree = 2, max_total_degree = 0
        )

        # Cross terms enlarge the basis
        res_cross = ipc(
            input, delay_states; max_delay = 3, max_degree = 2,
            cross_terms = true, train_ratio = 0.5, reg = 1.0e-3,
        )
        @test length(res_cross.basis_capacities) > length(res_exact.basis_capacities)
    end

    @testset "Nonlinear Transformation and Sin Approximation" begin
        T = 800
        n_features = 40
        input = rand(rng, T) .* 2 .- 1
        states = zeros(n_features, T)
        for t in 1:T
            states[1, t] = input[t]
            states[2, t] = input[t]^2
            states[3, t] = sin(π * input[t])
            for i in 4:n_features
                states[i, t] = tanh(0.7 * input[t] + 0.1 * (i - 3))
            end
        end

        r = nonlinear_transformation(input, states; f = x -> sin(π * x), reg = 1.0e-6)
        @test r.score < 1.0e-3
        @test length(r.target) == T

        r_sq = nonlinear_transformation(input, states; f = x -> x^2, reg = 1.0e-6)
        @test r_sq.score < 1.0e-3

        r_sin = sin_approximation(input, states; freq = π, reg = 1.0e-6)
        @test r_sin.score < 1.0e-3
        @test r_sin.target ≈ sin.(π .* input)

        r_sin1 = sin_approximation(input, states; freq = 1.0)
        @test r_sin1.target ≈ sin.(input)
        @test isfinite(r_sin1.score)

        # Reject f=... override through sin_approximation
        @test_throws MethodError sin_approximation(input, states; f = identity)

        # Higher-precision f output preserves precision
        input32 = rand(Random.MersenneTwister(5), Float32, 80)
        states32 = randn(Random.MersenneTwister(6), Float32, 4, 80)
        r_wide = nonlinear_transformation(
            input32, states32; f = x -> Float64(x)^2, reg = 1.0f-3
        )
        @test eltype(r_wide.target) === Float64

        @test_throws DimensionMismatch nonlinear_transformation(
            input, randn(rng, n_features, T - 1)
        )
        @test_throws ArgumentError nonlinear_transformation(input, states; washout = T)
        @test_throws ArgumentError nonlinear_transformation(input, states; washout = -1)
    end

    @testset "Nonlinear Memory" begin
        T = 1000
        n_features = 25
        input = rand(rng, T) .* 2 .- 1
        states = zeros(n_features, T)
        for t in 2:T
            states[1, t] = input[t - 1]
            for i in 2:n_features
                states[i, t] = states[i - 1, t - 1]
            end
        end

        r_lin = nonlinear_memory(input, states; f = identity, max_delay = 10, reg = 1.0e-6)
        @test r_lin.delays[1] > 0.99
        @test r_lin.total > 9

        r_sq = nonlinear_memory(input, states; f = x -> x^2, max_delay = 10, reg = 1.0e-6)
        @test length(r_sq.delays) == 10
        @test all(d -> 0 <= d <= 1.001, r_sq.delays)

        # Higher-precision f output preserves precision
        input32 = rand(Random.MersenneTwister(12), Float32, 80)
        states32 = randn(Random.MersenneTwister(13), Float32, 4, 80)
        r_wide = nonlinear_memory(
            input32, states32; f = x -> Float64(x)^2, max_delay = 2, reg = 1.0f-3
        )
        @test eltype(r_wide.delays) === Float64

        # Reject < 3 held-out samples and NaN in test tail
        @test_throws ArgumentError nonlinear_memory(
            input[1:12], states[:, 1:12]; max_delay = 2, train_ratio = 0.8
        )
        nan_states = copy(states)
        nan_states[1, end] = NaN
        @test_throws ArgumentError nonlinear_memory(
            input, nan_states; max_delay = 2, reg = 1.0e-3
        )
        @test_throws ArgumentError nonlinear_memory(input, states; max_delay = 0)
        @test_throws ArgumentError nonlinear_memory(input, states; max_delay = T)
        @test_throws DimensionMismatch nonlinear_memory(rand(50), randn(rng, 10, 100))
    end

    @testset "Ridge solver conditioning" begin
        ridge = ReservoirComputingBenchmarks._ridge_regression
        rng_ridge = Random.MersenneTwister(1)

        # Two features that nearly coincide during training (condition number near 1e7)
        # but not afterwards. The target is the first feature, so the fit is exact.
        u = randn(rng_ridge, 20)
        noise, other, third = (randn(rng_ridge, 20) for _ in 1:3)
        near_copy = [t <= 10 ? u[t] + 1.0e-7 * noise[t] : other[t] for t in 1:20]
        ill_conditioned = permutedims([u near_copy third])
        result = nonlinear_transformation(
            u, ill_conditioned; f = identity, reg = 0.0, train_ratio = 0.5, metric = mse
        )
        @test result.score < 1.0e-12

        # Exact duplicates with reg = 0 share the weight equally (minimum norm). Tall
        # designs have enough rounding noise to look full rank under a naive cutoff.
        for n_samples in (10, 1000, 10_000), scale in (1.0e-3, 1.0, 1.0e3)
            feature = scale .* randn(rng_ridge, n_samples)
            target = 3 .* feature .+ randn(rng_ridge, n_samples)
            expected = dot(feature, target) / dot(feature, feature)
            @test ridge([feature feature], target; reg = 0.0) ≈ fill(expected / 2, 2)
        end

        # More features than samples, and features that never activate
        wide = randn(rng_ridge, 5, 12)
        wide_target = randn(rng_ridge, 5)
        @test ridge(wide, wide_target; reg = 0.0) ≈ pinv(wide) * wide_target
        @test ridge(zeros(10, 3), randn(rng_ridge, 10); reg = 0.0) == zeros(3)

        # Regularized weights match the closed form, also in extended precision
        design = randn(rng_ridge, 80, 6)
        target = randn(rng_ridge, 80)
        closed_form = (design'design + 0.3 * I) \ (design'target)
        @test ridge(design, target; reg = 0.3) ≈ closed_form
        big_weights = ridge(big.(design), big.(target); reg = big(0.3))
        @test eltype(big_weights) === BigFloat
        @test big_weights ≈ closed_form

        # A Float32 penalty must survive large duplicate features
        alternating = Float32[isodd(t) ? 1 : -1 for t in 1:1281]
        delayed = vcat(0.0f0, alternating[1:(end - 1)])
        for amplitude in (1.0f0, 4096.0f0)
            duplicated = amplitude .* permutedims([delayed delayed])
            result = memory_capacity(alternating, duplicated; max_delay = 1, reg = 1.0f0)
            @test result.total isa Float32
            @test result.total ≈ 1.0f0
        end

        # Float16 keeps its element type and does not drop informative features
        signal = 2 .* rand(rng_ridge, 600) .- 1
        delay_line = zeros(10, 600)
        for delay in 1:10
            delay_line[delay, (delay + 1):end] = 0.8^delay .* signal[1:(end - delay)]
        end
        full = memory_capacity(signal, delay_line; max_delay = 10, reg = 0.1)
        half = memory_capacity(
            Float16.(signal), Float16.(delay_line); max_delay = 10, reg = Float16(0.1)
        )
        @test eltype(half.delays) === Float16
        @test half.total ≈ full.total rtol = 0.02

        # A reservoir stuck in one state has no memory. The lengths leave remainders in
        # vectorized matrix products, whose rows can then differ in the last bit.
        for benchmark in (memory_capacity, nonlinear_memory), n_steps in (100, 103, 600)
            stuck = repeat(rand(rng_ridge, 7), 1, n_steps)
            for reg in (0.0, 1.0e-6, 1.0)
                result = @test_logs (:warn, r"constant") match_mode = :any benchmark(
                    signal[1:n_steps], stuck; max_delay = 2, reg = reg
                )
                @test result.total == 0
            end
        end
    end

    @testset "Metric precision and overflow" begin
        # Unix nanosecond ticks: every residual and the sample variance are exactly 1
        ticks = Int64(1_700_000_000_000_000_000) .+ (0:2)
        for metric in (mse, nmse, rnmse)
            @test metric(ticks, ticks .+ 1) == 1
        end
        @test nmse(1.0e15 .+ (0:2), 1.0e15 .+ (1:3)) ≈ 1

        # Differences that do not fit the input type, and mixed signedness
        @test mse(Int8[127], Int8[-128]) == 255^2
        @test mse([-1], UInt64[1]) == 4
        @test mse([typemax(UInt128)], [typemax(UInt128) - 2]) == 4
        @test mse(big.([1, 2]), big.([3, 4])) == 4
        @test mse([true, false], [false, false]) == 0.5

        # Finite results must not overflow on the way
        @test mse([1.0e154, 1.0e154], [0.0, 0.0]) ≈ Float64(big(1.0e154)^2)
        @test ReservoirComputingBenchmarks._ipc_capacity(
            [1.0e308, -1.0e308], [-1.0e308, 1.0e308]
        ) ≈ -3.0

        @test mse([1.0], [1.0]) == 0
        @test isnan(mse([NaN, 1.0], [0.0, 1.0]))
        @test mse([Inf, 1.0], [0.0, 1.0]) == Inf
    end

    @testset "Custom metrics cannot modify results" begin
        u = randn(Random.MersenneTwister(2), 40)
        u_original = copy(u)
        states = randn(Random.MersenneTwister(3), 3, 40)
        function overwriting_metric(y_true, y_pred)
            fill!(y_true, 999.0)
            return 0.0
        end
        for benchmark in (nonlinear_transformation, sin_approximation, narma)
            clean = benchmark(u, states; metric = mse).target
            @test benchmark(u, states; metric = overwriting_metric).target == clean
            @test u == u_original
        end
    end

    @testset "Integer inputs and floating working type" begin
        n_steps = 40
        int_input = [mod(i, 5) - 2 for i in 1:n_steps]
        int_states = reshape(vcat(0, int_input[1:(end - 1)]), 1, n_steps)

        mc_zero = memory_capacity(int_input, int_states; max_delay = 1, reg = 0)
        @test mc_zero.delays[1] ≈ 1.0 atol = 1.0e-12
        mc_one = memory_capacity(int_input, int_states; max_delay = 1, reg = 1)
        @test mc_one.delays[1] ≈ 1.0 atol = 1.0e-12

        nm_res = nonlinear_memory(
            int_input, int_states; f = x -> x / 2, max_delay = 1, reg = 0
        )
        @test nm_res.delays[1] ≈ 1.0 atol = 1.0e-12

        ipc_res = ipc(
            int_input, int_states; max_delay = 1, max_degree = 1,
            cross_terms = false, reg = 0,
        )
        @test ipc_res.basis_capacities[1].capacity ≈ 1.0 atol = 1.0e-12

        nt_res = nonlinear_transformation(
            int_input, int_states; f = x -> x / 2, reg = 1
        )
        @test nt_res.target ≈ int_input ./ 2
        @test isfinite(nt_res.score)

        sin_res = sin_approximation(int_input, int_states; freq = 1.0, reg = 1)
        @test sin_res.target ≈ sin.(int_input)
        @test isfinite(sin_res.score)
    end

    @testset "Kernel / Generalization Rank (array form)" begin
        M_full = randn(rng, 30, 50)
        @test kernel_rank(M_full) == 30
        @test generalization_rank(M_full) == 30

        v = randn(rng, 30)
        M_rank1 = v * randn(rng, 50)'
        @test kernel_rank(M_rank1) == 1
        @test generalization_rank(M_rank1) == 1

        @test kernel_rank(zeros(30, 50)) == 0
        @test generalization_rank(zeros(30, 50)) == 0

        M_mixed = randn(rng, 5, 5)
        @test kernel_rank(M_mixed; threshold = 1.0e-12) >=
            kernel_rank(M_mixed; threshold = 0.5)

        # A singular value exactly on the threshold does not count
        @test kernel_rank([1.0 0.0; 0.0 0.5]; threshold = 0.5) == 1
        @test kernel_rank([1.0 0.0; 0.0 0.5]; threshold = 0.49) == 2
        @test kernel_rank(zeros(0, 5)) == 0

        @test_throws ArgumentError kernel_rank(M_full; threshold = 0.0)
        @test_throws ArgumentError kernel_rank(M_full; threshold = -0.1)
        @test_throws ArgumentError kernel_rank(fill(NaN, 2, 2))
    end

    @testset "Legendre Polynomials" begin
        leg = ReservoirComputingBenchmarks._legendre
        @test leg(0, 0.5) ≈ 1.0
        @test leg(1, -0.3) ≈ -0.3
        @test leg(2, 0.5) ≈ (3 * 0.25 - 1) / 2
        @test leg(3, 0.5) ≈ (5 * 0.125 - 1.5) / 2
        @test_throws ArgumentError leg(-1, 0.5)

        nleg = ReservoirComputingBenchmarks._normalized_legendre
        @test nleg(2, 0.5f0) isa Float32
        x_quad = range(-1, 1; length = 10000)
        dx = 2.0 / (length(x_quad) - 1)
        for n in 0:3
            vals_n = nleg.(n, x_quad)
            @test isapprox(sum(vals_n .^ 2) * dx, 1.0; atol = 0.01)
        end
    end

    @testset "Metrics and Utilities" begin
        a = [1.0, 2.0, 3.0]
        b = [2.0, 3.0, 4.0]
        a_small = 1.0e-10 .* a
        b_small = 1.0e-10 .* b

        # Scale invariance of nmse and rnmse
        @test nmse(a, a) == 0.0
        @test rnmse(a, a) == 0.0
        @test nmse(a_small, a_small) == 0.0
        @test rnmse(a_small, a_small) == 0.0
        @test nmse(a_small, b_small) ≈ nmse(a, b)
        @test rnmse(a_small, b_small) ≈ rnmse(a, b)

        # Constant target warns and returns NaN
        @test isnan(
            @test_logs (:warn, r"zero") match_mode = :any nmse(fill(5.0, 3), fill(5.0, 3))
        )

        # Nonfinite input returns NaN without zero-variance warning
        @test isnan(@test_logs nmse(a, [1.0, NaN, 3.0]))
        @test isnan(@test_logs rnmse(a, [1.0, Inf, 3.0]))

        # mse checks lengths and avoids Int64 overflow
        @test_throws DimensionMismatch mse([1.0, 2.0], [1.0])
        @test_throws ArgumentError mse(Float64[], Float64[])
        @test mse(fill(3_100_000_000, 2), [0, 0]) ≈ 9.61e18
        @test mse([typemax(Int)], [0]) > 0

        # _squared_correlation validation
        @test ReservoirComputingBenchmarks._squared_correlation(a, a) ≈ 1.0
        @test ReservoirComputingBenchmarks._squared_correlation(a, -a) ≈ 1.0
        @test_throws ArgumentError ReservoirComputingBenchmarks._squared_correlation(
            [1.0, 2.0], [2.0, 4.0]
        )
        @test_throws ArgumentError ReservoirComputingBenchmarks._squared_correlation(
            a, [1.0, NaN, 3.0]
        )
        @test_logs (:warn, r"constant") match_mode = :any begin
            @test ReservoirComputingBenchmarks._squared_correlation(a, fill(2.0, 3)) == 0.0
        end

        # _normalize
        xn = ReservoirComputingBenchmarks._normalize([1.0, 2.0, 3.0, 4.0, 5.0], 0.0, 0.5)
        @test xn[1] ≈ 0.0
        @test xn[end] ≈ 0.5
        @test all(v -> 0 <= v <= 0.5, xn)
        @test all(
            iszero, ReservoirComputingBenchmarks._normalize([3.0, 3.0, 3.0], 0.0, 0.5)
        )

        # _train_test_split and _ridge_regression
        @test_throws ArgumentError ReservoirComputingBenchmarks._train_test_split(100, 0.0)
        @test_throws ArgumentError ReservoirComputingBenchmarks._train_test_split(100, 1.0)
        @test_throws ArgumentError ReservoirComputingBenchmarks._train_test_split(100, -0.5)
        @test_throws ArgumentError ReservoirComputingBenchmarks._train_test_split(100, 1.5)
        @test_throws ArgumentError ReservoirComputingBenchmarks._ridge_regression(
            randn(50, 5), randn(50); reg = -1.0
        )
        @test_throws ArgumentError ReservoirComputingBenchmarks._ridge_regression(
            randn(50, 5), randn(50); reg = NaN
        )

        # Long constant Float16 vector (where sum saturates)
        c16 = fill(Float16(1.0), 3000)
        @test isnan(
            @test_logs (:warn, r"zero") match_mode = :any nmse(c16, c16)
        )
        @test_logs (:warn, r"constant") match_mode = :any begin
            @test ReservoirComputingBenchmarks._squared_correlation(c16, c16) ==
                Float16(0.0)
        end

        # Zero-feature states rejected across regression benchmarks
        u_empty = rand(Random.MersenneTwister(14), 50) .* 2 .- 1
        s_empty = zeros(0, 50)
        @test_throws ArgumentError memory_capacity(u_empty, s_empty; max_delay = 2)
        @test_throws ArgumentError nonlinear_memory(u_empty, s_empty; max_delay = 2)
        @test_throws ArgumentError ipc(u_empty, s_empty; max_delay = 2, max_degree = 1)
        @test_throws ArgumentError narma(u_empty, s_empty; order = 2)
        @test_throws ArgumentError nonlinear_transformation(u_empty, s_empty)
        @test_throws ArgumentError sin_approximation(u_empty, s_empty)
    end

    @testset "ReservoirComputing model dispatch" begin
        rng_model = Random.MersenneTwister(7)
        T = 400
        res_dims = 30
        model = ESN(1, res_dims, 1, tanh)
        ps, st = setup(rng_model, model)

        r_mc = memory_capacity(
            model, ps, st;
            T = T, rng = Random.MersenneTwister(11), max_delay = 8, reg = 1.0e-4,
        )
        r_mc2 = memory_capacity(
            model, ps, st;
            T = T, rng = Random.MersenneTwister(11), max_delay = 8, reg = 1.0e-4,
        )
        @test r_mc2.total ≈ r_mc.total
        @test r_mc2.delays ≈ r_mc.delays

        user_input = rand(Random.MersenneTwister(17), T) .* 2 .- 1
        r_narma = narma(model, ps, st; input = user_input, order = 10, reg = 1.0e-4)
        @test isfinite(r_narma.score)
        @test length(r_narma.target) == T

        r_ipc = ipc(
            model, ps, st;
            T = T, rng = Random.MersenneTwister(19),
            max_delay = 4, max_degree = 2, reg = 1.0e-4,
        )
        @test r_ipc.theoretical_max == res_dims
        @test r_ipc.total ≈ r_ipc.linear + r_ipc.nonlinear atol = 1.0e-12

        r_nlt = nonlinear_transformation(
            model, ps, st;
            T = T, rng = Random.MersenneTwister(23), f = x -> x^2, reg = 1.0e-4,
        )
        @test isfinite(r_nlt.score)

        r_nlm = nonlinear_memory(
            model, ps, st;
            T = T, rng = Random.MersenneTwister(29),
            f = x -> x^2, max_delay = 6, reg = 1.0e-4,
        )
        @test length(r_nlm.delays) == 6

        r_sin = sin_approximation(
            model, ps, st;
            input = user_input, freq = 1.5, reg = 1.0e-4,
        )
        @test r_sin.target ≈ sin.(1.5 .* user_input)
        @test_throws MethodError sin_approximation(model, ps, st; T = T, f = identity)

        kr = kernel_rank(
            model, ps, st;
            n_streams = 50, stream_length = 40, rng = Random.MersenneTwister(37),
        )
        @test 0 <= kr <= res_dims
        @test generalization_rank(
            model, ps, st;
            n_streams = 30, stream_length = 40, perturbation = 0.0,
            rng = Random.MersenneTwister(43),
        ) == 1

        @test_throws ArgumentError memory_capacity(model, ps, st; T = 1, max_delay = 1)
        @test_throws ArgumentError narma(model, ps, st; input = [0.1])
        @test_throws ArgumentError generalization_rank(
            model, ps, st; n_streams = 4, stream_length = 5, perturbation = Inf
        )
        @test_throws ArgumentError generalization_rank(
            model, ps, st; n_streams = 4, stream_length = 3, base_input = [1.0, NaN, 0.5]
        )

        # Multi-input models fail in collectstates with DimensionMismatch
        multi_model = ESN(3, 15, 1, tanh)
        multi_ps, multi_st = setup(Random.MersenneTwister(5), multi_model)
        @test_throws DimensionMismatch memory_capacity(
            multi_model, multi_ps, multi_st; T = 100, max_delay = 2,
        )
        @test_throws DimensionMismatch narma(multi_model, multi_ps, multi_st; T = 100)
        @test_throws DimensionMismatch ipc(
            multi_model, multi_ps, multi_st; T = 100, max_delay = 2, max_degree = 2,
        )
        @test_throws DimensionMismatch nonlinear_transformation(
            multi_model, multi_ps, multi_st; T = 100,
        )
        @test_throws DimensionMismatch nonlinear_memory(
            multi_model, multi_ps, multi_st; T = 100, max_delay = 2,
        )
        @test_throws DimensionMismatch sin_approximation(
            multi_model, multi_ps, multi_st; T = 100,
        )
        @test_throws DimensionMismatch kernel_rank(
            multi_model, multi_ps, multi_st; n_streams = 5, stream_length = 10,
        )
        @test_throws DimensionMismatch generalization_rank(
            multi_model, multi_ps, multi_st; n_streams = 5, stream_length = 10,
        )
    end

    @testset "DeepESN, HybridESN, ReservoirChain, ES2N, EuSN, and Float32 dispatch" begin
        u_shared = rand(Random.MersenneTwister(123), 120) .* 2 .- 1
        data_shared = reshape(u_shared, 1, :)

        deep_model = DeepESN(1, [8, 6], 1, tanh)
        deep_ps, deep_st = setup(Random.MersenneTwister(124), deep_model)
        deep_states, _ = collectstates(deep_model, data_shared, deep_ps, deep_st)
        @test memory_capacity(
            deep_model, deep_ps, deep_st; input = u_shared, max_delay = 4, reg = 1.0e-3
        ) == memory_capacity(u_shared, deep_states; max_delay = 4, reg = 1.0e-3)
        @test kernel_rank(
            deep_model, deep_ps, deep_st;
            n_streams = 10, stream_length = 20, rng = Random.MersenneTwister(125),
        ) <= 6

        km = x -> ones(Float32, 1, size(x, 2))
        hybrid_model = HybridESN(km, 1, 1, 8, 1, tanh)
        hybrid_ps, hybrid_st = setup(Random.MersenneTwister(126), hybrid_model)
        hybrid_states, _ = collectstates(hybrid_model, data_shared, hybrid_ps, hybrid_st)
        @test memory_capacity(
            hybrid_model, hybrid_ps, hybrid_st;
            input = u_shared, max_delay = 4, reg = 1.0e-3,
        ) == memory_capacity(u_shared, hybrid_states; max_delay = 4, reg = 1.0e-3)

        chain_model = ReservoirChain(
            StatefulLayer(ESNCell(1 => 8, tanh)), LinearReadout(8 => 1)
        )
        chain_ps, chain_st = setup(Random.MersenneTwister(127), chain_model)
        chain_states, _ = collectstates(chain_model, data_shared, chain_ps, chain_st)
        @test memory_capacity(
            chain_model, chain_ps, chain_st; input = u_shared, max_delay = 4, reg = 1.0e-3
        ) == memory_capacity(u_shared, chain_states; max_delay = 4, reg = 1.0e-3)

        for Model in (ES2N, EuSN)
            model = Model(1, 20, 1, tanh)
            ps, st = setup(Random.MersenneTwister(101), model)
            @test isfinite(
                memory_capacity(
                    model, ps, st; T = 200, max_delay = 4, reg = 1.0e-4,
                    rng = Random.MersenneTwister(103),
                ).total
            )
            @test generalization_rank(
                model, ps, st; n_streams = 10, stream_length = 20, perturbation = 0.0,
                rng = Random.MersenneTwister(105),
            ) == 1
        end

        u32 = rand(Random.MersenneTwister(130), Float32, 120) .* 2.0f0 .- 1.0f0
        esn32 = ESN(1, 12, 1, tanh)
        ps32, st32 = setup(Random.MersenneTwister(131), esn32)
        mc32 = memory_capacity(esn32, ps32, st32; input = u32, max_delay = 4, reg = 1.0f-3)
        @test eltype(mc32.delays) === Float32
        narma32 = narma(esn32, ps32, st32; input = u32, order = 10, reg = 1.0f-3)
        @test eltype(narma32.target) === Float32
        @test narma32.score isa Float32

        # Generated inputs are Float64, as is the default `reg`
        generated = memory_capacity(
            esn32, ps32, st32;
            T = 120, max_delay = 4, reg = 1.0f-3, rng = Random.MersenneTwister(132),
        )
        @test eltype(generated.delays) === Float64
        default_reg = memory_capacity(esn32, ps32, st32; input = u32, max_delay = 4)
        @test eltype(default_reg.delays) === Float64
    end

    @testset "Warmed NGRC rank state isolation" begin
        ngrc = NGRC(1, 1; num_delays = 4)
        ps, st = setup(Random.MersenneTwister(201), ngrc)
        _, warmed_st = collectstates(ngrc, fill(0.5, 1, 5), ps, st)
        snapshot = deepcopy(warmed_st)

        gr = generalization_rank(
            ngrc, ps, warmed_st;
            n_streams = 4, stream_length = 2, perturbation = 0.0,
            base_input = [1.0, 1.0], rng = Random.MersenneTwister(202),
        )
        @test gr == 1
        @test warmed_st == snapshot

        kr = kernel_rank(
            ngrc, ps, warmed_st;
            n_streams = 6, stream_length = 5, rng = Random.MersenneTwister(203),
        )
        @test kr >= 1
        @test warmed_st == snapshot

        memory_capacity(
            ngrc, ps, warmed_st;
            input = rand(Random.MersenneTwister(204), 40) .* 2 .- 1,
            max_delay = 2, reg = 1.0e-3,
        )
        @test warmed_st == snapshot
    end
end
