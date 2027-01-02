# Flushed start marker: if a later signal 11 follows, the log will show this
# line and the exit is in this file (not in `deprecated.jl` teardown). Added
# for issue #599 (minimum-dependency Core signal 11 after `Core/deprecated.jl`).
println("Core/inits_tests.jl starting"); flush(stdout)
begin
    using ReservoirComputing, LinearAlgebra, Random, SparseArrays
    using ReservoirComputing: AbstractSignPattern

    const res_size = 16
    const in_size = 4
    const radius = 1.0
    const rng = Random.default_rng()

    struct AlternatingTestSigns <: AbstractSignPattern end

    function ReservoirComputing.__apply_signs!(
            rng::AbstractRNG, ::AlternatingTestSigns, weights
        )
        weights[1:2:end] .*= -1
        return weights
    end

    function check_radius(matrix, target_radius; tolerance = 1.0e-5)
        if matrix isa SparseArrays.SparseMatrixCSC
            matrix = Matrix(matrix)
        end
        eigenvalues = eigvals(matrix)
        spectral_radius = maximum(abs.(eigenvalues))
        return isapprox(spectral_radius, target_radius; atol = tolerance)
    end

    # Scripted RNG for the zero-draw regression tests: every scalar
    # uniform draw returns 0.5 on its first call and 0.75 on the next,
    # alternating — the 0.5 maps to a zero weight, which
    # `_nonzero_uniform_draw` must redraw. The fixture has to intercept
    # the array fill itself: scalar draws in this package go through
    # `rand!` on a 0-d array, not through `rand(rng, ::Type{T})`
    # (Float16 draws go through a `UInt10` reinterpret path). `randperm`
    # and all other draws delegate to the inner RNG, so the fixture does
    # not depend on Julia's RNG stream — the seeded checks it replaces
    # passed on unfixed code under Julia 1.10.
    mutable struct ScriptedDrawRNG{R <: AbstractRNG} <: AbstractRNG
        inner::R
        calls::Int
    end
    ScriptedDrawRNG(inner::AbstractRNG) = ScriptedDrawRNG(inner, 0)
    function _scripted_draw!(rng::ScriptedDrawRNG, ::Type{T}) where {T <: AbstractFloat}
        rng.calls += 1
        return isodd(rng.calls) ? T(0.5) : T(0.75)
    end
    function Random.rand!(
            rng::ScriptedDrawRNG, A::AbstractArray{T}, sp::Random.Sampler
        ) where {T <: AbstractFloat}
        for i in eachindex(A)
            A[i] = _scripted_draw!(rng, T)
        end
        return A
    end
    # Primitives `randperm` needs, delegated to the inner RNG.
    Random.rng_native_52(rng::ScriptedDrawRNG) = Random.rng_native_52(rng.inner)
    Random.rand(rng::ScriptedDrawRNG, ::Random.SamplerType{UInt64}) = rand(rng.inner, UInt64)
    Random.rand(rng::ScriptedDrawRNG, ::Random.SamplerType{UInt128}) = rand(rng.inner, UInt128)
    Random.rand(rng::ScriptedDrawRNG, ::Random.SamplerType{Int128}) = rand(rng.inner, Int128)

    function one_per_column(::Type{T}, n, sparsity) where {T}
        W = ReservoirComputing.__sparse_init(Xoshiro(1), T, n, n; sparsity, std = one(T))
        return all(==(1), count(!iszero, W; dims = 1))
    end

    function reference_rand_sparse(rng, ::Type{T}, n, sparsity) where {T}
        W = sparse_init(rng, T, n, n; sparsity = T(1) - sparsity, std = T(1))
        return scale_radius!(W, T(1))
    end

    ft = [Float16, Float32, Float64]
    reservoir_inits = [
        band_init,
        block_diagonal,
        chaotic_init,
        circulant_init,
        cycle_jumps,
        delay_line,
        delayline_backward,
        double_cycle,
        forward_connection,
        low_connectivity,
        lower_triangular,
        pseudo_svd,
        rand_hyper,
        rand_sparse,
        selfloop_cycle,
        selfloop_delayline_backward,
        selfloop_backward_cycle,
        selfloop_forwardconnection,
        simple_cycle,
        toeplitz_init,
        true_doublecycle,
        permutation_init,
        diagonal_init,
    ]
    input_inits = [
        chebyshev_mapping,
        logistic_mapping,
        minimal_init,
        minimal_init(; signs = IrrationalDigitSigns()),
        modified_lm(; factor = 4),
        scaled_rand,
        weighted_init,
        weighted_minimal,
    ]

    @testset "Reservoir Initializers" begin
        @testset "Scale-free initializer" begin
            initial_nodes = 4
            attachments = 2
            num_nodes = 20
            reservoir_matrix = scale_free(
                MersenneTwister(42), Float64, num_nodes, num_nodes;
                initial_nodes, attachments,
            )
            @test reservoir_matrix == scale_free(
                MersenneTwister(42), Float64, num_nodes, num_nodes;
                initial_nodes, attachments,
            )
            @test size(reservoir_matrix) == (num_nodes, num_nodes)
            @test eltype(reservoir_matrix) == Float64
            @test all(iszero, diag(reservoir_matrix))
            @test (reservoir_matrix .!= 0) == transpose(reservoir_matrix .!= 0)
            expected_edges = initial_nodes * (initial_nodes - 1) ÷ 2 +
                (num_nodes - initial_nodes) * attachments
            @test count(!iszero, reservoir_matrix) == 2 * expected_edges
            @test all(>=(attachments), count(!iszero, reservoir_matrix; dims = 1))
            @test check_radius(reservoir_matrix, 1.0)

            dense = scale_free(
                MersenneTwister(7), Float32, num_nodes, num_nodes;
                initial_nodes, attachments, radius = 0.75f0,
            )
            sparse = scale_free(
                MersenneTwister(7), Float32, num_nodes, num_nodes;
                initial_nodes, attachments, radius = 0.75f0, return_sparse = true,
            )
            @test sparse isa SparseMatrixCSC{Float32}
            @test Matrix(sparse) == dense
            @test check_radius(dense, 0.75f0)

            initial_graph = scale_free(
                MersenneTwister(11), Float64, initial_nodes, initial_nodes;
                initial_nodes, attachments = initial_nodes,
            )
            @test count(!iszero, initial_graph) == initial_nodes * (initial_nodes - 1)
            @test check_radius(initial_graph, 1.0)

            preferential = scale_free(
                Xoshiro(1), Float64, 4, 4;
                initial_nodes = 2, attachments = 1,
            )
            @test !iszero(preferential[1, 3])
            @test !iszero(preferential[1, 4])
            @test iszero(preferential[2, 4])

            float32_regression = scale_free(
                Xoshiro(1971721), Float32, 3, 3;
                initial_nodes = 2, attachments = 1,
            )
            float16_regression = scale_free(
                Xoshiro(19672), Float16, 3, 3;
                initial_nodes = 2, attachments = 1,
            )
            @test check_radius(Float64.(float32_regression), 1.0; tolerance = 1.0e-3)
            @test check_radius(Float64.(float16_regression), 1.0; tolerance = 0.04)

            tree_radius(matrix) = sqrt(
                abs(
                    sum(
                        BigFloat(matrix[i, j]) * BigFloat(matrix[j, i])
                            for i in axes(matrix, 1) for j in (i + 1):size(matrix, 2)
                    )
                )
            )
            float32_small_radius = scale_free(
                Xoshiro(1971721), Float32, 3, 3;
                initial_nodes = 2, attachments = 1, radius = 0.001,
            )
            float16_small_radius = scale_free(
                Xoshiro(19672), Float16, 3, 3;
                initial_nodes = 2, attachments = 1, radius = 0.01,
            )
            @test isapprox(
                tree_radius(float32_small_radius), BigFloat(Float32(0.001));
                rtol = sqrt(eps(Float32)), atol = 0,
            )
            @test isapprox(
                tree_radius(float16_small_radius), BigFloat(Float16(0.01));
                rtol = sqrt(eps(Float16)), atol = 0,
            )

            float64_subnormal = scale_free(
                Xoshiro(6), Float64, 3, 3;
                initial_nodes = 2, attachments = 1,
                radius = nextfloat(0.0), return_sparse = true,
            )
            float16_subnormal = scale_free(
                Xoshiro(19672), Float16, 3, 3;
                initial_nodes = 2, attachments = 1,
                radius = nextfloat(Float16(0)),
            )
            @test count(!iszero, float64_subnormal) == 4
            @test count(!iszero, float16_subnormal) == 4
            @test isapprox(
                tree_radius(float64_subnormal) / BigFloat(nextfloat(0.0)), BigFloat(1);
                rtol = sqrt(eps(Float64)), atol = 0,
            )
            @test isapprox(
                tree_radius(float16_subnormal) / BigFloat(nextfloat(Float16(0))),
                BigFloat(1);
                rtol = sqrt(eps(Float16)), atol = 0,
            )

            invalid_radius_rng = Xoshiro(1)
            @test_throws ArgumentError scale_free(
                invalid_radius_rng, Float64, 4, 4;
                initial_nodes = 2, attachments = 1, radius = -0.75,
            )
            @test rand(invalid_radius_rng) == rand(Xoshiro(1))
            for (T, radius) in ((Float16, -1.0e-8), (Float32, -1.0e-100))
                tiny_negative_radius_rng = Xoshiro(1)
                @test_throws ArgumentError scale_free(
                    tiny_negative_radius_rng, T, 4, 4;
                    initial_nodes = 2, attachments = 1, radius,
                )
                @test rand(tiny_negative_radius_rng) == rand(Xoshiro(1))
            end
            for (T, radius) in (
                    (Float16, 1.0e-8),
                    (Float32, 1.0e-100),
                    (Float64, big"1e-400"),
                )
                tiny_positive_radius_rng = Xoshiro(1)
                @test_throws ArgumentError scale_free(
                    tiny_positive_radius_rng, T, 3, 3;
                    initial_nodes = 2, attachments = 1, radius,
                )
                @test rand(tiny_positive_radius_rng) == rand(Xoshiro(1))
            end
            @test_throws ArgumentError scale_free(
                Xoshiro(1), Int, 4, 4; initial_nodes = 2, attachments = 1,
            )
            @test_throws ArgumentError scale_free(
                Xoshiro(1), ComplexF32, 4, 4; initial_nodes = 2, attachments = 1,
            )

            @test_throws DimensionMismatch scale_free(
                MersenneTwister(42), 20, 19; initial_nodes = 4, attachments = 2
            )
            @test_throws ArgumentError scale_free(
                MersenneTwister(42), 20, 20; initial_nodes = 1, attachments = 1
            )
            @test_throws ArgumentError scale_free(
                MersenneTwister(42), 20, 20; initial_nodes = 21, attachments = 1
            )
            @test_throws ArgumentError scale_free(
                MersenneTwister(42), 20, 20; initial_nodes = 4, attachments = 0
            )
            @test_throws ArgumentError scale_free(
                MersenneTwister(42), 20, 20; initial_nodes = 4, attachments = 5
            )
        end

        @testset "Small-world initializer" begin
            zero_rewiring = small_world(
                MersenneTwister(42), Float64, 20, 20;
                num_neighbors = 4, rewiring_probability = 0.0,
            )
            @test zero_rewiring == small_world(
                MersenneTwister(42), Float64, 20, 20;
                num_neighbors = 4, rewiring_probability = 0.0,
            )
            @test size(zero_rewiring) == (20, 20)
            @test eltype(zero_rewiring) == Float64
            @test all(iszero, diag(zero_rewiring))
            @test count(!iszero, zero_rewiring) == 20 * 4
            @test (zero_rewiring .!= 0) == transpose(zero_rewiring .!= 0)
            @test check_radius(zero_rewiring, 1.0)

            float16_zero_rewiring = small_world(
                Xoshiro(56), Float16, 20, 20;
                num_neighbors = 4, rewiring_probability = 0.0,
            )
            @test count(!iszero, float16_zero_rewiring) == 20 * 4
            @test (float16_zero_rewiring .!= 0) == transpose(float16_zero_rewiring .!= 0)

            full_rewiring = small_world(
                MersenneTwister(42), Float32, 20, 20;
                num_neighbors = 4, rewiring_probability = 1.0, radius = 0.75f0,
            )
            @test count(!iszero, full_rewiring) == 20 * 4
            @test (full_rewiring .!= 0) == transpose(full_rewiring .!= 0)
            @test check_radius(full_rewiring, 0.75f0)
            @test (full_rewiring .!= 0) != (zero_rewiring .!= 0)

            dense = small_world(
                MersenneTwister(42), Float32, 20, 20;
                num_neighbors = 4, rewiring_probability = 0.3,
            )
            sparse = small_world(
                MersenneTwister(42), Float32, 20, 20;
                num_neighbors = 4, rewiring_probability = 0.3, return_sparse = true,
            )
            @test sparse isa SparseMatrixCSC{Float32}
            @test Matrix(sparse) == dense

            @test_throws DimensionMismatch small_world(
                MersenneTwister(42), 20, 19; num_neighbors = 4, rewiring_probability = 0.1
            )
            @test_throws ArgumentError small_world(
                MersenneTwister(42), 20, 20; num_neighbors = 0, rewiring_probability = 0.1
            )
            @test_throws ArgumentError small_world(
                MersenneTwister(42), 20, 20; num_neighbors = 3, rewiring_probability = 0.1
            )
            @test_throws ArgumentError small_world(
                MersenneTwister(42), 20, 20; num_neighbors = 20, rewiring_probability = 0.1
            )
            @test_throws ArgumentError small_world(
                MersenneTwister(42), 20, 20; num_neighbors = 4, rewiring_probability = -0.1
            )
            @test_throws ArgumentError small_world(
                MersenneTwister(42), 20, 20; num_neighbors = 4, rewiring_probability = 1.1
            )
        end

        @testset "Sizes and types: $init $T" for init in reservoir_inits, T in ft
            #sizes
            @test size(init(res_size, res_size)) == (res_size, res_size)
            @test size(init(rng, res_size, res_size)) == (res_size, res_size)
            #types
            @test eltype(init(T, res_size, res_size)) == T
            @test eltype(init(rng, T, res_size, res_size)) == T
            #closure
            cl = init(rng)
            @test eltype(cl(T, res_size, res_size)) == T
        end

        @testset "Check spectral radius" begin
            sp = rand_sparse(res_size, res_size)
            @test check_radius(sp, radius)
        end

        @testset "Small reservoirs keep a nonzero entry in every column" begin
            @testset "ESN with $n neurons" for n in 1:12
                ps, _ = setup(Xoshiro(1), ESN(2, n, 2))
                W = ps.reservoir.reservoir_matrix
                @test size(W) == (n, n)
                @test all(>=(1), count(!iszero, W; dims = 1))
                @test check_radius(W, radius; tolerance = 1.0e-4)
            end

            @testset "RMNESN" begin
                ps, _ = setup(Xoshiro(1), RMNESN(2, 4, 6, 2))
                @test size(ps.reservoir.linear_reservoir.reservoir_matrix) == (4, 4)
                @test size(ps.reservoir.nonlinear_reservoir.reservoir_matrix) == (6, 6)
            end

            @testset "dale_sparse" begin
                W = dale_sparse(Xoshiro(1), Float32, 5, 5)
                @test all(>=(1), count(!iszero, W; dims = 1))
                @test all(>=(0), W[:, 1:4])
                @test all(<=(0), W[:, 5])
                @test check_radius(W, radius; tolerance = 1.0e-4)

                @testset "n = $n" for n in 2:12
                    W = dale_sparse(Xoshiro(1), Float64, n, n)
                    @test all(>=(1), count(!iszero, W; dims = 1))
                    @test check_radius(W, radius)
                end
            end

            @testset "Extreme sparsity values" begin
                dense = rand_sparse(Xoshiro(1), Float32, 8, 8; sparsity = 1.0)
                @test all(==(8), count(!iszero, dense; dims = 1))
                single = rand_sparse(Xoshiro(1), Float32, 8, 8; sparsity = 0.0)
                @test all(==(1), count(!iszero, single; dims = 1))
                @test check_radius(single, radius; tolerance = 1.0e-4)
            end

            @testset "Rounding of the sparsity bound: $T" for T in (Float32, Float64)
                sizes = vcat(1:200, 1000)
                @test all(one_per_column(T, n, T(1)) for n in sizes)
                @test all(one_per_column(T, n, T((n - 1) / n)) for n in sizes)
                @test all(one_per_column(T, n, nextfloat(T((n - 1) / n))) for n in sizes)
            end
        end

        @testset "rand_sparse output is unchanged where it already worked" begin
            @testset "$T, n = $n, sparsity = $sparsity" for T in (Float16, Float32, Float64),
                    n in (5, 10, 11, 20, 50, 100),
                    sparsity in (0.2, 0.3, 0.5, 0.8)

                @test rand_sparse(Xoshiro(1), T, n, n; sparsity) ==
                    reference_rand_sparse(Xoshiro(1), T, n, sparsity)
            end

            @testset "Default sparsity, $T, n = $n" for T in (Float16, Float32, Float64),
                    n in (10, 11, 20, 50, 100)

                @test rand_sparse(Xoshiro(1), T, n, n) ==
                    reference_rand_sparse(Xoshiro(1), T, n, T(0.1))
            end

            @testset "Random number stream" begin
                @testset "Nothing capped" begin
                    rng = Xoshiro(1)
                    reference_rng = copy(rng)
                    W = rand_sparse(rng, Float32, 20, 20)
                    @test W == reference_rand_sparse(reference_rng, Float32, 20, 0.1f0)
                    @test rng == reference_rng
                    @test rng != Xoshiro(1)
                end

                @testset "Capped, output unchanged" begin
                    rng = Xoshiro(1)
                    reference_rng = copy(rng)
                    W = rand_sparse(rng, Float64, 5, 5; sparsity = 0.2)
                    @test all(==(1), count(!iszero, W; dims = 1))
                    @test W == reference_rand_sparse(reference_rng, Float64, 5, 0.2)
                    @test rng == reference_rng
                    @test rng != Xoshiro(1)
                end

                @testset "All-zero matrix rescued" begin
                    rng = Xoshiro(1)
                    reference_rng = copy(rng)
                    rand_sparse(rng, Float32, 5, 5)
                    sparse_init(
                        reference_rng, Float32, 5, 5; sparsity = 1.0f0 - 0.1f0, std = 1.0f0
                    )
                    @test rng == reference_rng
                    @test rng != Xoshiro(1)
                end
            end

            @testset "Recorded sparsity structure" begin
                W32 = rand_sparse(Xoshiro(1), Float32, 20, 20)
                @test count(!iszero, W32) == 40
                @test all(==(2), count(!iszero, W32; dims = 1))

                W64 = rand_sparse(Xoshiro(1), Float64, 50, 50; sparsity = 0.2)
                @test count(!iszero, W64) == 500
                @test all(==(10), count(!iszero, W64; dims = 1))
            end
        end

        @testset "scale_radius! rejects matrices it cannot rescale" begin
            @test_throws ArgumentError scale_radius!(zeros(4, 4), 0.9)
            @test_throws ArgumentError scale_radius!(zeros(Float32, 4, 4), 0.9f0)
            @test_throws "spectral radius 0" scale_radius!(zeros(4, 4), 0.9)
            @test_throws "nilpotent" delay_line(Xoshiro(1), Float32, 6, 6; radius = 0.9)
            @test_throws "nilpotent" forward_connection(
                Xoshiro(1), Float32, 6, 6; radius = 0.9
            )
            @test delay_line(Xoshiro(1), Float32, 6, 6) isa Matrix{Float32}

            matrix = [0.0 2.0; 1.0 0.0]
            @test scale_radius!(matrix, 0.5) === matrix
            @test check_radius(matrix, 0.5)

            @testset "Scaling factor overflows" begin
                tiny = reshape([1.0e-310], 1, 1)
                @test_throws ArgumentError scale_radius!(tiny, 1.0)
                @test tiny == reshape([1.0e-310], 1, 1)
                @test_throws ArgumentError simple_cycle(
                    Xoshiro(1), Float64, 5, 5; cycle_weight = 1.0e-310, radius = 1.0
                )
            end

            @testset "Scaled entries overflow" begin
                @test_throws ArgumentError scale_radius!([1.0 1.0e300; 0.0 1.0], 1.0e10)
                @test_throws "overflows" scale_radius!([1.0 1.0e300; 0.0 1.0], 1.0e10)
                @test_throws "overflows" scale_radius!(Float32[1 1.0f30; 0 1], 1.0f10)
            end
        end

        @testset "Rng-less component fallbacks" begin
            @testset "$component" for component in (
                    delay_line!, add_jumps!, backward_connection!,
                    simple_cycle!, reverse_simple_cycle!, self_loop!,
                )
                @test_throws MethodError component(zeros(3, 3), "w", 1)
                @test_throws MethodError component(Xoshiro(1), zeros(3, 3), "w", 1)
            end

            matrix = zeros(Float32, 5, 5)
            delay_line!(matrix, 5.0, 2)
            @test matrix[3, 1] == matrix[4, 2] == matrix[5, 3] == 5.0f0

            matrix = zeros(Float32, 5, 5)
            self_loop!(matrix, 1.0)
            @test diag(matrix) == fill(1.0f0, 5)
        end

        @testset "add_jumps! validates public arguments" begin
            @test_throws DimensionMismatch add_jumps!(
                Xoshiro(1), zeros(Float32, 3, 4), 0.1f0, 1
            )
            @test_throws ArgumentError add_jumps!(
                Xoshiro(1), zeros(Float32, 4, 4), 0.1f0, 1; start = 0
            )
            @test_throws ArgumentError add_jumps!(
                Xoshiro(1), zeros(Float32, 4, 4), 0.1f0, 0
            )
            @test_throws ArgumentError add_jumps!(
                Xoshiro(1), zeros(Float32, 4, 4), 0.1f0, 4
            )
        end

        @testset "Integer-valued radius is accepted" begin
            W = rand(Xoshiro(1), Float32, 8, 8)
            @test check_radius(ReservoirComputing.scale_radius!(copy(W), 1), 1.0)
            for init in (simple_cycle, double_cycle, selfloop_backward_cycle, low_connectivity)
                @test init(Xoshiro(1), Float32, 6, 6; radius = 1) ==
                    init(Xoshiro(1), Float32, 6, 6; radius = 1.0)
            end
            @test chaotic_init(Xoshiro(1), Float32, 16, 16; radius = 1) ==
                chaotic_init(Xoshiro(1), Float32, 16, 16; radius = 1.0)
            @test chaotic_init(Xoshiro(1), Float32, 16, 16; extra_edge_probability = 0) isa
                Matrix{Float32}
        end

        @testset "double_cycle and selfloop_backward_cycle accept vector weights" begin
            cw = Float32[0.1, 0.2, 0.3, 0.4, 0.5]
            sw = Float32[0.6, 0.7, 0.8, 0.9, 1.0]
            M = double_cycle(Xoshiro(1), Float32, 5, 5; cycle_weight = cw, second_cycle_weight = sw)
            @test all(i -> M[i + 1, i] == cw[i], 1:4) && M[5, 1] == cw[5]
            @test all(i -> M[i, i + 1] == sw[i], 1:4) && M[1, 5] == sw[5]
            @test double_cycle(Xoshiro(1), Float32, 5, 5; cycle_weight = fill(0.2f0, 5)) ==
                double_cycle(Xoshiro(1), Float32, 5, 5; cycle_weight = 0.2f0)

            M = selfloop_backward_cycle(
                Xoshiro(1), Float32, 5, 5;
                cycle_weight = cw, selfloop_weight = sw, fb_weight = cw
            )
            @test all(i -> M[i, i] == sw[i], 1:2:5)
            @test all(i -> M[i - 1, i] == cw[i], 2:2:5)
            @test all(i -> M[i + 1, i] == cw[i], 1:4)
            @test selfloop_backward_cycle(
                Xoshiro(1), Float32, 5, 5; selfloop_weight = fill(0.5f0, 5)
            ) == selfloop_backward_cycle(Xoshiro(1), Float32, 5, 5; selfloop_weight = 0.5f0)
        end

        @testset "Rational radius is accepted" begin
            for init in (simple_cycle, double_cycle, selfloop_backward_cycle, low_connectivity)
                @test init(Xoshiro(1), Float32, 6, 6; radius = 1 // 2) ==
                    init(Xoshiro(1), Float32, 6, 6; radius = 0.5)
            end
            @test chaotic_init(Xoshiro(1), Float32, 16, 16; radius = 1 // 2) ==
                chaotic_init(Xoshiro(1), Float32, 16, 16; radius = 0.5)
        end

        @testset "Vector weights must match the matrix size" begin
            for len in (4, 6)
                w = fill(0.1f0, len)
                @test_throws DimensionMismatch double_cycle(Xoshiro(1), Float32, 5, 5; cycle_weight = w)
                @test_throws DimensionMismatch double_cycle(Xoshiro(1), Float32, 5, 5; second_cycle_weight = w)
                @test_throws DimensionMismatch selfloop_backward_cycle(Xoshiro(1), Float32, 5, 5; cycle_weight = w)
                @test_throws DimensionMismatch selfloop_backward_cycle(Xoshiro(1), Float32, 5, 5; selfloop_weight = w)
                @test_throws DimensionMismatch selfloop_backward_cycle(Xoshiro(1), Float32, 5, 5; fb_weight = w)
            end
        end

        @testset "permute_matrix! rng is optional" begin
            W = rand(Xoshiro(1), Float32, 5, 5)
            P = permute_matrix!(copy(W))
            @test sort(vec(P)) == sort(vec(W))
            perm = Float32.(Matrix(I, 5, 5)[:, [2, 3, 4, 5, 1]])
            @test permute_matrix!(copy(W), perm) == W * perm
            @test permute_matrix!(Xoshiro(2), copy(W)) == permute_matrix!(Xoshiro(2), copy(W))
        end

        @testset "low_connectivity radius = nothing does not rescale" begin
            for kw in (
                    (; connected = true), (; in_degree = 2), (; connected = true, cut_cycle = true),
                )
                M = low_connectivity(Xoshiro(1), Float64, 12, 12; kw...)
                @test !check_radius(M, 1.0; tolerance = 1.0e-3)
            end
            M = low_connectivity(Xoshiro(1), Float64, 12, 12; connected = true, radius = 0.5)
            @test check_radius(M, 0.5)
        end

        @testset "Minimum complexity: $init" for init in [
                delay_line,
                delayline_backward,
                cycle_jumps,
                simple_cycle,
                true_doublecycle,
                double_cycle,
                selfloop_cycle,
                selfloop_delayline_backward,
                selfloop_backward_cycle,
                selfloop_forwardconnection,
                forward_connection,
                permutation_init,
            ]
            dl = init(res_size, res_size)
            @test sort(unique(dl)) == Float32.([0.0, 0.1])
        end

        @testset "circulant_init" begin
            # Fully dense: exactly circulant (cyclic-shift invariant, one shared
            # weight per wrapped diagonal) with the requested spectral radius.
            for n in (2, 3, 5, 8)
                W = circulant_init(Xoshiro(42), Float64, n, n; sparsity = 0.0)
                @test count(!iszero, W) == n * n
                @test all(
                    W[i, j] == W[mod1(i + 1, n), mod1(j + 1, n)] for i in 1:n, j in 1:n
                )
                for k in 0:(n - 1)
                    diag_vals = [W[i, mod1(i + k, n)] for i in 1:n]
                    @test all(==(diag_vals[1]), diag_vals)
                end
                @test check_radius(W, 1.0)
            end
            # Approximate sparsity target is hit exactly
            W = circulant_init(Xoshiro(1), Float64, 10, 10; sparsity = 0.7)
            @test count(!iszero, W) == round(Int, 100 * 0.3)
            # Sparse return type and custom radius
            Ws = circulant_init(Xoshiro(1), Float32, 8, 8; sparsity = 0.5, return_sparse = true)
            @test Ws isa SparseMatrixCSC{Float32}
            Wr = circulant_init(Xoshiro(1), Float64, 8, 8; sparsity = 0.5, radius = 0.5)
            @test check_radius(Wr, 0.5)
            # Sparsity validation
            @test_throws ArgumentError circulant_init(Xoshiro(1), Float32, 5, 5; sparsity = 1.5)
            @test_throws ArgumentError circulant_init(Xoshiro(1), Float32, 5, 5; sparsity = -0.1)
            # A raw draw of exactly 0.5 maps to a zero weight, which used to
            # erase a whole diagonal (Float16, seeded): the 8x8 case threw in
            # `scale_radius!` and the 20x20 cases came back short.
            W = circulant_init(Xoshiro(897), Float16, 8, 8; sparsity = 0.9)
            @test count(!iszero, diag(W)) == 8
            @test isapprox(
                maximum(abs.(eigvals(Matrix{Float64}(W)))), 1.0; atol = 1.0e-2
            )
            # Scripted Float16 zero draws: seed 299 draws a raw 0.5 (which
            # maps to a zero weight) for the first wrapped diagonal at size
            # 20, and seed 343 does the same for the second wrapped diagonal
            # at size 8. These are regression tests that fail on the
            # unfixed implementation (20 and 16 nonzeros respectively): a
            # plain Float64 seed check passes there too, so it proves nothing.
            W = circulant_init(Xoshiro(299), Float16, 20, 20; sparsity = 0.9)
            @test count(!iszero, W) == 40
            first_wrapped = [W[i, mod1(i + 19, 20)] for i in 1:20]
            @test all(!iszero, first_wrapped)
            @test all(==(first_wrapped[1]), first_wrapped)
            W = circulant_init(Xoshiro(343), Float16, 8, 8; sparsity = 0.6875)
            @test count(!iszero, W) == 20
            @test count(!iszero, [W[i, mod1(i + 1, 8)] for i in 1:8]) == 4
            # Scripted zero draws (independent of Julia's RNG stream):
            # every scalar draw returns 0.5 first — which maps to a zero
            # weight — then 0.75 on the redraw. All three diagonal kinds
            # (main, lower-wrapped, upper-wrapped) must survive. On the
            # unfixed implementation the 20x20 case came back with 20
            # nonzeros and the 8x8 case with 16.
            W = circulant_init(ScriptedDrawRNG(Xoshiro(1)), Float16, 20, 20; sparsity = 0.9)
            @test count(!iszero, W) == 40
            first_wrapped = [W[i, mod1(i + 19, 20)] for i in 1:20]
            @test all(!iszero, first_wrapped)
            @test all(==(first_wrapped[1]), first_wrapped)
            W = circulant_init(ScriptedDrawRNG(Xoshiro(1)), Float16, 8, 8; sparsity = 0.6875)
            @test count(!iszero, W) == 20
            @test count(!iszero, [W[i, mod1(i + 1, 8)] for i in 1:8]) == 4
            # Radius edge cases (review round 3): a tiny radius in Float64
            # keeps every diagonal — scaling cannot underflow there. In
            # Float16 the same call can erase a diagonal whose drawn
            # weight is small; that is documented in the docstring, not a
            # bug: the scaled value is below Float16's smallest subnormal.
            W = circulant_init(Xoshiro(316), Float64, 200, 200; sparsity = 0.0, radius = 1.0e-4)
            @test count(!iszero, W) == 200 * 200
            @test count(!iszero, diag(W)) == 200
            @test check_radius(W, 1.0e-4; tolerance = 1.0e-9)
            # radius = 0 returns a zero matrix
            @test all(iszero, circulant_init(Xoshiro(1), Float64, 5, 5; sparsity = 0.0, radius = 0.0))
            @test all(iszero, toeplitz_init(Xoshiro(1), Float64, 5, 5; sparsity = 0.0, radius = 0.0))
            # Narrow integer dimensions must not overflow the sparsity budget
            W = circulant_init(
                Xoshiro(1), Float64, Int16(200), Int16(200); sparsity = 0.5
            )
            @test size(W) == (200, 200)
            @test count(!iszero, W) == 20_000
            # Sparsity floor: the main diagonal is always selected
            W = circulant_init(Xoshiro(1), Float64, 8, 8; sparsity = 1.0)
            @test count(!iszero, W) == 8
            @test check_radius(W, 1.0)
            # The main diagonal is a single wrapped diagonal with one shared
            # weight, so after rescaling every entry on it has magnitude one.
            @test all(x -> abs(x) ≈ 1.0, diag(W))
        end

        @testset "toeplitz_init zero draws and narrow dims" begin
            # Same zero-draw hazard as `circulant_init`: a zero shared weight
            # erased a whole diagonal (Float16, seeded).
            W = toeplitz_init(Xoshiro(897), Float16, 8, 8; sparsity = 0.9)
            @test count(!iszero, W) == 8
            for seed in (897, 299)
                W = toeplitz_init(Xoshiro(seed), Float64, 20, 20; sparsity = 0.9)
                @test count(!iszero, W) == 40
            end
            # Scripted zero draws (independent of Julia's RNG stream),
            # as in `circulant_init` above: the main, lower, and upper
            # diagonals must all survive the redraw.
            W = toeplitz_init(ScriptedDrawRNG(Xoshiro(1)), Float16, 8, 8; sparsity = 0.9)
            @test count(!iszero, W) == 8
            W = toeplitz_init(ScriptedDrawRNG(Xoshiro(1)), Float64, 20, 20; sparsity = 0.9)
            @test count(!iszero, W) == 40
            # Narrow integer dimensions must not overflow the sparsity budget
            W = toeplitz_init(
                Xoshiro(1), Float64, Int16(200), Int16(200); sparsity = 0.5
            )
            @test size(W) == (200, 200)
            @test count(!iszero, W) == 20_000
        end

        @testset "pseudo_svd keeps the singular values of the diagonal" begin
            for seed in 1:20
                expected = sort(
                    diag(
                        ReservoirComputing.create_diag(
                            Xoshiro(seed), Float64, 10, 1.0
                        )
                    )
                )
                matrix = pseudo_svd(Xoshiro(seed), Float64, 10, 10; sparsity = 0.3)
                @test sort(svdvals(matrix)) ≈ expected atol = 1.0e-12
            end
        end

        @testset "pseudo_svd accepts a single dimension" begin
            @test pseudo_svd(Xoshiro(1), Float32, 5) == pseudo_svd(Xoshiro(1), Float32, 5, 5)
            @test pseudo_svd(Xoshiro(1), Float32, 5; return_diag = true) ==
                pseudo_svd(Xoshiro(1), Float32, 5, 5; return_diag = true)
        end

        @testset "Non-square dims throw: $init" for init in [
                reservoir_inits...,
                dale_sparse,
                wigner_init,
            ]
            @test_throws DimensionMismatch init(Xoshiro(1), Float32, 5, 8)
        end
    end

    @testset "Input Initializers" begin
        @testset "Sizes and types: $init $T" for init in input_inits, T in ft
            #sizes
            @test size(init(res_size, in_size)) == (res_size, in_size)
            @test size(init(rng, res_size, in_size)) == (res_size, in_size)
            #types
            @test eltype(init(T, res_size, in_size)) == T
            @test eltype(init(rng, T, res_size, in_size)) == T
            #closure
            cl = init(rng)
            @test eltype(cl(T, res_size, in_size)) == T
        end

        @testset "chebyshev_mapping validates amplitude" begin
            @test_throws ArgumentError chebyshev_mapping(Xoshiro(1), Float32, 6, 3; amplitude = 1.5)
            @test_throws ArgumentError chebyshev_mapping(Xoshiro(1), Float32, 6, 3; amplitude = -1.5)
            M = chebyshev_mapping(Xoshiro(1), Float32, 6, 3; amplitude = 1)
            @test all(abs.(M) .<= 1)
        end

        @testset "Integer keywords are accepted" begin
            @test size(
                chebyshev_mapping(
                    Xoshiro(1), Float32, 6, 3;
                    amplitude = 1, sine_divisor = 2, chebyshev_parameter = 2
                )
            ) == (6, 3)
            @test size(
                logistic_mapping(
                    Xoshiro(1), Float32, 6, 3;
                    amplitude = 1, sine_divisor = 6, logistic_parameter = 3
                )
            ) == (6, 3)
            @test size(
                modified_lm(
                    Xoshiro(1), Float32, 8, 4;
                    factor = 2, amplitude = 1, sine_divisor = 6, logistic_parameter = 2
                )
            ) == (8, 4)
        end

        @testset "Minimum complexity: $init" for init in [
                minimal_init(; signs = RandomSigns()),
                minimal_init(; signs = IrrationalDigitSigns()),
            ]
            dl = init(res_size, in_size)
            @test sort(unique(dl)) == Float32.([-0.1, 0.1])
        end

        @testset "Sign patterns" begin
            @test all(==(0.1f0), minimal_init(Xoshiro(0), Float32, 2, 3))

            unchanged = Float32[1, -2, 3, -4, 5, -6]
            no_pattern = simple_cycle!(
                Xoshiro(1), zeros(Float32, 6, 6), copy(unchanged)
            )
            @test no_pattern[CartesianIndex.(mod1.(2:7, 6), 1:6)] == unchanged

            regular = minimal_init(
                Xoshiro(2), Float32, 1, 8; signs = RegularSigns(2)
            )
            @test vec(regular) == Float32[0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1, -0.1]

            tuple_regular = minimal_init(
                Xoshiro(2), Float32, 1, 8; signs = RegularSigns((2, 3))
            )
            @test vec(tuple_regular) ==
                Float32[0.1, -0.1, 0.1, 0.1, -0.1, 0.1, -0.1, 0.1]
            @test RegularSigns([2, 3]).strides == (2, 3)

            custom = minimal_init(
                Xoshiro(2), Float32, 1, 6; signs = AlternatingTestSigns()
            )
            @test vec(custom) == Float32[-0.1, 0.1, -0.1, 0.1, -0.1, 0.1]

            new_random = minimal_init(
                Xoshiro(3), Float32, 4, 3; signs = RandomSigns(0.25)
            )
            old_random = @test_deprecated minimal_init(
                Xoshiro(3), Float32, 4, 3;
                sampling_type = :bernoulli_sample!, positive_prob = 0.25
            )
            @test new_random == old_random

            new_irrational = minimal_init(
                Xoshiro(4), Float32, 4, 3;
                signs = IrrationalDigitSigns(pi; start = 2)
            )
            old_irrational = @test_deprecated minimal_init(
                Xoshiro(4), Float32, 4, 3;
                sampling_type = :irrational_sample!, irrational = pi, start = 2
            )
            @test new_irrational == old_irrational

            legacy_delay = @test_deprecated delay_line!(
                Xoshiro(5), zeros(Float32, 4, 4), 0.1f0, 1;
                sampling_type = :regular_sample!, strides = (2, 1)
            )
            new_delay = delay_line!(
                Xoshiro(5), zeros(Float32, 4, 4), 0.1f0, 1;
                signs = RegularSigns((2, 1))
            )
            @test legacy_delay == new_delay

            legacy_weighted = @test_deprecated weighted_minimal(
                Xoshiro(6), Float32, 6, 2;
                sampling_type = :bernoulli_sample!, positive_prob = 0.75
            )
            new_weighted = weighted_minimal(
                Xoshiro(6), Float32, 6, 2; signs = RandomSigns(0.75)
            )
            @test legacy_weighted == new_weighted

            legacy_nested = @test_deprecated cycle_jumps(
                Xoshiro(7), Float32, 6, 6;
                cycle_kwargs = (; sampling_type = :regular_sample!, strides = (2, 1))
            )
            new_nested = cycle_jumps(
                Xoshiro(7), Float32, 6, 6;
                cycle_kwargs = (; signs = RegularSigns((2, 1)))
            )
            @test legacy_nested == new_nested

            @test_throws ArgumentError RandomSigns(-0.1)
            @test_throws ArgumentError RandomSigns(1.1)
            @test_throws ArgumentError RegularSigns(0)
            @test_throws ArgumentError RegularSigns(())
            @test_throws ArgumentError RegularSigns((2, -1))
            @test_throws ArgumentError IrrationalDigitSigns(pi; start = 0)
            @test_throws ArgumentError minimal_init(
                2, 2; signs = RandomSigns(), sampling_type = :no_sample
            )
            @test_throws ArgumentError minimal_init(2, 2; positive_prob = 0.5)
        end

        @testset "Informed initializer" begin
            informed_res_size = 20
            informed_in_size = 5
            model_in_size = 2
            gamma = 0.6
            scaling = 0.25

            @testset "Sizes and types: $T" for T in ft
                matrix = informed_init(
                    Xoshiro(11), T, informed_res_size, informed_in_size;
                    model_in_size, gamma, scaling
                )
                @test size(matrix) == (informed_res_size, informed_in_size)
                @test eltype(matrix) == T

                init = informed_init(Xoshiro(11), T; model_in_size, gamma, scaling)
                @test init(informed_res_size, informed_in_size) == matrix
            end

            matrix = informed_init(
                Xoshiro(22), Float64, informed_res_size, informed_in_size;
                model_in_size, gamma, scaling
            )
            repeated = informed_init(
                Xoshiro(22), Float64, informed_res_size, informed_in_size;
                model_in_size, gamma, scaling
            )
            state_size = informed_in_size - model_in_size
            state_rows = findall(!iszero, vec(sum(abs, matrix[:, 1:state_size]; dims = 2)))
            model_rows = findall(
                !iszero,
                vec(sum(abs, matrix[:, (state_size + 1):end]; dims = 2))
            )

            @test matrix == repeated
            @test length(state_rows) == floor(Int, informed_res_size * gamma)
            @test length(model_rows) == floor(Int, informed_res_size * (1 - gamma))
            @test isempty(intersect(state_rows, model_rows))
            @test all(count(!iszero, row) == 1 for row in eachrow(matrix))
            @test all(abs(weight) <= scaling for weight in matrix)

            @test_throws DimensionMismatch informed_init(
                8, 3; model_in_size = 3
            )
            @test_throws DimensionMismatch informed_init(
                8, 3; model_in_size = 4
            )
        end
    end

    @testset "Weighted input initializers sizes" begin
        for (rs, ins) in ((8, 3), (30, 7), (9, 3), (5, 5), (7, 1), (11, 4))
            q, r = divrem(rs, ins)
            counts = [q + (j <= r) for j in 1:ins]
            for init in (weighted_init, weighted_minimal), sp in (false, true)
                m = @test_nowarn init(Xoshiro(1), Float32, rs, ins; return_sparse = sp)
                @test size(m) == (rs, ins)
                @test [count(!iszero, c) for c in eachcol(Matrix(m))] == counts
                @test all(count(!iszero, row) == 1 for row in eachrow(Matrix(m)))
                rows = [findall(!iszero, c) for c in eachcol(Matrix(m))]
                @test reduce(vcat, rows) == collect(1:rs)
            end
        end
        @test_throws ArgumentError weighted_init(Xoshiro(1), Float32, 2, 3)
        @test_throws ArgumentError weighted_minimal(Xoshiro(1), Float32, 2, 3)
        @test_throws ArgumentError weighted_init(Xoshiro(1), Float32, 0, 3)
        @test size(weighted_init(Xoshiro(1), Float32, 8, 3; scaling = [0.1, 0.2, 0.3])) == (8, 3)
        @test size(weighted_init(Xoshiro(1), Float32, 8, 3; scaling = [(0.1, 0.2), (0.1, 0.2), (0.1, 0.2)])) == (8, 3)
        esn = ESN(3, 20, 3; init_input = weighted_init)
        ps, st = setup(Xoshiro(1), esn)
        @test size(ps.reservoir.input_matrix) == (20, 3)
        y, _ = esn(rand(Float32, 3, 5), ps, st)
        @test size(y) == (3, 5)
    end

end
