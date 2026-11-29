# Echo-state reservoir cell contracts.
begin
    using Test
    using Random
    using LinearAlgebra
    using ReservoirComputing
    using LuxCore: initialparameters, initialstates
    using Static

    const _I32 = (m, n) -> Matrix{Float32}(I, m, n)
    const _Z32 = m -> zeros(Float32, m)
    const _O32 = (rng, m) -> zeros(Float32, m)
    const _W_I = (rng, m, n) -> _I32(m, n)
    const _W_ZZ = (rng, m, n) -> zeros(Float32, m, n)

    function init_state3(rng::AbstractRNG, m::Integer, B::Integer)
        return B == 1 ? zeros(Float32, m) : zeros(Float32, m, B)
    end

    cell_name(::Type{C}) where {C} = string(nameof(C))

    mix_kw(::Type{ESNCell}) = :leak_coefficient
    mix_kw(::Type{ES2NCell}) = :proximity
    mix_kw(::Type{EuSNCell}) = :leak_coefficient
    mix_kw(::Type{ResESNCell}) = :beta

    mix_label(::Type{ESNCell}) = "leak_coefficient"
    mix_label(::Type{ES2NCell}) = "proximity"
    mix_label(::Type{EuSNCell}) = "leak_coefficient"
    mix_label(::Type{ResESNCell}) = "beta"

    default_extra_ctor_kwargs(::Type{ESNCell}) = NamedTuple()
    default_extra_ctor_kwargs(::Type{ES2NCell}) = (init_orthogonal = _W_I,)
    default_extra_ctor_kwargs(::Type{EuSNCell}) = NamedTuple()  # diffusion exists but we leave default unless overridden
    default_extra_ctor_kwargs(::Type{ResESNCell}) = (init_orthogonal = _W_I, alpha = 1.0)

    extra_param_keys(::Type{ESNCell}) = ()
    extra_param_keys(::Type{ES2NCell}) = (:orthogonal_matrix,)
    extra_param_keys(::Type{EuSNCell}) = ()
    extra_param_keys(::Type{ResESNCell}) = (:orthogonal_matrix,)

    function build_cell(
            ::Type{C},
            in_dims::Integer,
            out_dims::Integer;
            activation = tanh,
            mix::Real = 1.0,
            use_bias = False(),
            init_input = _W_I,
            init_reservoir = _W_I,
            init_bias = _O32,
            init_state = _Z32,
            extra::NamedTuple = NamedTuple(),
        ) where {C}
        base = (
            use_bias = use_bias,
            init_input = init_input,
            init_reservoir = init_reservoir,
            init_bias = init_bias,
            init_state = init_state,
        )

        mixnt = NamedTuple{(mix_kw(C),)}((mix,))

        kw = merge(base, default_extra_ctor_kwargs(C), mixnt, extra)

        return C(in_dims => out_dims, activation; kw...)
    end

    function test_echo_state_cell_contract(::Type{C}) where {C}
        @testset "$(cell_name(C)): constructor & show" begin
            cell = build_cell(C, 3, 5; mix = 0.3, use_bias = False())
            io = IOBuffer()
            show(io, cell)
            shown = String(take!(io))

            @test occursin("$(cell_name(C))(3 => 5", shown)
            @test occursin(Regex("$(mix_label(C))=0\\.3(f0)?"), shown)
            @test !occursin("use_bias", shown)

            cell_b = build_cell(C, 3, 5; mix = 0.3, use_bias = True())
            @test occursin("use_bias=true", sprint(show, cell_b))
            cell_d = build_cell(C, 3, 5; use_bias = False())
            @test occursin("$(cell_name(C))(3 => 5", sprint(show, cell_d))
            @test !occursin("use_bias", sprint(show, cell_d))

            @test sprint(show, C(3 => 5)) == "$(cell_name(C))(3 => 5)"
            @test sprint(show, C(3 => 5, identity)) == "$(cell_name(C))(3 => 5, identity)"
        end

        @testset "$(cell_name(C)): initialparameters shapes & bias flag" begin
            rng = MersenneTwister(1)

            cell_nobias = build_cell(
                C,
                3,
                4;
                use_bias = False(),
                init_input = _W_I,
                init_reservoir = _W_I,
                init_bias = _O32,
            )

            ps_nb = initialparameters(rng, cell_nobias)
            @test haskey(ps_nb, :input_matrix)
            @test haskey(ps_nb, :reservoir_matrix)
            @test size(ps_nb.input_matrix) == (4, 3)
            @test size(ps_nb.reservoir_matrix) == (4, 4)
            @test !haskey(ps_nb, :bias)

            for k in extra_param_keys(C)
                @test haskey(ps_nb, k)
            end
            if C === ES2NCell
                @test size(ps_nb.orthogonal_matrix) == (4, 4)
            end

            cell_bias = build_cell(
                C,
                3,
                4;
                use_bias = True(),
                init_input = _W_I,
                init_reservoir = _W_I,
                init_bias = _O32,
            )

            ps_b = initialparameters(rng, cell_bias)
            @test haskey(ps_b, :bias)
            @test length(ps_b.bias) == 4
        end

        @testset "$(cell_name(C)): initialstates carries RNG replica" begin
            rng = MersenneTwister(2)
            cell = build_cell(C, 2, 2)
            st = initialstates(rng, cell)
            @test haskey(st, :rng)
        end

        @testset "$(cell_name(C)): forward (vector) — identity + mix=1 gives linear map" begin
            cell = build_cell(
                C,
                3,
                3;
                activation = identity,
                mix = 1.0,
                use_bias = False(),
                init_input = _W_I,
                init_reservoir = _W_ZZ,
                init_state = _Z32,
            )

            ps = initialparameters(MersenneTwister(0), cell)
            x = Float32[1, 2, 3]
            h0 = zeros(Float32, 3)

            (y_tuple, st2) = cell((x, (h0,)), ps, NamedTuple())
            y, (hcarry,) = y_tuple
            @test y ≈ x
            @test hcarry ≈ y
            @test st2 === NamedTuple()
        end

        @testset "$(cell_name(C)): forward (vector) — mix extremes" begin
            cell0 = build_cell(
                C,
                3,
                3;
                activation = identity,
                mix = 0.0,
                use_bias = False(),
                init_input = _W_I,
                init_reservoir = _W_I,
                init_state = _Z32,
            )

            ps0 = initialparameters(MersenneTwister(0), cell0)
            x = Float32[10, 20, 30]
            h0 = Float32[4, 5, 6]
            (y0_tuple, _) = cell0((x, (h0,)), ps0, NamedTuple())
            y0, _ = y0_tuple
            @test y0 ≈ h0

            cell1 = build_cell(
                C,
                3,
                3;
                activation = identity,
                mix = 1.0,
                use_bias = True(),
                init_input = _W_I,
                init_reservoir = _W_ZZ,
                init_bias = (rng, m) -> ones(Float32, m),
                init_state = _Z32,
            )

            ps1 = initialparameters(MersenneTwister(0), cell1)
            (y1_tuple, _) = cell1((x, (zeros(Float32, 3),)), ps1, NamedTuple())
            y1, _ = y1_tuple
            @test y1 ≈ x .+ 1.0f0
        end

        @testset "$(cell_name(C)): forward (matrix batch)" begin
            cell = build_cell(
                C,
                3,
                3;
                activation = identity,
                mix = 1.0,
                use_bias = False(),
                init_input = _W_I,
                init_reservoir = _W_ZZ,
                init_state = _Z32,
            )

            ps = initialparameters(MersenneTwister(0), cell)
            X = Float32[1 2; 3 4; 5 6]  # (3, 2)
            H0 = zeros(Float32, 3, 2)

            (Y_tuple, _) = cell((X, (H0,)), ps, NamedTuple())
            Y, _ = Y_tuple
            @test size(Y) == (3, 2)
            @test Y ≈ X
        end

        if C === ESNCell
            @testset "$(cell_name(C)): scalar vs vector leak equivalence" begin
                rng = MersenneTwister(42)

                in_dims = 4
                out_dims = 6
                batch = 3

                α = 0.3f0
                α_vec = fill(α, out_dims)

                activation = identity

                kwargs = (
                    use_bias = False(),
                    init_input = _W_I,
                    init_reservoir = _W_I,
                    init_state = _Z32,
                )

                cell_scalar = ESNCell(
                    in_dims => out_dims,
                    activation;
                    leak_coefficient = α,
                    kwargs...,
                )

                cell_vector = ESNCell(
                    in_dims => out_dims,
                    activation;
                    leak_coefficient = α_vec,
                    kwargs...,
                )

                ps = initialparameters(rng, cell_scalar)

                x = rand(Float32, in_dims, batch)
                h0 = rand(Float32, out_dims, batch)

                (y_s_tuple, _) = cell_scalar((x, (h0,)), ps, NamedTuple())
                (y_v_tuple, _) = cell_vector((x, (h0,)), ps, NamedTuple())

                y_s, _ = y_s_tuple
                y_v, _ = y_v_tuple

                @test y_s ≈ y_v atol = 1.0e-6
            end
        end

        return @testset "$(cell_name(C)): outer call computes its own initial hidden state" begin
            rng = MersenneTwister(123)
            cell = build_cell(
                C,
                2,
                2;
                activation = identity,
                mix = 1.0,
                use_bias = False(),
                init_input = _W_I,
                init_reservoir = _W_ZZ,
                init_state = init_state3,
            )

            ps = initialparameters(rng, cell)
            st = initialstates(rng, cell)

            x = Float32[7, 9]
            (y_tuple, st2) = cell(x, ps, st)
            y, _ = y_tuple

            @test y ≈ x
            @test haskey(st2, :rng)
        end
    end

    @testset "AbstractEchoStateNetworkCell contract" begin
        for C in (ESNCell, ES2NCell, EuSNCell, ResESNCell)
            test_echo_state_cell_contract(C)
        end
    end

    @testset "integer scalar keywords are accepted" begin
        @test ESNCell(2 => 5; leak_coefficient = 1).leak_coefficient == 1
        @test EuSNCell(2 => 5; leak_coefficient = 1, diffusion = 1).diffusion == 1
        @test ES2NCell(2 => 5; proximity = 1).proximity == 1
        @test ResESNCell(2 => 5; alpha = 1, beta = 1).alpha == 1
        @test ReservoirComputing.MemoryESNCell((2, 3) => 5; leak_coefficient = 1) isa Any
        @test ReservoirComputing.MemoryResESNCell((2, 3) => 5; alpha = 1, beta = 1) isa Any
        @test RMNResESN(2, 3, 20, 2; alpha = 1, beta = 1) isa RMNResESN
        rng = MersenneTwister(3)
        cell_int = ESNCell(2 => 20; leak_coefficient = 1)
        cell_float = ESNCell(2 => 20; leak_coefficient = 1.0)
        ps = initialparameters(MersenneTwister(1), cell_int)
        st = initialstates(MersenneTwister(1), cell_int)
        x = randn(rng, Float32, 2)
        y_int, _ = cell_int(x, ps, st)
        y_float, _ = cell_float(x, ps, st)
        @test y_int[1] == y_float[1]
    end

    @testset "ResESNCell: decoupled alpha/beta" begin
        cell = ResESNCell(
            3 => 3,
            identity;
            use_bias = False(),
            init_input = _W_I,
            init_reservoir = _W_ZZ,
            init_orthogonal = _W_I,
            init_state = _Z32,
            alpha = 0.4,
            beta = 0.7,
        )

        ps = initialparameters(MersenneTwister(0), cell)
        # Non-collinear vectors so the system alpha=1-p, beta=p is fully determined.
        # Any ES2N proximity p forces (1-p)+p=1; since 0.4+0.7=1.1≠1, no p exists.
        x = Float32[1, 0, 2]
        h0 = Float32[0, 3, 1]

        (y_tuple, _) = cell((x, (h0,)), ps, NamedTuple())
        y, _ = y_tuple

        # h = alpha * I * h0 + beta * identity(I*x + 0*h0)
        #   = 0.4 * h0 + 0.7 * x
        @test y ≈ 0.4f0 .* h0 .+ 0.7f0 .* x

        # No single ES2N proximity p can reproduce this result:
        # matching requires alpha=1-p AND beta=p simultaneously → alpha+beta=1.
        @testset "unreachable by ES2N proximity p=$p" for p in 0.0f0:0.05f0:1.0f0
            es2n_result = (1.0f0 - p) .* h0 .+ p .* x
            @test !(y ≈ es2n_result)
        end
    end

    @testset "EuSNCell: forward-Euler update" begin
        @testset "state is kept when the activation term is zero" begin
            cell = EuSNCell(
                1 => 2,
                identity;
                leak_coefficient = 0.1,
                diffusion = 0.0,
                init_input = _W_ZZ,
                init_reservoir = _W_ZZ,
            )
            ps = initialparameters(MersenneTwister(0), cell)

            (y_tuple, _) = cell((Float32[0], (Float32[1, 2],)), ps, NamedTuple())
            y, (hcarry,) = y_tuple

            @test y ≈ Float32[1, 2]
            @test hcarry ≈ y
        end

        @testset "h + ε φ((W_r - W_rᵀ - γ I) h + W_in u)" begin
            cell = EuSNCell(
                2 => 2,
                identity;
                leak_coefficient = 0.5,
                diffusion = 0.25,
                init_input = _W_I,
                init_reservoir = (rng, m, n) -> Float32[0 1; 0 0],
            )
            ps = initialparameters(MersenneTwister(0), cell)

            x = Float32[0.5, -1]
            h0 = Float32[1, 2]
            (y_tuple, _) = cell((x, (h0,)), ps, NamedTuple())
            y, (hcarry,) = y_tuple

            expected = Float32[
                1 + 0.5 * (0.5 + (-0.25 * 1 + 1 * 2)),
                2 + 0.5 * (-1 + (-1 * 1 - 0.25 * 2)),
            ]
            @test y ≈ expected
            @test hcarry ≈ y
        end
    end

    @testset "EuSNCell: matches (W - Wᵀ - γI) h + b formula" begin
        for use_bias in (false, true)
            cell = EuSNCell(3 => 7; use_bias, diffusion = 0.3, leak_coefficient = 0.4)
            ps = initialparameters(MersenneTwister(5), cell)
            if use_bias
                ps = merge(ps, (; bias = rand(MersenneTwister(6), Float32, 7)))
            end
            x = rand(MersenneTwister(7), Float32, 3)
            h = rand(MersenneTwister(8), Float32, 7)
            (y, _), _ = cell((x, (h,)), ps, NamedTuple())
            W = ps.reservoir_matrix
            A = W .- transpose(W) .- 0.3f0 .* Matrix{Float32}(I, 7, 7)
            pre = ps.input_matrix * x .+ A * h
            use_bias && (pre = pre .+ ps.bias)
            @test y ≈ h .+ 0.4f0 .* tanh.(pre) rtol = 1.0f-5
        end
    end

    @testset "EuSNCell: bias is not absorbed by the recurrent term" begin
        cell = EuSNCell(
            1 => 1, identity; use_bias = true, diffusion = 1.0, leak_coefficient = 1.0,
            init_input = _W_ZZ, init_reservoir = (rng, m, n) -> Float32[1.0f8;;]
        )
        ps = initialparameters(MersenneTwister(0), cell)
        ps = merge(ps, (; bias = Float32[1]))
        (y, _), _ = cell((Float32[0], (Float32[1],)), ps, NamedTuple())
        @test y == Float32[1]
    end

    @testset "EuSN: the default initial state is zero" begin
        cell = EuSNCell(3 => 30)
        ps = initialparameters(MersenneTwister(0), cell)
        st = initialstates(MersenneTwister(0), cell)
        x = Float32[0.3, -0.2, 0.5]

        (y_default, _), _ = cell(x, ps, st)
        (y_zero, _), _ = cell((x, (zeros(Float32, 30, 1),)), ps, st)

        @test y_default == y_zero
        @test cell.init_state === zeros32
        @test EuSN(3, 30, 2).reservoir.cell.init_state === zeros32
    end

    @testset "ESNCell: numeric values in an abstractly typed carry" begin
        cell = ESNCell(
            1 => 1, identity;
            init_input = _W_I, init_reservoir = _W_ZZ,
            init_state = (rng, m, B) -> zeros(Float32, m),
            leak_coefficient = 0.5
        )
        ps = initialparameters(MersenneTwister(0), cell)
        st = initialstates(MersenneTwister(0), cell)
        x = Float32[2]

        for h in (Any[1.0f0], Real[1.0f0])
            (y, _), _ = cell((x, (h,)), ps, st)
            @test y == Float32[1.5]
            @test eltype(y) == Float32
        end

        cell_any = ESNCell(
            1 => 1, identity;
            init_input = (rng, m, n) -> Matrix{Any}(ones(Float32, m, n)),
            init_reservoir = (rng, m, n) -> Matrix{Any}(zeros(Float32, m, n)),
            init_state = (rng, m, B) -> Any[0.0f0],
            leak_coefficient = 0.5
        )
        ps_any = initialparameters(MersenneTwister(0), cell_any)
        st_any = initialstates(MersenneTwister(0), cell_any)
        (y_any, _), _ = cell_any(x, ps_any, st_any)
        @test y_any ≈ [1.0]
    end

    @testset "memory cells: coefficients follow the memory carry precision" begin
        x = Float32[2]
        h = Float32[1]
        m = BigFloat[1] .+ BigFloat(2)^-30
        cand = 2 + m[1]

        cell = ReservoirComputing.MemoryESNCell(
            (1, 1) => 1, identity;
            init_input = _W_I, init_reservoir = _W_ZZ, init_memory = _W_I,
            leak_coefficient = 0.1
        )
        ps = initialparameters(MersenneTwister(0), cell)
        st = initialstates(MersenneTwister(0), cell)
        (y, _), _ = cell((x, (h, m)), ps, st)
        expected = (1 - BigFloat(0.1)) * 1 + BigFloat(0.1) * cand
        @test eltype(y) == BigFloat
        @test isapprox(y[1], expected; rtol = BigFloat(10)^-20)

        rcell = ReservoirComputing.MemoryResESNCell(
            (1, 1) => 1, identity;
            init_input = _W_I, init_reservoir = _W_ZZ, init_memory = _W_I,
            init_orthogonal = _W_I, alpha = 0.3, beta = 0.1
        )
        rps = initialparameters(MersenneTwister(0), rcell)
        rst = initialstates(MersenneTwister(0), rcell)
        (ry, _), _ = rcell((x, (h, m)), rps, rst)
        rexpected = BigFloat(0.3) * 1 + BigFloat(0.1) * cand
        @test eltype(ry) == BigFloat
        @test isapprox(ry[1], rexpected; rtol = BigFloat(10)^-20)
    end

    @testset "integer input and carry follow the weight eltype" begin
        cell = ESNCell(
            1 => 1, identity;
            init_input = _W_I, init_reservoir = _W_ZZ, leak_coefficient = 1.0
        )
        ps = initialparameters(MersenneTwister(0), cell)
        st = initialstates(MersenneTwister(0), cell)
        (y, _), _ = cell(([2], ([1],)), ps, st)
        @test y == Float32[2]
        @test eltype(y) == Float32
    end

    @testset "ESNCell: exact arithmetic domains" begin
        for (x, h, leak, expected) in (
                ([7 // 5], [2 // 7], 2 // 3, [36 // 35]),
                ([2^53 + 1], [0], 1, [2^53 + 1]),
                ([2], [1], 0.5, [1.5]),
                ([2], [1], [0.5], [1.5;;]),
                ([2^53 + 1], [0], [1], [2^53 + 1;;]),
            )
            cell = ESNCell(1 => 1, identity; leak_coefficient = leak)
            ps = (; input_matrix = ones(Int, 1, 1), reservoir_matrix = zeros(Int, 1, 1))
            (y, _), _ = cell((x, (h,)), ps, NamedTuple())
            @test y == expected
            @test eltype(y) === eltype(expected)
        end
    end

    @testset "ESNCell preserves a rational carry coefficient with Float32 weights" begin
        leak = 1 - 1 // 2^26
        cell = ESNCell(1 => 1, identity; leak_coefficient = leak)
        ps = (; input_matrix = zeros(Float32, 1, 1), reservoir_matrix = zeros(Float32, 1, 1))
        for input in ([0 // 1], Float32[0])
            (y, _), _ = cell((input, ([2^26 // 1],)), ps, NamedTuple())
            @test only(y) === 1.0f0

            for vector_leak in ([leak], Real[leak])
                vector_cell = ESNCell(1 => 1, identity; leak_coefficient = vector_leak)
                (vector_y, _), _ = vector_cell((input, ([2^26 // 1],)), ps, NamedTuple())
                @test vector_y == Float32[1;;]
                @test eltype(vector_y) === Float32
            end
        end
    end

    @testset "ESNCell scales large rational carries in floating-point arithmetic" begin
        cell = ESNCell(1 => 1, identity; leak_coefficient = 1 // 3)
        ps = (; input_matrix = zeros(Float32, 1, 1), reservoir_matrix = zeros(Float32, 1, 1))
        (y, _), _ = cell(([0 // 1], ([typemax(Int) // 1],)), ps, NamedTuple())
        @test only(y) === Float32(2 // 3) * Float32(typemax(Int))
    end

    @testset "ResESNCell accepts negative scaling with an unsigned reservoir" begin
        cell = ResESNCell(1 => 1, identity; alpha = -1, beta = 1)
        ps = (;
            input_matrix = ones(Int, 1, 1), reservoir_matrix = zeros(UInt, 1, 1),
            orthogonal_matrix = ones(Int, 1, 1),
        )
        (y, _), _ = cell(([2], ([1],)), ps, NamedTuple())
        @test y == [1]
        for input in ([0], UInt[0], [-2])
            @testset "input $input" begin
                (output, _), _ = cell((input, ([1],)), ps, NamedTuple())
                @test eltype(output) <: Signed
                @test only(output) == Int(only(input)) - 1
            end
        end
    end

    @testset "ResESNCell keeps mixed integer products widened across steps" begin
        cell = ResESNCell(1 => 1, identity; alpha = -1, beta = 1)
        ps = (;
            input_matrix = UInt8[16;;], reservoir_matrix = UInt8[0;;],
            orthogonal_matrix = Int8[1;;],
        )
        (first_output, carry), st = cell((UInt8[16], (Int8[0],)), ps, NamedTuple())
        (second_output, _), _ = cell((UInt8[16], carry), ps, st)
        @test only(first_output) == 256
        @test iszero(only(second_output))
    end

    @testset "ResESNCell preserves the sign of an unsigned dot product" begin
        weight = typemax(UInt8)
        large_input_dim = typemax(Int32) ÷ Int(weight)^2 + 1
        for input_dim in (1, large_input_dim)
            cell = ResESNCell(input_dim => 1, sign; alpha = -1, beta = 1)
            ps = (;
                input_matrix = fill(weight, 1, input_dim), reservoir_matrix = UInt8[0;;],
                orthogonal_matrix = Int16[1;;],
            )
            (y, _), _ = cell((fill(weight, input_dim), (Int16[0],)), ps, NamedTuple())
            @test only(y) == 1
        end
    end

    @testset "ResESNCell uses signed bias with unsigned weights and negative beta" begin
        cell = ResESNCell(1 => 1, identity; alpha = 0, beta = -1, use_bias = true)
        ps = (;
            input_matrix = UInt[0;;], reservoir_matrix = UInt[0;;],
            orthogonal_matrix = UInt[0;;], bias = [-1],
        )
        (y, _), _ = cell((UInt[0], (UInt[0],)), ps, NamedTuple())
        @test only(y) == 1
    end

    @testset "ResESNCell preserves integer dot products with floating bias" begin
        cell = ResESNCell(2 => 1, identity; alpha = -1, beta = 1, use_bias = true)
        ps = (;
            input_matrix = [1 -1], reservoir_matrix = UInt8[0;;],
            orthogonal_matrix = [1;;], bias = Float32[0],
        )
        (y, _), _ = cell(([2^24 + 1, 2^24], ([0],)), ps, NamedTuple())
        @test only(y) === 1.0f0
    end

    @testset "ResESNCell preserves fractional values in abstract carries" begin
        cell = ResESNCell(1 => 1, identity; alpha = -1, beta = 1)
        ps = (;
            input_matrix = [0;;], reservoir_matrix = UInt8[0;;],
            orthogonal_matrix = [1;;],
        )
        (y, _), _ = cell(([0], (Real[0.5],)), ps, NamedTuple())
        @test only(y) === -0.5
    end

    @testset "integer input with fractional leak follows Float32 weights" begin
        cell = ESNCell(1 => 1, identity; leak_coefficient = 0.5)
        ps = (; input_matrix = ones(Float32, 1, 1), reservoir_matrix = zeros(Float32, 1, 1))
        (y, _), _ = cell(([2], ([1],)), ps, NamedTuple())
        @test y == Float32[1.5]
        @test eltype(y) === Float32
    end

    @testset "all cell coefficients preserve exact domains" begin
        for (constructor, dims, coefficients) in (
                (ESNCell, 1 => 1, (; leak_coefficient = 1)),
                (ES2NCell, 1 => 1, (; proximity = 1)),
                (ResESNCell, 1 => 1, (; alpha = 0, beta = 1)),
                (EuSNCell, 1 => 1, (; leak_coefficient = 1, diffusion = 0)),
                (EIESNCell, 1 => 1, (; exc_recurrence_scale = 1, inh_recurrence_scale = 0, exc_output_scale = 1, inh_output_scale = 0)),
                (AdditiveEIESNCell, 1 => 1, (; exc_recurrence_scale = 1, inh_recurrence_scale = 0, exc_output_scale = 1, inh_output_scale = 0)),
                (ReservoirComputing.MemoryESNCell, (1, 1) => 1, (; leak_coefficient = 1)),
                (ReservoirComputing.MemoryResESNCell, (1, 1) => 1, (; alpha = 0, beta = 1)),
            )
            @testset "$constructor" begin
                cell = constructor(dims, identity; use_bias = false, coefficients...)
                for value in (2^53 + 1, 7 // 5, 2.0f0, 2.0)
                    T = typeof(value)
                    ps = (;
                        input_matrix = ones(T, 1, 1), reservoir_matrix = zeros(T, 1, 1),
                        orthogonal_matrix = ones(T, 1, 1), memory_matrix = zeros(T, 1, 1),
                    )
                    carry = dims.first isa Tuple ? (T[0], T[0]) : (T[0],)
                    (y, _), _ = @inferred cell((T[value], carry), ps, NamedTuple())
                    @test y == [value]
                    @test eltype(y) === T
                end
                for key in keys(coefficients)
                    fractional = merge(coefficients, NamedTuple{(key,)}((0.5,)))
                    fractional_cell = constructor(dims, identity; use_bias = false, fractional...)
                    ps = (;
                        input_matrix = ones(Int, 1, 1), reservoir_matrix = zeros(Int, 1, 1),
                        orthogonal_matrix = ones(Int, 1, 1), memory_matrix = zeros(Int, 1, 1),
                    )
                    carry = dims.first isa Tuple ? ([0], [0]) : ([0],)
                    (y, _), _ = fractional_cell(([2], carry), ps, NamedTuple())
                    @test eltype(y) === Float64
                end
            end
        end
    end

    @testset "full cell calls are inferred" begin
        for T in (Float32, Float64)
            w = (rng, m, n) -> ones(T, m, n)
            z = (rng, m, n) -> zeros(T, m, n)
            x = T[2]
            h = T[1]
            cell = ESNCell(1 => 1, identity; init_input = w, init_reservoir = z, leak_coefficient = 0.5)
            ps = initialparameters(MersenneTwister(0), cell)
            st = initialstates(MersenneTwister(0), cell)
            @test @inferred(cell((x, (h,)), ps, st))[1][1] isa Vector{T}
            mcell = ReservoirComputing.MemoryESNCell(
                (1, 1) => 1, identity;
                init_input = w, init_reservoir = z, init_memory = w, leak_coefficient = 0.5
            )
            mps = initialparameters(MersenneTwister(0), mcell)
            mst = initialstates(MersenneTwister(0), mcell)
            @test @inferred(mcell((x, (h, h)), mps, mst))[1][1] isa Vector{T}
        end
    end

    @testset "cell element type helper is inferred" begin
        f = ReservoirComputing.__cell_eltype
        @test @inferred(f((0.5,), Float32[1], Float32[1])) === Float32
        @test @inferred(f((0.5,), [1], Float32[1])) === Float32
        @test @inferred(f((1,), [1], [1])) === Int
        @test @inferred(f((0.5,), Float32[1], BigFloat[1])) === BigFloat
        @test f((0.5,), Float32[1], Any[1.0f0]) === Float32
        @test f((1,), Any[1.0f0], Real[1.0f0]) === Float64
        @test f((1.0,), [1], [1]) === Int
        @test f((0.5,), [1], [1]) === Float64
        @test f((1, 0.5), [1], [1]) === Float64
        @test f(([1, 1],), [1], [1]) === Int
        @test f(([1, 0.5],), [1], [1]) === Float64
        @test @inferred(f((2 // 3,), [7 // 5], [2 // 7])) === Rational{Int}
    end

end
