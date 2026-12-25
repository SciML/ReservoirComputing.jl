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

    @testset "ESNCell: output feedback" begin
        @test_throws ArgumentError ESNCell(3 => 5; use_feedback = true)
        @test_throws ArgumentError ESNCell(3 => 5; use_feedback = false, feedback_dims = -1)

        cell = ESNCell(
            3 => 3, identity;
            use_bias = False(),
            use_feedback = true,
            feedback_dims = 3,
            leak_coefficient = 1.0,
            init_input = _W_I,
            init_reservoir = _W_ZZ,
            init_feedback = _W_I,
            init_state = _Z32,
        )
        @test cell isa ESNCell
        ps = initialparameters(MersenneTwister(0), cell)
        @test size(ps.feedback_matrix) == (3, 3)
        shown = sprint(show, cell)
        @test occursin("use_feedback=true", shown)
        @test occursin("feedback_dims=3", shown)
        @test !occursin("use_feedback", sprint(show, ESNCell(3 => 5)))

        input_vec = Float32[1, 2, 3]
        feedback_vec = Float32[4, 5, 6]
        hidden0 = zeros(Float32, 3)
        (step_output, _) = cell(((input_vec, feedback_vec), (hidden0,)), ps, NamedTuple())
        next_state, (next_carry,) = step_output
        @test next_state ≈ input_vec .+ feedback_vec
        @test next_carry ≈ next_state

        @test_throws ArgumentError cell((input_vec, (hidden0,)), ps, NamedTuple())

        cell_off = ESNCell(
            3 => 3, identity;
            use_bias = False(),
            init_input = _W_I,
            init_reservoir = _W_ZZ,
            init_state = _Z32,
        )
        ps_off = initialparameters(MersenneTwister(0), cell_off)
        @test !haskey(ps_off, :feedback_matrix)
        @test_throws ArgumentError cell_off(((input_vec, feedback_vec), (hidden0,)), ps_off, NamedTuple())
    end

    @testset "ESNCell: batched output feedback" begin
        cell = ESNCell(
            1 => 1, identity; use_bias = true, use_feedback = true,
            feedback_dims = 1, leak_coefficient = 0.5f0, init_state = init_state3
        )
        ps = (
            input_matrix = fill(2.0f0, 1, 1),
            reservoir_matrix = fill(3.0f0, 1, 1),
            feedback_matrix = fill(-2.0f0, 1, 1),
            bias = Float32[1],
        )
        st = initialstates(MersenneTwister(0), cell)
        driving = Float32[2 -1]
        feedback = Float32[4 7]
        (hidden, carry), st_next = cell((driving, feedback), ps, st)
        @test hidden == Float32[-1.5 -7.5]
        @test carry == (hidden,)
        @test first(first(cell(((driving, feedback), carry), ps, st_next))) ==
            Float32[-4.5 -22.5]

        singleton_feedback = feedback[:, 1:1]
        @test_throws DimensionMismatch cell((driving, singleton_feedback), ps, st)
        @test_throws DimensionMismatch cell(((driving, singleton_feedback), carry), ps, st_next)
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

end
