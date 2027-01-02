"""
    rand_sparse([rng], [T], dims...;
        radius=1.0, sparsity=0.1, std=1.0, return_sparse=false)

Create and return a random sparse reservoir matrix.
The matrix will be of size specified by `dims`, with specified `sparsity`
and scaled spectral radius according to `radius`.

Every column keeps at least one nonzero entry, whatever the size and `sparsity`, so
the matrix is never all zero and can be scaled to `radius`.

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `radius`: The desired spectral radius of the reservoir.
    Defaults to 1.0.
  - `sparsity`: Fraction of nonzero entries in each column of the reservoir matrix.
    Each column has about `sparsity * n` nonzero entries for an `n`-by-`n` matrix and
    never fewer than one, so reservoirs with `n < 1 / sparsity` get a single nonzero
    entry per column. Defaults to 0.1.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.

## Examples

Changing the sparsity:

```jldoctest randsparse
julia> rng = MersenneTwister(123);

julia> sparse_matrix = rand_sparse(rng, 5, 5; sparsity = 0.2);

julia> dense_matrix = rand_sparse(rng, 5, 5; sparsity = 0.8);

julia> size(sparse_matrix) == size(dense_matrix) == (5, 5) &&
       count(!iszero, sparse_matrix) < count(!iszero, dense_matrix)
true
```

Small reservoirs keep one nonzero entry per column:

```jldoctest randsparse
julia> small_matrix = rand_sparse(MersenneTwister(123), 5, 5);

julia> all(==(1), count(!iszero, small_matrix; dims = 1))
true
```

Returning a sparse matrix:

```jldoctest randsparse
julia> using SparseArrays

julia> res_matrix = rand_sparse(MersenneTwister(123), 5, 5;
           sparsity = 0.4, return_sparse = true);

julia> res_matrix isa SparseMatrixCSC{Float32} && size(res_matrix) == (5, 5)
true
```
"""
function rand_sparse(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        radius::Number = T(1.0), sparsity::Number = T(0.1), std::Number = T(1.0),
        return_sparse::Bool = false
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    lcl_sparsity = T(1) - sparsity #consistency with current implementations
    reservoir_matrix = __sparse_init(rng, T, dims...; sparsity = lcl_sparsity, std = std)
    reservoir_matrix = scale_radius!(reservoir_matrix, T(radius))
    check_inf_nan(reservoir_matrix)
    # Keep the precompiled ESN setup independent of sparse extension methods.
    return_sparse || return return_init_as(Val(false), reservoir_matrix)
    return Base.invokelatest(return_init_as, Val(true), reservoir_matrix)
end

@doc raw"""
    small_world([rng], [T], dims...;
        num_neighbors, rewiring_probability, radius=1.0, return_sparse=false)

Create a reservoir whose connection topology follows the Watts-Strogatz small-world
model. The initial ring lattice connects every node to `num_neighbors` neighbours;
each clockwise edge is then rewired with probability `rewiring_probability`.
Connection weights are sampled uniformly from ``[-1, 1]`` before the matrix is
scaled to the requested spectral radius.

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `num_neighbors`: Even number of neighbours for each node in the initial ring
    lattice. It must be at least two and smaller than the number of nodes.
  - `rewiring_probability`: Probability in `[0, 1]` of rewiring each clockwise
    lattice edge.
  - `radius`: Desired spectral radius of the reservoir. Defaults to 1.0.
  - `return_sparse`: Flag for returning a `sparse` matrix. `true` requires
    `SparseArrays` to be loaded. Default is `false`.

## Examples

Create a ring lattice by disabling rewiring:

```jldoctest smallworld
julia> reservoir_matrix = small_world(MersenneTwister(123), 5, 5;
           num_neighbors = 2, rewiring_probability = 0.0);

julia> all(==(2), count(!iszero, reservoir_matrix; dims = 1))
true
```

Request a sparse reservoir matrix:

```jldoctest smallworld
julia> reservoir_matrix = small_world(MersenneTwister(123), 5, 5;
           num_neighbors = 2, rewiring_probability = 0.5, return_sparse = true);

julia> reservoir_matrix isa SparseMatrixCSC{Float32} && size(reservoir_matrix) == (5, 5)
true
```
"""
function small_world(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        num_neighbors::Integer,
        rewiring_probability::Real,
        radius::Real = one(T),
        return_sparse::Bool = false
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    num_nodes = first(dims)

    2 <= num_neighbors < num_nodes || throw(
        ArgumentError(
            "num_neighbors must be at least two and smaller than the number of nodes " *
                "(got num_neighbors=$(num_neighbors), num_nodes=$(num_nodes))"
        )
    )
    iseven(num_neighbors) || throw(
        ArgumentError("num_neighbors must be even, got $(num_neighbors)")
    )
    zero(rewiring_probability) <= rewiring_probability <= one(rewiring_probability) || throw(
        ArgumentError(
            "rewiring_probability must be between zero and one, got $(rewiring_probability)"
        )
    )

    adjacency_matrix = falses(num_nodes, num_nodes)
    half_neighbors = num_neighbors ÷ 2
    for current_node in 1:num_nodes, offset in 1:half_neighbors
        neighbor_node = mod1(current_node + offset, num_nodes)
        adjacency_matrix[current_node, neighbor_node] = true
        adjacency_matrix[neighbor_node, current_node] = true
    end

    for current_node in 1:num_nodes, offset in 1:half_neighbors
        neighbor_node = mod1(current_node + offset, num_nodes)
        if rand(rng) < rewiring_probability
            potential_new_neighbors = findall(
                candidate -> candidate != current_node && !adjacency_matrix[current_node, candidate],
                1:num_nodes,
            )
            isempty(potential_new_neighbors) && continue
            new_neighbor_node = rand(rng, potential_new_neighbors)
            adjacency_matrix[current_node, neighbor_node] = false
            adjacency_matrix[neighbor_node, current_node] = false
            adjacency_matrix[current_node, new_neighbor_node] = true
            adjacency_matrix[new_neighbor_node, current_node] = true
        end
    end

    weights = T(2) .* DeviceAgnostic.rand(rng, T, num_nodes, num_nodes) .- T(1)
    weights = ifelse.(iszero.(weights), eps(T), weights)
    reservoir_matrix = weights .* adjacency_matrix
    reservoir_matrix = scale_radius!(reservoir_matrix, radius)
    check_inf_nan(reservoir_matrix)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    scale_free([rng], [T], dims...;
        initial_nodes, attachments, radius=1.0, return_sparse=false)

Create a reservoir whose undirected connection topology follows the
Barabási-Albert preferential-attachment model. The network starts with a complete
graph of `initial_nodes` nodes. Each remaining node connects to `attachments`
different existing nodes, sampled with probability proportional to their degree.
Connection weights are sampled uniformly from ``[-1, 1]`` before the matrix is
scaled to the requested spectral radius.

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Real floating-point type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `initial_nodes`: Number of nodes in the initial complete graph. It must be at
    least two and no larger than the total number of nodes.
  - `attachments`: Number of existing nodes that each new node connects to. It
    must be positive and no larger than `initial_nodes`.
  - `radius`: Desired spectral radius of the reservoir. Defaults to 1.0.
  - `return_sparse`: Flag for returning a `sparse` matrix. `true` requires
    `SparseArrays` to be loaded. Default is `false`.

## References

Barabási, A.-L. and Albert, R. (1999). Emergence of scaling in random networks.
*Science*, 286(5439), 509-512. [doi:10.1126/science.286.5439.509](https://doi.org/10.1126/science.286.5439.509)

## Examples

Create a scale-free reservoir:

```jldoctest scalefree
julia> reservoir_matrix = scale_free(MersenneTwister(123), 8, 8;
           initial_nodes = 3, attachments = 2);

julia> size(reservoir_matrix) == (8, 8) &&
       (reservoir_matrix .!= 0) == transpose(reservoir_matrix .!= 0)
true
```

Request a sparse reservoir matrix:

```jldoctest scalefree
julia> reservoir_matrix = scale_free(MersenneTwister(123), 8, 8;
           initial_nodes = 3, attachments = 2, return_sparse = true);

julia> reservoir_matrix isa SparseMatrixCSC{Float32} && size(reservoir_matrix) == (8, 8)
true
```
"""
function scale_free(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        initial_nodes::Integer,
        attachments::Integer,
        radius = one(T),
        return_sparse::Bool = false
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    num_nodes = first(dims)

    T <: AbstractFloat || throw(
        ArgumentError("scale_free requires a real floating-point element type, got $T")
    )
    radius isa Real || throw(ArgumentError("radius must be real, got $(typeof(radius))"))
    isfinite(radius) || throw(
        ArgumentError("radius must be finite, got $radius")
    )
    radius >= zero(radius) || throw(
        ArgumentError("radius must be nonnegative, got $radius")
    )
    converted_radius = T(radius)
    isfinite(converted_radius) || throw(
        ArgumentError("radius must be finite after conversion to $T, got $radius")
    )
    radius > zero(radius) && iszero(converted_radius) && throw(
        ArgumentError("positive radius $radius rounds to zero after conversion to $T")
    )

    2 <= initial_nodes <= num_nodes || throw(
        ArgumentError(
            "initial_nodes must be at least two and no larger than the number of nodes " *
                "(got initial_nodes=$(initial_nodes), num_nodes=$(num_nodes))"
        )
    )
    1 <= attachments <= initial_nodes || throw(
        ArgumentError(
            "attachments must be positive and no larger than initial_nodes " *
                "(got attachments=$(attachments), initial_nodes=$(initial_nodes))"
        )
    )

    adjacency_matrix = falses(num_nodes, num_nodes)
    degrees = zeros(Int, num_nodes)
    for first_node in 1:(initial_nodes - 1), second_node in (first_node + 1):initial_nodes
        adjacency_matrix[first_node, second_node] = true
        adjacency_matrix[second_node, first_node] = true
        degrees[first_node] += 1
        degrees[second_node] += 1
    end

    for new_node in (initial_nodes + 1):num_nodes
        selected_nodes = falses(new_node - 1)
        for _ in 1:attachments
            available_degree = sum(
                node -> selected_nodes[node] ? 0 : degrees[node], 1:(new_node - 1)
            )
            draw = rand(rng, 1:available_degree)
            cumulative_degree = 0
            selected_node = 0
            for existing_node in 1:(new_node - 1)
                selected_nodes[existing_node] && continue
                cumulative_degree += degrees[existing_node]
                if draw <= cumulative_degree
                    selected_node = existing_node
                    break
                end
            end

            adjacency_matrix[new_node, selected_node] = true
            adjacency_matrix[selected_node, new_node] = true
            selected_nodes[selected_node] = true
            degrees[new_node] += 1
            degrees[selected_node] += 1
        end
    end

    working_type = promote_type(T, Float64)
    target_radius = working_type(converted_radius)
    radius_tolerance = sqrt(eps(T))
    max_weight_attempts = 100

    reservoir_matrix = zeros(T, num_nodes, num_nodes)
    accepted = false
    for _ in 1:max_weight_attempts
        weights = T(2) .* DeviceAgnostic.rand(rng, T, num_nodes, num_nodes) .- T(1)
        weights = ifelse.(iszero.(weights), eps(T), weights)
        reservoir_matrix .= weights .* adjacency_matrix

        if iszero(converted_radius)
            fill!(reservoir_matrix, zero(T))
            accepted = true
            break
        end

        spectral_radius = maximum(abs, eigvals(working_type.(reservoir_matrix)))
        (!isfinite(spectral_radius) || iszero(spectral_radius)) && continue
        reservoir_matrix .*= T(target_radius / spectral_radius)
        any(!isfinite, reservoir_matrix) && continue
        (reservoir_matrix .!= 0) == adjacency_matrix || continue

        normalized_matrix = working_type.(reservoir_matrix) ./ target_radius
        realized_radius = maximum(abs, eigvals(normalized_matrix))
        if isapprox(
                realized_radius, one(working_type);
                rtol = radius_tolerance,
                atol = zero(working_type)
            )
            accepted = true
            break
        end
    end

    accepted || throw(
        ArgumentError(
            "could not generate weights with spectral radius $converted_radius after " *
                "$max_weight_attempts attempts; use a wider floating-point element type"
        )
    )
    check_inf_nan(reservoir_matrix)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

"""
    rand_hyper([rng], [T], dims...;
        poincare_dim=2, disk_radius=0.99, top_k=0, sigma=1.0, radius=1.0, return_sparse=false)

Create a hyperbolic embedding reservoir matrix using the HYPER construction
as described in [Singh2025HypER](@cite).

This initializer samples reservoir nodes in a Poincaré ball of dimension `poincare_dim`,
computes geometry-aware kernel weights, optionally sparsifies the rows to keep
the top `top_k` connections, and scales the spectral radius to `radius`.

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `poincare_dim`: Dimension of the Poincaré ball.
    Default is 2
  - `disk_radius`: Maximum Euclidean radius of nodes in the Poincaré ball.
    Default is 0.99
  - `top_k`: Number of largest entries to keep per row (integer).
    Default is 0
  - `sigma`: Kernel width controlling decay of weights based on hyperbolic distance.
    Default is 1.0
  - `radius`: Target spectral radius after scaling.
    Default is 1.0
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false` 

## Examples

Default call:

```jldoctest randhyper
julia> rng = MersenneTwister(123);

julia> dense_matrix = rand_hyper(rng, 5, 5; top_k=2);

julia> sparse_matrix = rand_hyper(MersenneTwister(123), 5, 5;
           top_k=2, return_sparse=true);

julia> size(dense_matrix) == size(sparse_matrix) == (5, 5) &&
       all(count(!iszero, dense_matrix[i, :]) <= 2 for i in axes(dense_matrix, 1)) &&
       sparse_matrix isa SparseMatrixCSC{Float32}
true
```
"""
function rand_hyper(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        poincare_dim::Int = 2,
        disk_radius::Number = T(0.99),
        top_k::Integer = 0,
        sigma::Number = T(1.0),
        radius::Number = T(1.0),
        return_sparse::Bool = false
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    N = dims[1]
    eps = T(1.0e-12)

    P = sample_poincare_points(rng, T, N, poincare_dim; disk_radius = disk_radius)
    D = zeros(T, N, N)
    for i in 1:N
        pi = view(P, i, :)
        for j in 1:N
            i == j && continue
            pj = view(P, j, :)
            D[i, j] = hyperbolic_distance_poincare(pi, pj)
        end
    end
    W = exp.(-D ./ max(sigma, eps))
    @inbounds for i in 1:N
        W[i, i] = zero(T)
    end
    W = topk_row_sparsify(W, top_k)
    W = scale_radius!(W, T(radius))
    check_inf_nan(W)

    return return_init_as(Val(return_sparse), W)
end

function hyperbolic_distance_poincare(pi::AbstractVector{T}, pj::AbstractVector{T}) where {T}
    eps = T(1.0e-12)

    norm_pi2 = sum(abs2, pi)
    norm_pj2 = sum(abs2, pj)
    diff2 = sum(abs2, pi .- pj)
    denom = max(eps, (1 - norm_pi2) * (1 - norm_pj2))
    arg = max(1 + 2 * diff2 / denom, T(1 + eps))
    return acosh(arg)
end

function sample_poincare_points(
        rng::AbstractRNG,
        ::Type{T},
        N::Integer,
        poincare_dim::Integer;
        disk_radius::Number = T(0.99)
    ) where {T}
    P = zeros(T, N, poincare_dim)
    R_max = 2 * atanh(disk_radius)
    for i in 1:N
        v = randn(rng, T, poincare_dim)
        v /= norm(v)
        rho = rand(rng) * R_max
        r = tanh(rho / 2)
        P[i, :] .= r .* v
    end
    return P
end

function topk_row_sparsify(W::AbstractMatrix{T}, top_k::Integer) where {T}
    N = size(W, 1)
    if !(0 < top_k < N)
        return W
    end
    W_sparse = zeros(T, size(W))
    for i in 1:N
        row = W[i, :]
        idx = partialsortperm(abs.(row), (N - top_k + 1):N; rev = false)
        W_sparse[i, idx] = row[idx]
    end
    return W_sparse
end

"""
    pseudo_svd([rng], [T], dims...;
        max_value=1.0, sparsity=0.1, sorted=true, reverse_sort=false,
        return_sparse=false)

Returns an initializer to build a sparse reservoir matrix with the given
`sparsity` by using a pseudo-SVD approach as described in [Yang2018](@cite).

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `max_value`: The maximum absolute value of elements in the matrix.
    Default is 1.0
  - `sparsity`: Threshold on the ratio of nonzero to zero entries of the matrix.
    Random rotations are applied to the diagonal matrix until
    `count(!iszero, W) / count(iszero, W) > sparsity`, so the fraction of nonzero
    entries ends up slightly above `sparsity / (1 + sparsity)` (for example, about
    9% for `0.1`, and about 37.5% for `0.6`). Default is 0.1
  - `sorted`: A boolean indicating whether to sort the singular values before
    creating the diagonal matrix. Default is `true`.
  - `reverse_sort`: A boolean indicating whether to reverse the sorted
    singular values. Default is `false`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `return_diag`: flag for returning a `Diagonal` matrix. If both `return_diag`
    and `return_sparse` are set to `true` priority is given to `return_diag`.
    Default is `false`.

## Examples

Default call:

```jldoctest psvd
julia> res_matrix = pseudo_svd(5, 5)
5×5 Matrix{Float32}:
 0.306998  0.0       0.0       0.0       0.0
 0.0       0.325977  0.0       0.0       0.0
 0.0       0.0       0.549051  0.0       0.0
 0.0       0.0       0.0       0.726199  0.0
 0.0       0.0       0.0       0.0       1.0
```

With reversed sorting:

```jldoctest psvd
julia> pseudo_svd(5, 5; reverse_sort = true)
5×5 Matrix{Float32}:
 1.0  0.0       0.0       0.0       0.0
 0.0  0.726199  0.0       0.0       0.0
 0.0  0.0       0.549051  0.0       0.0
 0.0  0.0       0.0       0.325977  0.0
 0.0  0.0       0.0       0.0       0.306998
```

With no sorting

```jldoctest psvd
julia> pseudo_svd(5, 5; sorted = false)
5×5 Matrix{Float32}:
 0.726199  0.0       0.0       0.0       0.0
 0.0       0.325977  0.0       0.0       0.0
 0.0       0.0       0.306998  0.0       0.0
 0.0       0.0       0.0       0.549051  0.0
 0.0       0.0       0.0       0.0       0.788919
```

Returning as a `Diagonal` or a `sparse` matrix:

```jldoctest psvd
julia> diagonal_matrix = pseudo_svd(5, 5; return_diag = true);

julia> sparse_matrix = pseudo_svd(5, 5; return_sparse = true);

julia> diagonal_matrix isa Diagonal{Float32} && sparse_matrix isa SparseMatrixCSC{Float32} && size(diagonal_matrix) == size(sparse_matrix) == (5, 5)
true
```
"""
function pseudo_svd(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        max_value::Number = T(1),
        sparsity::Number = 0.1f0,
        sorted::Bool = true,
        reverse_sort::Bool = false,
        return_sparse::Bool = false,
        return_diag::Bool = false
    ) where {T <: Number}
    isempty(dims) && throw(ArgumentError("expected at least one dimension, got none"))
    length(dims) == 1 || check_res_size(dims...)
    res_dim = Int(dims[1])

    reservoir_matrix = create_diag(
        rng, T, res_dim, T(max_value);
        sorted = sorted, reverse_sort = reverse_sort
    )

    tmp = get_sparsity(reservoir_matrix, res_dim)
    while tmp <= sparsity
        i = rand_range(rng, res_dim)
        j = rand_range(rng, res_dim)
        θ = DeviceAgnostic.rand(rng, T) * T(2) .- T(1)
        if i != j
            reservoir_matrix = reservoir_matrix * create_qmatrix(rng, T, res_dim, i, j, θ)
        end
        tmp = get_sparsity(reservoir_matrix, res_dim)
    end
    check_inf_nan(reservoir_matrix)

    if return_diag
        return Diagonal(diag(reservoir_matrix))
    else
        return return_init_as(Val(return_sparse), reservoir_matrix)
    end
end

rand_range(rng::AbstractRNG, n::Integer) = rand(rng, 1:n)

function get_sparsity(reservoir_matrix::AbstractMatrix, res_dim::Integer)
    num_notzeros = count(!iszero, reservoir_matrix)
    num_zeros = res_dim * res_dim - num_notzeros
    return num_notzeros / num_zeros
end

function create_diag(
        rng::AbstractRNG, ::Type{T}, res_dim::Integer, max_value::Number;
        sorted::Bool = true, reverse_sort::Bool = false
    ) where {T <: Number}
    diag_matrix = DeviceAgnostic.rand(rng, T, Int(res_dim)) .* T(max_value)

    if sorted
        sort!(diag_matrix)
        if reverse_sort
            reverse!(diag_matrix)
            diag_matrix[1] = T(max_value)
        else
            diag_matrix[end] = T(max_value)
        end
    end

    full_diag = DeviceAgnostic.zeros(rng, T, Int(res_dim), Int(res_dim))
    @inbounds for i in 1:res_dim
        full_diag[i, i] = diag_matrix[i]
    end
    return full_diag
end

function create_qmatrix(
        rng::AbstractRNG, ::Type{T}, n::Integer,
        i::Integer, j::Integer, θ::Number
    ) where {T <: Number}
    Q = DeviceAgnostic.zeros(rng, T, Int(n), Int(n))
    @inbounds for k in 1:n
        Q[k, k] = one(T)
    end
    c = cos(T(θ))
    s = sin(T(θ))
    @inbounds begin
        Q[i, i] = c
        Q[j, j] = c
        Q[i, j] = -s
        Q[j, i] = s
    end
    return Q
end

"""
    chaotic_init([rng], [T], dims...;
        extra_edge_probability=T(0.1), radius=one(T),
        return_sparse=false)

Construct a chaotic reservoir matrix using a digital chaotic system [Xie2024](@cite).

The matrix topology is derived from a strongly connected adjacency
matrix based on a digital chaotic system operating at finite precision.
If the requested matrix order does not exactly match a valid order the
closest valid order is used.

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `extra_edge_probability`: Probability of adding extra random edges in
    the adjacency matrix to enhance connectivity. Default is 0.1.
  - `radius`: The target spectral radius for the
    reservoir matrix. Default is one.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.

## Examples

```jldoctest
julia> res_matrix = @test_logs (:warn, r"Adjusting reservoir matrix order") chaotic_init(8, 8);

julia> size(res_matrix)
(4, 4)
```
"""
function chaotic_init(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        extra_edge_probability::Real = T(0.1f0), radius::Real = one(T),
        return_sparse::Bool = false
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    requested_order = first(dims)
    if length(dims) > 1 && dims[2] != requested_order
        @warn """\n
            Using dims[1] = $requested_order for the chaotic reservoir matrix order.\n
        """
    end
    d_estimate = log2(requested_order) / 2
    d_floor = max(floor(Int, d_estimate), 1)
    d_ceil = ceil(Int, d_estimate)
    candidate_order_floor = 2^(2 * d_floor)
    candidate_order_ceil = 2^(2 * d_ceil)
    chosen_bit_precision = abs(candidate_order_floor - requested_order) <=
        abs(candidate_order_ceil - requested_order) ? d_floor : d_ceil
    actual_matrix_order = 2^(2 * chosen_bit_precision)
    if actual_matrix_order != requested_order
        @warn """\n
            Adjusting reservoir matrix order:
                from $requested_order (requested) to $actual_matrix_order
            based on computed bit precision = $chosen_bit_precision. \n
        """
    end

    random_weight_matrix = T(2) * rand(rng, T, actual_matrix_order, actual_matrix_order) .-
        T(1)
    adjacency_matrix = digital_chaotic_adjacency(
        rng, chosen_bit_precision; extra_edge_probability = extra_edge_probability
    )
    reservoir_matrix = random_weight_matrix .* adjacency_matrix
    current_spectral_radius = maximum(abs, eigvals(reservoir_matrix))
    if current_spectral_radius != 0
        reservoir_matrix .*= float(radius) / current_spectral_radius
    end
    check_inf_nan(reservoir_matrix)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

function digital_chaotic_adjacency(
        rng::AbstractRNG, bit_precision::Integer;
        extra_edge_probability::Real = 0.1
    )
    matrix_order = 2^(2 * bit_precision)
    adjacency_matrix = DeviceAgnostic.zeros(rng, Int, matrix_order, matrix_order)
    for row_index in 1:(matrix_order - 1)
        adjacency_matrix[row_index, row_index + 1] = 1
    end
    adjacency_matrix[matrix_order, 1] = 1
    for row_index in 1:matrix_order, column_index in 1:matrix_order

        if row_index != column_index && rand(rng) < extra_edge_probability
            adjacency_matrix[row_index, column_index] = 1
        end
    end

    return adjacency_matrix
end

"""
    low_connectivity([rng], [T], dims...;
        connected=false, in_degree = 1, cut_cycle = false,
        radius=nothing, return_sparse = false)

Construct an internal reservoir connectivity matrix with low connectivity.

This function creates a reservoir matrix with the specified in-degree
for each node [Griffith2019](@cite). When `in_degree` is 1, the function can enforce
a fully connected cycle if `connected` is `true`;
otherwise, it generates a random connectivity pattern.

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword Arguments

  - `connected`: For `in_degree == 1`, if `true` a connected cycle is enforced.
    Default is `false`.
  - `in_degree`: The number of incoming connections per node.
    Must not exceed the number of nodes. Default is 1.
  - `cut_cycle`: If `true`, removes one edge from the cycle to cut it.
    Default is `false`.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.

## Examples

```jldoctest lowcon
julia> res_matrix = low_connectivity(MersenneTwister(123), 10, 10);

julia> size(res_matrix) == (10, 10) && eltype(res_matrix) == Float32
true
```
"""
function low_connectivity(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        return_sparse::Bool = false, connected::Bool = false,
        in_degree::Integer = 1, radius::Union{Real, Nothing} = nothing,
        kwargs...
    ) where {T <: Number}
    check_res_size(dims...)
    res_size = dims[1]
    if in_degree > res_size
        throw(
            ArgumentError(
                "in_degree k (got k=$(in_degree)) cannot exceed number of nodes N=$(res_size)"
            )
        )
    end
    if in_degree == 1
        reservoir_matrix = build_cycle(
            Val(connected), rng, T, res_size; in_degree = in_degree, kwargs...
        )
    else
        reservoir_matrix = build_cycle(
            Val(false), rng, T, res_size; in_degree = in_degree, kwargs...
        )
    end
    scale_radius!(reservoir_matrix, radius)
    check_inf_nan(reservoir_matrix)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

function build_cycle(
        ::Val{false}, rng::AbstractRNG, ::Type{T}, res_size::Int;
        in_degree::Integer = 1, cut_cycle::Bool = false
    ) where {T <: Number}
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, res_size, res_size)
    for idx in 1:res_size
        selected = randperm(rng, res_size)[1:in_degree]
        for jdx in selected
            reservoir_matrix[idx, jdx] = T(randn(rng))
        end
    end
    return reservoir_matrix
end

function build_cycle(
        ::Val{true}, rng::AbstractRNG, ::Type{T}, res_size::Int;
        in_degree::Integer = 1, cut_cycle::Bool = false
    ) where {
        T <:
        Number,
    }
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, res_size, res_size)
    perm = randperm(rng, res_size)
    for idx in 1:(res_size - 1)
        reservoir_matrix[perm[idx], perm[idx + 1]] = T(randn(rng))
    end
    reservoir_matrix[perm[res_size], perm[1]] = T(randn(rng))
    if cut_cycle
        cut_cycle_edge!(reservoir_matrix, rng)
    end
    return reservoir_matrix
end

function cut_cycle_edge!(
        reservoir_matrix::AbstractMatrix{T}, rng::AbstractRNG
    ) where {T <: Number}
    res_size = size(reservoir_matrix, 1)
    row = rand(rng, 1:res_size)
    for idx in 1:res_size
        if reservoir_matrix[row, idx] != zero(T)
            reservoir_matrix[row, idx] = zero(T)
            break
        end
    end
    return reservoir_matrix
end

@doc raw"""
    delay_line([rng], [T], dims...;
        delay_weight=0.1, delay_shift=1,
        return_sparse=false, radius=nothing, kwargs...)

Create and return a delay line reservoir matrix [Rodan2011](@cite).

```math
W_{i,j} =
\begin{cases}
    r, & \text{if } i = j + 1, j \in [1, D_{\mathrm{res}} - 1], \\[6pt]
    0, & \text{otherwise.}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `delay_weight`: Determines the value of all connections in the reservoir.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the sub-diagonal
    you want to populate.
    Default is 0.1.
  - `delay_shift`: delay line shift. Default is 1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default call:

```jldoctest delayline
julia> res_matrix = delay_line(5, 5)
5×5 Matrix{Float32}:
 0.0  0.0  0.0  0.0  0.0
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
 0.0  0.0  0.1  0.0  0.0
 0.0  0.0  0.0  0.1  0.0
```

Changing weights:

```jldoctest delayline
julia> res_matrix = delay_line(5, 5; delay_weight = 1)
5×5 Matrix{Float32}:
 0.0  0.0  0.0  0.0  0.0
 1.0  0.0  0.0  0.0  0.0
 0.0  1.0  0.0  0.0  0.0
 0.0  0.0  1.0  0.0  0.0
 0.0  0.0  0.0  1.0  0.0
```

Changing weights to a custom array:

```jldoctest delayline
julia> delay_weights = Float32[0.2, 0.4, 0.6, 0.8];

julia> res_matrix = delay_line(5, 5; delay_weight = delay_weights);

julia> res_matrix[2:end, 1:end-1] == Diagonal(delay_weights)
true
```

Changing sign of the weights with different sign patterns:

```jldoctest delayline
julia> irrational_matrix = delay_line(5, 5; signs = IrrationalDigitSigns());

julia> bernoulli_matrix = delay_line(MersenneTwister(123), 5, 5; signs = RandomSigns());

julia> all(abs.(irrational_matrix[irrational_matrix .!= 0]) .== 0.1f0) &&
       all(abs.(bernoulli_matrix[bernoulli_matrix .!= 0]) .== 0.1f0)
true
```

Shifting the delay line:

```jldoctest delayline
julia> res_matrix = delay_line(5, 5; delay_shift = 3)
5×5 Matrix{Float32}:
 0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
```

Returning as sparse:

```jldoctest delayline
julia> using SparseArrays

julia> res_matrix = delay_line(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 4 stored entries:
  ⋅    ⋅    ⋅    ⋅    ⋅
 0.1   ⋅    ⋅    ⋅    ⋅
  ⋅   0.1   ⋅    ⋅    ⋅
  ⋅    ⋅   0.1   ⋅    ⋅
  ⋅    ⋅    ⋅   0.1   ⋅
```
"""
function delay_line(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        delay_weight::Union{Number, AbstractVector} = T(0.1f0), delay_shift::Integer = 1,
        return_sparse::Bool = false, radius::Union{Real, Nothing} = nothing,
        kwargs...
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    delay_line!(rng, reservoir_matrix, T.(delay_weight), delay_shift; kwargs...)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    delayline_backward([rng], [T], dims...;
        delay_weight=0.1, fb_weight=0.1,
        delay_shift=1, fb_shift=1, return_sparse=false,
        radius=nothing, delay_kwargs=(), fb_kwargs=())

Create a delay line backward reservoir with the specified by `dims` and weights.
Creates a matrix with backward connections as described in [Rodan2011](@cite).

```math
W_{i,j} =
\begin{cases}
    r, & \text{if } i = j + 1,\;\; j \in [1, D_{\mathrm{res}} - 1], \\[4pt]
    b, & \text{if } j = i + 1,\;\; i \in [1, D_{\mathrm{res}} - 1], \\[6pt]
    0, & \text{otherwise.}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `delay_weight`: The weight determines the absolute value of
    forward connections in the reservoir.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the sub-diagonal
    you want to populate.
    Default is 0.1.
  - `fb_weight`: Determines the absolute value of backward connections
    in the reservoir.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the sub-diagonal
    you want to populate.
    Default is 0.1.
  - `fb_shift`: How far the backward connection will be from the diagonal.
    Default is 1.
  - `delay_shift`: delay line shift relative to the diagonal. Default is 1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `delay_kwargs` and `fb_kwargs`: named tuples that control the kwargs for the
    delay line weight and feedback weights respectively. The kwargs are as follows:

      + `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default call:

```jldoctest dlbackward
julia> res_matrix = delayline_backward(5, 5)
5×5 Matrix{Float32}:
 0.0  0.1  0.0  0.0  0.0
 0.1  0.0  0.1  0.0  0.0
 0.0  0.1  0.0  0.1  0.0
 0.0  0.0  0.1  0.0  0.1
 0.0  0.0  0.0  0.1  0.0
```

Changing weights:

```jldoctest dlbackward
julia> res_matrix = delayline_backward(5, 5; delay_weight = 0.99, fb_weight=-1.0)
5×5 Matrix{Float32}:
 0.0   -1.0    0.0    0.0    0.0
 0.99   0.0   -1.0    0.0    0.0
 0.0    0.99   0.0   -1.0    0.0
 0.0    0.0    0.99   0.0   -1.0
 0.0    0.0    0.0    0.99   0.0
```

Changing weights to custom arrays:

```jldoctest dlbackward
julia> delay_weights = Float32[0.2, 0.4, 0.6, 0.8];

julia> feedback_weights = -Float32[0.1, 0.3, 0.5, 0.7];

julia> res_matrix = delayline_backward(5, 5;
           delay_weight = delay_weights, fb_weight = feedback_weights);

julia> res_matrix[2, 1] == 0.2f0 && res_matrix[1, 2] == -0.1f0 &&
       res_matrix[5, 4] == 0.8f0 && res_matrix[4, 5] == -0.7f0
true
```

Changing sign of the weights with different sign patterns:

```jldoctest dlbackward
julia> res_matrix = delayline_backward(5, 5; delay_kwargs=(;signs = IrrationalDigitSigns()))
5×5 Matrix{Float32}:
  0.0  0.1   0.0   0.0  0.0
 -0.1  0.0   0.1   0.0  0.0
  0.0  0.1   0.0   0.1  0.0
  0.0  0.0  -0.1   0.0  0.1
  0.0  0.0   0.0  -0.1  0.0

julia> res_matrix = delayline_backward(5, 5; fb_kwargs=(;signs = RandomSigns()))
5×5 Matrix{Float32}:
 0.0  0.1   0.0  0.0   0.0
 0.1  0.0  -0.1  0.0   0.0
 0.0  0.1   0.0  0.1   0.0
 0.0  0.0   0.1  0.0  -0.1
 0.0  0.0   0.0  0.1   0.0
```

Shifting:

```jldoctest dlbackward
julia> res_matrix = delayline_backward(5, 5; delay_shift=3, fb_shift=2)
5×5 Matrix{Float32}:
 0.0  0.0  0.1  0.0  0.0
 0.0  0.0  0.0  0.1  0.0
 0.0  0.0  0.0  0.0  0.1
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
```

Returning as sparse:

```jldoctest dlbackward
julia> using SparseArrays

julia> res_matrix = delayline_backward(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 8 stored entries:
  ⋅   0.1   ⋅    ⋅    ⋅
 0.1   ⋅   0.1   ⋅    ⋅
  ⋅   0.1   ⋅   0.1   ⋅
  ⋅    ⋅   0.1   ⋅   0.1
  ⋅    ⋅    ⋅   0.1   ⋅
```
"""
function delayline_backward(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        delay_weight::Union{Number, AbstractVector} = T(0.1f0),
        fb_weight::Union{Number, AbstractVector} = T(0.1f0), delay_shift::Integer = 1,
        fb_shift::Integer = 1, return_sparse::Bool = false,
        radius::Union{Real, Nothing} = nothing,
        delay_kwargs::NamedTuple = NamedTuple(),
        fb_kwargs::NamedTuple = NamedTuple()
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    delay_line!(rng, reservoir_matrix, T.(delay_weight), delay_shift; delay_kwargs...)
    backward_connection!(rng, reservoir_matrix, T.(fb_weight), fb_shift; fb_kwargs...)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    cycle_jumps([rng], [T], dims...;
        cycle_weight=0.1, jump_weight=0.1, jump_size=3, return_sparse=false,
        radius=nothing, cycle_kwargs=(), jump_kwargs=())

Create a cycle reservoir with jumps [Rodan2012](@cite).

```math
W_{i,j} =
\begin{cases}
    r,   & \text{if } i = j + 1,\;\; j \in [1, D_{\mathrm{res}} - 1], \\[4pt]
    r,   & \text{if } i = 1,\;\; j = D_{\mathrm{res}}, \\[8pt]
    r_j, & \text{if } i = j + \ell, \\[4pt]
    r_j, & \text{if } j = i + \ell, \\[4pt]
    r_j, & \text{if } (i,j) = (1+\ell, 1), \\[4pt]
    r_j, & \text{if } (i,j) = (1,\, D_{\mathrm{res}}+1-\ell), \\[8pt]
    0, & \text{otherwise.}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `cycle_weight`:  The weight of cycle connections.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the cycle
    you want to populate.
    Default is 0.1.
  - `jump_weight`: The weight of jump connections.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the jumps
    you want to populate.
    Default is 0.1.
  - `jump_size`:  The number of steps between jump connections.
    Default is 3.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `cycle_kwargs` and `jump_kwargs`: named tuples that control the kwargs for the
    cycle and jump weights respectively. The kwargs are as follows:

      + `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default call:

```jldoctest cyclejumps
julia> res_matrix = cycle_jumps(5, 5)
5×5 Matrix{Float32}:
 0.0  0.0  0.0  0.1  0.1
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
 0.1  0.0  0.1  0.0  0.0
 0.0  0.0  0.0  0.1  0.0
```

Changing weights:

```jldoctest cyclejumps
julia> res_matrix = cycle_jumps(5, 5; jump_weight = 2, cycle_weight = -1);

julia> size(res_matrix) == (5, 5) && count(==(2.0f0), res_matrix) == 2 && count(==(-1.0f0), res_matrix) == 5
true
```

Changing weights to custom arrays:

```jldoctest cyclejumps
julia> jump_weights = -Float32[0.2, 0.4, 0.6];

julia> cycle_weights = Float32[0.1, 0.3, 0.5, 0.7, 0.9];

julia> res_matrix = cycle_jumps(5, 5; jump_weight = jump_weights, cycle_weight = cycle_weights);

julia> size(res_matrix) == (5, 5) && eltype(res_matrix) == Float32 && count(!iszero, res_matrix) == 7
true
```

Changing sign of the weights with different sign patterns:

```jldoctest cyclejumps
julia> cycle_sampled = cycle_jumps(
           MersenneTwister(123), 5, 5;
           cycle_kwargs = (; signs = RandomSigns()));

julia> jump_sampled = cycle_jumps(5, 5; jump_kwargs = (; signs = IrrationalDigitSigns()));

julia> all(abs.(cycle_sampled[cycle_sampled .!= 0]) .== 0.1f0) && all(abs.(jump_sampled[jump_sampled .!= 0]) .== 0.1f0)
true
```

Changing cycle jumps length:

```jldoctest cyclejumps
julia> res_matrix = cycle_jumps(5, 5; jump_size = 2)
5×5 Matrix{Float32}:
 0.0  0.0  0.1  0.0  0.1
 0.1  0.0  0.0  0.0  0.0
 0.1  0.1  0.0  0.0  0.1
 0.0  0.0  0.1  0.0  0.0
 0.0  0.0  0.1  0.1  0.0

julia> res_matrix = cycle_jumps(5, 5; jump_size = 4)
5×5 Matrix{Float32}:
 0.0  0.0  0.0  0.0  0.1
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
 0.0  0.0  0.1  0.0  0.0
 0.1  0.0  0.0  0.1  0.0
```

Return as a sparse matrix:

```jldoctest cyclejumps
julia> using SparseArrays

julia> res_matrix = cycle_jumps(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 7 stored entries:
  ⋅    ⋅    ⋅   0.1  0.1
 0.1   ⋅    ⋅    ⋅    ⋅
  ⋅   0.1   ⋅    ⋅    ⋅
 0.1   ⋅   0.1   ⋅    ⋅
  ⋅    ⋅    ⋅   0.1   ⋅
```

"""
function cycle_jumps(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        cycle_weight::Union{Number, AbstractVector} = T(0.1f0),
        jump_weight::Union{Number, AbstractVector} = T(0.1f0),
        jump_size::Integer = 3, return_sparse::Bool = false,
        radius::Union{Real, Nothing} = nothing,
        cycle_kwargs::NamedTuple = NamedTuple(),
        jump_kwargs::NamedTuple = NamedTuple()
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    res_size = first(dims)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    simple_cycle!(rng, reservoir_matrix, T.(cycle_weight); cycle_kwargs...)
    add_jumps!(rng, reservoir_matrix, T.(jump_weight), jump_size; jump_kwargs...)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    simple_cycle([rng], [T], dims...;
        cycle_weight=0.1, return_sparse=false,
        radius=nothing, kwargs...)

Create a simple cycle reservoir [Rodan2011](@cite).

```math
W_{i,j} =
\begin{cases}
    r, & \text{if } i = j + 1,\;\; j \in [1, D_{\mathrm{res}} - 1], \\[4pt]
    r, & \text{if } i = 1,\;\; j = D_{\mathrm{res}}, \\[6pt]
    0, & \text{otherwise.}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `cycle_weight`: Weight of the connections in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the cycle
    you want to populate.
    Default is 0.1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default call:

```jldoctest scycle
julia> res_matrix = simple_cycle(5, 5)
5×5 Matrix{Float32}:
 0.0  0.0  0.0  0.0  0.1
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
 0.0  0.0  0.1  0.0  0.0
 0.0  0.0  0.0  0.1  0.0
```

Changing weights:

```jldoctest scycle
julia> res_matrix = simple_cycle(5, 5; cycle_weight=0.99)
5×5 Matrix{Float32}:
 0.0   0.0   0.0   0.0   0.99
 0.99  0.0   0.0   0.0   0.0
 0.0   0.99  0.0   0.0   0.0
 0.0   0.0   0.99  0.0   0.0
 0.0   0.0   0.0   0.99  0.0
```

Changing weights to a custom array:

```jldoctest scycle
julia> cycle_weights = Float32[0.2, 0.4, 0.6, 0.8, 1.0];

julia> res_matrix = simple_cycle(5, 5; cycle_weight = cycle_weights);

julia> res_matrix[2, 1] == 0.2f0 && res_matrix[1, 5] == 1.0f0
true
```

Changing sign of the weights with different sign patterns:

```jldoctest scycle
julia> irrational_matrix = simple_cycle(5, 5; signs = IrrationalDigitSigns());

julia> bernoulli_matrix = simple_cycle(MersenneTwister(123), 5, 5; signs = RandomSigns());

julia> all(abs.(irrational_matrix[irrational_matrix .!= 0]) .== 0.1f0) && all(abs.(bernoulli_matrix[bernoulli_matrix .!= 0]) .== 0.1f0)
true
```

Returning as sparse:

```jldoctest scycle
julia> using SparseArrays

julia> res_matrix = simple_cycle(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 5 stored entries:
  ⋅    ⋅    ⋅    ⋅   0.1
 0.1   ⋅    ⋅    ⋅    ⋅
  ⋅   0.1   ⋅    ⋅    ⋅
  ⋅    ⋅   0.1   ⋅    ⋅
  ⋅    ⋅    ⋅   0.1   ⋅
```
"""
function simple_cycle(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        cycle_weight::Union{Number, AbstractVector} = T(0.1f0),
        return_sparse::Bool = false, radius::Union{Real, Nothing} = nothing,
        kwargs...
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    simple_cycle!(rng, reservoir_matrix, T.(cycle_weight); kwargs...)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    double_cycle([rng], [T], dims...;
        cycle_weight=0.1, second_cycle_weight=0.1,
        radius=nothing, return_sparse=false)

Creates a double cycle reservoir [Fu2023](@cite).

```math
W_{i,j} =
\begin{cases}
    r_1, & \text{if } i = j + 1,\;\; j \in [1, D_{\mathrm{res}} - 1], \\[4pt]
    r_1, & \text{if } i = D_{\mathrm{res}},\;\; j = 1, \\[6pt]
    r_2, & \text{if } i = 1,\;\; j = D_{\mathrm{res}}, \\[6pt]
    r_2, & \text{if } j = i + 1,\;\; i \in [1, D_{\mathrm{res}} - 1], \\[4pt]
    0,   & \text{otherwise.}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `cycle_weight`: Weight of the upper cycle connections in the reservoir matrix.
    This can be provided as a single value or as a vector of length `res_size`.
    Default is 0.1.
  - `second_cycle_weight`: Weight of the lower cycle connections in the reservoir matrix.
    This can be provided as a single value or as a vector of length `res_size`.
    Default is 0.1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.

## Examples

Default call:

```jldoctest dcycle
julia> res_matrix = double_cycle(5, 5)
5×5 Matrix{Float32}:
 0.0  0.1  0.0  0.0  0.1
 0.1  0.0  0.1  0.0  0.0
 0.0  0.1  0.0  0.1  0.0
 0.0  0.0  0.1  0.0  0.1
 0.1  0.0  0.0  0.1  0.0
```

Changing weights:

```jldoctest dcycle
julia> res_matrix = double_cycle(5, 5; cycle_weight = -0.1, second_cycle_weight = 0.3)
5×5 Matrix{Float32}:
  0.0   0.3   0.0   0.0  0.3
 -0.1   0.0   0.3   0.0  0.0
  0.0  -0.1   0.0   0.3  0.0
  0.0   0.0  -0.1   0.0  0.3
 -0.1   0.0   0.0  -0.1  0.0
```
"""
function double_cycle(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        cycle_weight::Union{Number, AbstractVector} = T(0.1f0),
        second_cycle_weight::Union{Number, AbstractVector} = T(0.1f0),
        radius::Union{Real, Nothing} = nothing,
        return_sparse::Bool = false
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    res_size = size(reservoir_matrix, 1)
    first_weights = __expand_weight(T, cycle_weight, res_size)
    second_weights = __expand_weight(T, second_cycle_weight, res_size)

    for uidx in first(axes(reservoir_matrix, 1)):(last(axes(reservoir_matrix, 1)) - 1)
        reservoir_matrix[uidx + 1, uidx] = first_weights[uidx]
    end
    for lidx in (first(axes(reservoir_matrix, 1)) + 1):last(axes(reservoir_matrix, 1))
        reservoir_matrix[lidx - 1, lidx] = second_weights[lidx - 1]
    end

    reservoir_matrix[1, dims[1]] = second_weights[end]
    reservoir_matrix[dims[1], 1] = first_weights[end]
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    true_doublecycle([rng], [T], dims...;
        cycle_weight=0.1, second_cycle_weight=0.1, radius=nothing,
        return_sparse=false, cycle_kwargs=(), second_cycle_kwargs=())

Creates a true double cycle reservoir, ispired by [Fu2023](@cite),
with cycles built on the definition by [Rodan2011](@cite).

```math
W_{i,j} =
\begin{cases}
    r_1, & \text{if } i = j + 1,\;\; j \in [1, D_{\mathrm{res}} - 1], \\[4pt]
    r_1, & \text{if } i = 1,\;\; j = D_{\mathrm{res}}, \\[6pt]
    r_2, & \text{if } j = i + 1,\;\; i \in [1, D_{\mathrm{res}} - 1], \\[4pt]
    r_2, & \text{if } i = D_{\mathrm{res}},\;\; j = 1, \\[6pt]
    0,   & \text{otherwise.}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `cycle_weight`: Weight of the upper cycle connections in the reservoir matrix.
    Default is 0.1.
  - `second_cycle_weight`: Weight of the lower cycle connections in the reservoir matrix.
    Default is 0.1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `cycle_kwargs`, and `second_cycle_kwargs`: named tuples that control the kwargs
    for the weights generation. The kwargs are as follows:

      + `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default call:

```jldoctest tdcycle
julia> res_matrix = true_doublecycle(5, 5)
5×5 Matrix{Float32}:
 0.0  0.1  0.0  0.0  0.1
 0.1  0.0  0.1  0.0  0.0
 0.0  0.1  0.0  0.1  0.0
 0.0  0.0  0.1  0.0  0.1
 0.1  0.0  0.0  0.1  0.0
```

Changing weights:

```jldoctest tdcycle
julia> res_matrix = true_doublecycle(5, 5; cycle_weight = 0.1, second_cycle_weight = 0.3)
5×5 Matrix{Float32}:
 0.0  0.3  0.0  0.0  0.1
 0.1  0.0  0.3  0.0  0.0
 0.0  0.1  0.0  0.3  0.0
 0.0  0.0  0.1  0.0  0.3
 0.3  0.0  0.0  0.1  0.0
```

Changing weights to custom arrays:

```jldoctest tdcycle
julia> cycle_weights = Float32[0.2, 0.4, 0.6, 0.8, 1.0];

julia> second_cycle_weights = -Float32[0.1, 0.3, 0.5, 0.7, 0.9];

julia> res_matrix = true_doublecycle(5, 5; cycle_weight = cycle_weights, second_cycle_weight = second_cycle_weights);

julia> size(res_matrix) == (5, 5) && eltype(res_matrix) == Float32 && count(!iszero, res_matrix) == 10
true
```

Changing sign of the weights with different sign patterns:

```jldoctest tdcycle
julia> res_matrix = true_doublecycle(5, 5; cycle_kwargs=(;signs = IrrationalDigitSigns()))
5×5 Matrix{Float32}:
  0.0  0.1   0.0   0.0  -0.1
 -0.1  0.0   0.1   0.0   0.0
  0.0  0.1   0.0   0.1   0.0
  0.0  0.0  -0.1   0.0   0.1
  0.1  0.0   0.0  -0.1   0.0

julia> res_matrix = true_doublecycle(5, 5; second_cycle_kwargs=(;signs = RandomSigns()))
5×5 Matrix{Float32}:
 0.0  -0.1  0.0   0.0  0.1
 0.1   0.0  0.1   0.0  0.0
 0.0   0.1  0.0  -0.1  0.0
 0.0   0.0  0.1   0.0  0.1
 0.1   0.0  0.0   0.1  0.0
```

Returning as sparse:

```jldoctest tdcycle
julia> res_matrix = true_doublecycle(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 10 stored entries:
  ⋅   0.1   ⋅    ⋅   0.1
 0.1   ⋅   0.1   ⋅    ⋅
  ⋅   0.1   ⋅   0.1   ⋅
  ⋅    ⋅   0.1   ⋅   0.1
 0.1   ⋅    ⋅   0.1   ⋅
```
"""
function true_doublecycle(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        cycle_weight::Union{Number, AbstractVector} = T(0.1f0),
        second_cycle_weight::Union{Number, AbstractVector} = T(0.1f0),
        return_sparse::Bool = false, radius::Union{Real, Nothing} = nothing,
        cycle_kwargs::NamedTuple = NamedTuple(),
        second_cycle_kwargs::NamedTuple = NamedTuple()
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    simple_cycle!(rng, reservoir_matrix, cycle_weight; cycle_kwargs...)
    reverse_simple_cycle!(
        rng, reservoir_matrix, second_cycle_weight; second_cycle_kwargs...
    )
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    selfloop_cycle([rng], [T], dims...;
        cycle_weight=0.1, selfloop_weight=0.1,
        radius=nothing, return_sparse=false, kwargs...)

Creates a simple cycle reservoir with the
addition of self loops [Elsarraj2019](@cite).

This architecture is referred to as TP1 in the original paper.

```math
W_{i,j} =
\begin{cases}
    ll, & \text{if } i = j \\
    r, & \text{if } j = i - 1 \text{ for } i = 2 \dots N \\
    r, & \text{if } i = 1, j = N \\
    0, & \text{otherwise}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `cycle_weight`: Weight of the cycle connections in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the cycle
    you want to populate.
    Default is 0.1.
  - `selfloop_weight`: Weight of the self loops in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the diagonal
    you want to populate.
    Default is 0.1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `cycle_kwargs` and `jump_kwargs`: named tuples that control the kwargs for the
    cycle and jump weights respectively. The kwargs are as follows:

      + `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default call:

```jldoctest slcycle
julia> res_matrix = selfloop_cycle(5, 5)
5×5 Matrix{Float32}:
 0.1  0.0  0.0  0.0  0.1
 0.1  0.1  0.0  0.0  0.0
 0.0  0.1  0.1  0.0  0.0
 0.0  0.0  0.1  0.1  0.0
 0.0  0.0  0.0  0.1  0.1
```jldoctest slcycle

Changing weights:

```jldoctest slcycle
julia> res_matrix = selfloop_cycle(5, 5; cycle_weight=-0.2, selfloop_weight=0.5)
5×5 Matrix{Float32}:
  0.5   0.0   0.0   0.0  -0.2
 -0.2   0.5   0.0   0.0   0.0
  0.0  -0.2   0.5   0.0   0.0
  0.0   0.0  -0.2   0.5   0.0
  0.0   0.0   0.0  -0.2   0.5
```

Changing weights to custom arrays:

```jldoctest slcycle
julia> cycle_weights = Float32[0.2, 0.4, 0.6, 0.8, 1.0];

julia> selfloop_weights = -Float32[0.1, 0.3, 0.5, 0.7, 0.9];

julia> res_matrix = selfloop_cycle(5, 5;
           cycle_weight = cycle_weights, selfloop_weight = selfloop_weights);

julia> diag(res_matrix) == selfloop_weights && count(!iszero, res_matrix) == 10
true
```

Changing sign of the weights with different sign patterns:

```jldoctest slcycle
julia> res_matrix = selfloop_cycle(5, 5; cycle_kwargs=(;signs = IrrationalDigitSigns()))
5×5 Matrix{Float32}:
  0.1  0.0   0.0   0.0  -0.1
 -0.1  0.1   0.0   0.0   0.0
  0.0  0.1   0.1   0.0   0.0
  0.0  0.0  -0.1   0.1   0.0
  0.0  0.0   0.0  -0.1   0.1

julia> res_matrix = selfloop_cycle(5, 5; selfloop_kwargs=(;signs = RandomSigns()))
5×5 Matrix{Float32}:
 0.1   0.0  0.0   0.0  0.1
 0.1  -0.1  0.0   0.0  0.0
 0.0   0.1  0.1   0.0  0.0
 0.0   0.0  0.1  -0.1  0.0
 0.0   0.0  0.0   0.1  0.1
```

Returning as sparse:

```jldoctest slcycle
julia> using SparseArrays

julia> res_matrix = selfloop_cycle(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 10 stored entries:
 0.1   ⋅    ⋅    ⋅   0.1
 0.1  0.1   ⋅    ⋅    ⋅
  ⋅   0.1  0.1   ⋅    ⋅
  ⋅    ⋅   0.1  0.1   ⋅
  ⋅    ⋅    ⋅   0.1  0.1
```
"""
function selfloop_cycle(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        cycle_weight::Union{Number, AbstractVector} = T(0.1f0),
        selfloop_weight::Union{Number, AbstractVector} = T(0.1f0),
        radius::Union{Real, Nothing} = nothing,
        return_sparse::Bool = false, selfloop_kwargs::NamedTuple = NamedTuple(),
        cycle_kwargs::NamedTuple = NamedTuple()
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    self_loop!(rng, reservoir_matrix, T.(selfloop_weight); selfloop_kwargs...)
    simple_cycle!(rng, reservoir_matrix, T.(cycle_weight); cycle_kwargs...)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    selfloop_backward_cycle([rng], [T], dims...;
        cycle_weight=0.1, selfloop_weight=0.1,
        fb_weight = 0.1, radius=nothing, return_sparse=false)

Creates a cycle reservoir with feedback connections on even neurons and
self loops on odd neurons [Elsarraj2019](@cite).

This architecture is referred to as TP2 in the original paper.

```math
W_{i,j} =
\begin{cases}
    r, & \text{if } j = i - 1 \text{ for } i = 2 \dots N \\
    r, & \text{if } i = 1, j = N \\
    ll, & \text{if } i = j \text{ and } i \text{ is odd} \\
    r, & \text{if } j = i + 1 \text{ and } i \text{ is even}, i \neq N \\
    0, & \text{otherwise}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `cycle_weight`: Weight of the cycle connections in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the cycle
    you want to populate.
    Default is 0.1.
  - `selfloop_weight`: Weight of the self loops in the reservoir matrix.
    This can be provided as a single value or as a vector of length `res_size`.
    Default is 0.1.
  - `fb_weight`: Weight of the backward connections in the reservoir matrix.
    This can be provided as a single value or as a vector of length `res_size`.
    Default is 0.1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.

## Examples

```jldoctest
julia> reservoir_matrix = selfloop_backward_cycle(5, 5)
5×5 Matrix{Float32}:
 0.1  0.1  0.0  0.0  0.1
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.1  0.1  0.0
 0.0  0.0  0.1  0.0  0.0
 0.0  0.0  0.0  0.1  0.1

julia> reservoir_matrix = selfloop_backward_cycle(5, 5; selfloop_weight=0.5)
5×5 Matrix{Float32}:
 0.5  0.1  0.0  0.0  0.1
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.5  0.1  0.0
 0.0  0.0  0.1  0.0  0.0
 0.0  0.0  0.0  0.1  0.5
```
"""
function selfloop_backward_cycle(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        cycle_weight::Union{Number, AbstractVector} = T(0.1f0),
        selfloop_weight::Union{Number, AbstractVector} = T(0.1f0),
        fb_weight::Union{Number, AbstractVector} = T(0.1f0),
        radius::Union{Real, Nothing} = nothing,
        return_sparse::Bool = false
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = simple_cycle(
        rng, T, dims...;
        cycle_weight = __expand_weight(T, cycle_weight, first(dims)), return_sparse = false
    )
    selfloop_weights = __expand_weight(T, selfloop_weight, size(reservoir_matrix, 1))
    fb_weights = __expand_weight(T, fb_weight, size(reservoir_matrix, 1))
    for idx in axes(reservoir_matrix, 1)
        if isodd(idx)
            reservoir_matrix[idx, idx] = selfloop_weights[idx]
        end
    end
    for idx in (first(axes(reservoir_matrix, 1)) + 1):last(axes(reservoir_matrix, 1))
        if iseven(idx)
            reservoir_matrix[idx - 1, idx] = fb_weights[idx]
        end
    end
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    selfloop_delayline_backward([rng], [T], dims...;
        delay_weight=0.1, selfloop_weight=0.1, fb_weight=0.1,
        fb_shift=2, delya_shift=1, radius=nothing, return_sparse=false,
        fb_kwargs=(), selfloop_kwargs=(), delay_kwargs=())

Creates a reservoir based on a delay line with the addition of self loops and
backward connections shifted by one [Elsarraj2019](@cite).

This architecture is referred to as TP3 in the original paper.

```math
W_{i,j} =
\begin{cases}
    ll, & \text{if } i = j \text{ for } i = 1 \dots N \\
    r, & \text{if } j = i - 1 \text{ for } i = 2 \dots N \\
    r, & \text{if } j = i - 2 \text{ for } i = 3 \dots N \\
    0, & \text{otherwise}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `delay_weight`: Weight of the delay line connections in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the cycle
    you want to populate.
    Default is 0.1.
  - `selfloop_weight`: Weight of the self loops in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the diagonal
    you want to populate.
    Default is 0.1.
  - `fb_weight`: Weight of the feedback in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the diagonal
    you want to populate.
    Default is 0.1.
  - `fb_shift`: How far the backward connection will be from the diagonal.
    Default is 1.
  - `delay_shift`: delay line shift relative to the diagonal. Default is 1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `delay_kwargs`, `selfloop_kwargs`, and `fb_kwargs`: named tuples that control the kwargs
    for the weights generation. The kwargs are as follows:

    + `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default call:

```jldoctest sldlfb
julia> res_matrix = selfloop_delayline_backward(5, 5)
5×5 Matrix{Float32}:
 0.1  0.0  0.1  0.0  0.0
 0.1  0.1  0.0  0.1  0.0
 0.0  0.1  0.1  0.0  0.1
 0.0  0.0  0.1  0.1  0.0
 0.0  0.0  0.0  0.1  0.1
```

Changing weights:

```jldoctest sldlfb
julia> res_matrix = selfloop_delayline_backward(5, 5; selfloop_weight=0.3, fb_weight=0.99, delay_weight=-0.5)
5×5 Matrix{Float32}:
  0.3   0.0   0.99   0.0   0.0
 -0.5   0.3   0.0    0.99  0.0
  0.0  -0.5   0.3    0.0   0.99
  0.0   0.0  -0.5    0.3   0.0
  0.0   0.0   0.0   -0.5   0.3
```

Changing weights to custom arrays:
```jldoctest sldlfb
julia> selfloop_weights = Float32[0.2, 0.4, 0.6, 0.8, 1.0];

julia> feedback_weights = Float32[0.1, 0.3, 0.5, 0.7, 0.9];

julia> delay_weights = -Float32[0.2, 0.4, 0.6, 0.8, 1.0];

julia> res_matrix = selfloop_delayline_backward(5, 5;
           selfloop_weight = selfloop_weights, fb_weight = feedback_weights,
           delay_weight = delay_weights);

julia> size(res_matrix) == (5, 5) && eltype(res_matrix) == Float32 &&
       all(weight -> any(==(weight), diag(res_matrix)), selfloop_weights)
true
```

Changing sign of the weights with different sign patterns:

```jldoctest sldlfb
julia> res_matrix = selfloop_delayline_backward(
           5, 5; selfloop_kwargs = (; signs = IrrationalDigitSigns()))
5×5 Matrix{Float32}:
 -0.1  0.0   0.1   0.0   0.0
  0.1  0.1   0.0   0.1   0.0
  0.0  0.1  -0.1   0.0   0.1
  0.0  0.0   0.1  -0.1   0.0
  0.0  0.0   0.0   0.1  -0.1

julia> res_matrix = selfloop_delayline_backward(5, 5; delay_kwargs=(;signs = RandomSigns()))
5×5 Matrix{Float32}:
 0.1   0.0  0.1   0.0  0.0
 0.1   0.1  0.0   0.1  0.0
 0.0  -0.1  0.1   0.0  0.1
 0.0   0.0  0.1   0.1  0.0
 0.0   0.0  0.0  -0.1  0.1

julia> res_matrix = selfloop_delayline_backward(5, 5; fb_kwargs=(;signs = RegularSigns()))
5×5 Matrix{Float32}:
 0.1  0.0  0.1   0.0  0.0
 0.1  0.1  0.0  -0.1  0.0
 0.0  0.1  0.1   0.0  0.1
 0.0  0.0  0.1   0.1  0.0
 0.0  0.0  0.0   0.1  0.1
```

Shifting the delay and the backward line:

```jldoctest sldlfb
julia> res_matrix = selfloop_delayline_backward(5, 5; delay_shift=3, fb_shift=2)
5×5 Matrix{Float32}:
 0.1  0.0  0.1  0.0  0.0
 0.0  0.1  0.0  0.1  0.0
 0.0  0.0  0.1  0.0  0.1
 0.1  0.0  0.0  0.1  0.0
 0.0  0.1  0.0  0.0  0.1
```

Returning as sparse:

```jldoctest sldlfb
julia> using SparseArrays

julia> res_matrix = selfloop_delayline_backward(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 12 stored entries:
 0.1   ⋅   0.1   ⋅    ⋅
 0.1  0.1   ⋅   0.1   ⋅
  ⋅   0.1  0.1   ⋅   0.1
  ⋅    ⋅   0.1  0.1   ⋅
  ⋅    ⋅    ⋅   0.1  0.1
```
"""
function selfloop_delayline_backward(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        delay_shift::Integer = 1, fb_shift::Integer = 2,
        delay_weight::Union{Number, AbstractVector} = T(0.1f0),
        fb_weight::Union{Number, AbstractVector} = delay_weight,
        selfloop_weight::Union{Number, AbstractVector} = T(0.1f0),
        return_sparse::Bool = false, radius::Union{Real, Nothing} = nothing,
        delay_kwargs::NamedTuple = NamedTuple(),
        fb_kwargs::NamedTuple = NamedTuple(),
        selfloop_kwargs::NamedTuple = NamedTuple()
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    self_loop!(rng, reservoir_matrix, T.(selfloop_weight); selfloop_kwargs...)
    delay_line!(rng, reservoir_matrix, T.(delay_weight), delay_shift; delay_kwargs...)
    backward_connection!(rng, reservoir_matrix, T.(fb_weight), fb_shift; fb_kwargs...)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    selfloop_forwardconnection([rng], [T], dims...;
        delay_weight=0.1, selfloop_weight=0.1,
        radius=nothing, return_sparse=false,
        selfloop_kwargs=(), delay_kwargs=())

Creates a reservoir based on a forward connection of weights between even nodes
with the addition of self loops [Elsarraj2019](@cite).

This architecture is referred to as TP4 in the original paper.

```math
W_{i,j} =
\begin{cases}
    ll, & \text{if } i = j \text{ for } i = 1 \dots N \\
    r, & \text{if } j = i - 2 \text{ for } i = 3 \dots N \\
    0, & \text{otherwise}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `forward_weight`: Weight of the forward connections in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the cycle
    you want to populate.
    Default is 0.1.
  - `selfloop_weight`: Weight of the self loops in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the diagonal
    you want to populate.
    Default is 0.1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `delay_kwargs` and `selfloop_kwargs`: named tuples that control the kwargs for the
    delay line weight and self loop weights respectively. The kwargs are as follows:

    + `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default call:

```jldoctest slfc
julia> res_matrix = selfloop_forwardconnection(5, 5)
5×5 Matrix{Float32}:
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
 0.1  0.0  0.1  0.0  0.0
 0.0  0.1  0.0  0.1  0.0
 0.0  0.0  0.1  0.0  0.1
```

Changing weights:

```jldoctest slfc
julia> res_matrix = selfloop_forwardconnection(5, 5; forward_weight=0.5, selfloop_weight=0.99)
5×5 Matrix{Float32}:
 0.99  0.0   0.0   0.0   0.0
 0.0   0.99  0.0   0.0   0.0
 0.5   0.0   0.99  0.0   0.0
 0.0   0.5   0.0   0.99  0.0
 0.0   0.0   0.5   0.0   0.99
```

Changing weights to custom arrays:

```jldoctest slfc
julia> forward_weights = Float32[0.2, 0.4, 0.6, 0.8, 1.0];

julia> selfloop_weights = -Float32[0.1, 0.3, 0.5, 0.7, 0.9];

julia> res_matrix = selfloop_forwardconnection(5, 5;
           forward_weight = forward_weights, selfloop_weight = selfloop_weights);

julia> diag(res_matrix) == selfloop_weights && count(!iszero, res_matrix) == 8
true
```

```jldoctest slfc
julia> res_matrix = selfloop_forwardconnection(
           5, 5; delay_kwargs = (; signs = IrrationalDigitSigns()))
5×5 Matrix{Float32}:
  0.1  0.0   0.0  0.0  0.0
  0.0  0.1   0.0  0.0  0.0
 -0.1  0.0   0.1  0.0  0.0
  0.0  0.1   0.0  0.1  0.0
  0.0  0.0  -0.1  0.0  0.1

julia> res_matrix = selfloop_forwardconnection(
           5, 5; selfloop_kwargs = (; signs = RandomSigns()))
5×5 Matrix{Float32}:
 0.1   0.0  0.0   0.0  0.0
 0.0  -0.1  0.0   0.0  0.0
 0.1   0.0  0.1   0.0  0.0
 0.0   0.1  0.0  -0.1  0.0
 0.0   0.0  0.1   0.0  0.1
```

Returning as sparse:

```jldoctest slfc
julia> using SparseArrays

julia> res_matrix = selfloop_forwardconnection(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 8 stored entries:
 0.1   ⋅    ⋅    ⋅    ⋅
  ⋅   0.1   ⋅    ⋅    ⋅
 0.1   ⋅   0.1   ⋅    ⋅
  ⋅   0.1   ⋅   0.1   ⋅
  ⋅    ⋅   0.1   ⋅   0.1
```
"""
function selfloop_forwardconnection(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        forward_weight::Union{Number, AbstractVector} = T(0.1f0),
        selfloop_weight::Union{Number, AbstractVector} = T(0.1f0), shift::Integer = 2,
        return_sparse::Bool = false, radius::Union{Real, Nothing} = nothing,
        delay_kwargs::NamedTuple = NamedTuple(),
        selfloop_kwargs::NamedTuple = NamedTuple()
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    self_loop!(rng, reservoir_matrix, T.(selfloop_weight); selfloop_kwargs...)
    delay_line!(rng, reservoir_matrix, T.(forward_weight), shift; delay_kwargs...)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    forward_connection([rng], [T], dims...;
        forward_weight=0.1, radius=nothing, return_sparse=false,
        kwargs...)

Creates a reservoir based on a forward connection of weights [Elsarraj2019](@cite).

This architecture is referred to as TP5 in the original paper.

```math
W_{i,j} =
\begin{cases}
    r, & \text{if } j = i - 2 \text{ for } i = 3 \dots N \\
    0, & \text{otherwise}
\end{cases}
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `forward_weight`: Weight of the cycle connections in the reservoir matrix.
    This can be provided as a single value or an array. In case it is provided as an
    array please make sure that the length of the array matches the length of the sub-diagonal
    you want to populate.
    Default is 0.1.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default kwargs:

```jldoctest forcon
julia> reservoir_matrix = forward_connection(5, 5)
5×5 Matrix{Float32}:
 0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
 0.0  0.0  0.1  0.0  0.0
```

Changing the weights magnitudes to a different unique value:

```jldoctest forcon
julia> forward_connection(5, 5; forward_weight=0.99)
5×5 Matrix{Float32}:
 0.0   0.0   0.0   0.0  0.0
 0.0   0.0   0.0   0.0  0.0
 0.99  0.0   0.0   0.0  0.0
 0.0   0.99  0.0   0.0  0.0
 0.0   0.0   0.99  0.0  0.0
```

Changing the weights signs with different sign patterns:

```jldoctest forcon
julia> reservoir_matrix = forward_connection(5, 5; signs = IrrationalDigitSigns());

julia> size(reservoir_matrix), count(x -> !iszero(x), reservoir_matrix),
       all(abs.(reservoir_matrix[reservoir_matrix .!= 0]) .== 0.1f0)
((5, 5), 3, true)
```

Changing the weights to random numbers. Note that the length of the given array
must be at least as long as the subdiagonal one wants to fill:

```jldoctest forcon
julia> reservoir_matrix = forward_connection(5, 5;
           forward_weight=Float32[0.2, 0.4, 0.6]);

julia> reservoir_matrix[3, 1] == 0.2f0 && reservoir_matrix[4, 2] == 0.4f0 &&
       reservoir_matrix[5, 3] == 0.6f0
true
```

Returning a sparse matrix:

```jldoctest forcon
julia> reservoir_matrix = forward_connection(10, 10; return_sparse=true)
10×10 SparseMatrixCSC{Float32, Int64} with 8 stored entries:
  ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅
  ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅
 0.1   ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅
  ⋅   0.1   ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅
  ⋅    ⋅   0.1   ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅
  ⋅    ⋅    ⋅   0.1   ⋅    ⋅    ⋅    ⋅    ⋅    ⋅
  ⋅    ⋅    ⋅    ⋅   0.1   ⋅    ⋅    ⋅    ⋅    ⋅
  ⋅    ⋅    ⋅    ⋅    ⋅   0.1   ⋅    ⋅    ⋅    ⋅
  ⋅    ⋅    ⋅    ⋅    ⋅    ⋅   0.1   ⋅    ⋅    ⋅
  ⋅    ⋅    ⋅    ⋅    ⋅    ⋅    ⋅   0.1   ⋅    ⋅
```


"""
function forward_connection(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        forward_weight::Union{Number, AbstractVector} = T(0.1f0),
        radius::Union{Real, Nothing} = nothing, return_sparse::Bool = false,
        kwargs...
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    delay_line!(rng, reservoir_matrix, T.(forward_weight), 2; kwargs...)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    block_diagonal([rng], [T], dims...;
        block_weight=1, block_size=1,
        radius=nothing, return_sparse=false)

Creates a block‐diagonal matrix consisting of square blocks of size
`block_size` along the main diagonal [Ma2023](@cite).
Each block may be filled with
  - a single scalar
  - a vector of per‐block weights (length = number of blocks)

# Equations

```math
W_{i,j} =
\begin{cases}
    w_b, & \text{if }\left\lfloor\frac{i-1}{s}\right\rfloor =
        \left\lfloor\frac{j-1}{s}\right\rfloor = b,\;
           s = \text{block_size},\; b=0,\dots,nb-1, \\
    0,   & \text{otherwise,}
\end{cases}
```

# Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Element type of the matrix. Default is `Float32`.
  - `dims`: Dimensions of the output matrix (must be two-dimensional).

# Keyword arguments

  - `block_weight`:
    - scalar: every block is filled with that value
    - vector: length = number of blocks, one constant per block
    Default is `1.0`.
  - `block_size`: Size\(s\) of each square block on the diagonal. Default is `1.0`.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `return_sparse`: If `true`, returns the matrix as sparse.
    SparseArrays.jl must be lodead.
    Default is `false`.

# Examples

Changing the block size

```jldoctest blockdiag
julia> res_matrix = block_diagonal(10, 10; block_size=2)
10×10 Matrix{Float32}:
 1.0  1.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
 1.0  1.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0
 0.0  0.0  1.0  1.0  0.0  0.0  0.0  0.0  0.0  0.0
 0.0  0.0  1.0  1.0  0.0  0.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  1.0  1.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  1.0  1.0  0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0  0.0  1.0  1.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0  0.0  1.0  1.0  0.0  0.0
 0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  1.0  1.0
 0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0  1.0  1.0
```

Changing the weights, per block. Please note that you have to
know the number of blocks that you are going to have
(which usually is `res_size`/`block_size`).

```jldoctest blockdiag
julia> res_matrix = block_diagonal(10, 10; block_size=2, block_weight=[0.5, 2.0, -0.99, 1.0, -99.0])
10×10 Matrix{Float32}:
 0.5  0.5  0.0  0.0   0.0    0.0   0.0  0.0    0.0    0.0
 0.5  0.5  0.0  0.0   0.0    0.0   0.0  0.0    0.0    0.0
 0.0  0.0  2.0  2.0   0.0    0.0   0.0  0.0    0.0    0.0
 0.0  0.0  2.0  2.0   0.0    0.0   0.0  0.0    0.0    0.0
 0.0  0.0  0.0  0.0  -0.99  -0.99  0.0  0.0    0.0    0.0
 0.0  0.0  0.0  0.0  -0.99  -0.99  0.0  0.0    0.0    0.0
 0.0  0.0  0.0  0.0   0.0    0.0   1.0  1.0    0.0    0.0
 0.0  0.0  0.0  0.0   0.0    0.0   1.0  1.0    0.0    0.0
 0.0  0.0  0.0  0.0   0.0    0.0   0.0  0.0  -99.0  -99.0
 0.0  0.0  0.0  0.0   0.0    0.0   0.0  0.0  -99.0  -99.0
```
"""
function block_diagonal(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        block_weight::Union{Number, AbstractVector} = T(1),
        block_size::Integer = 1, radius::Union{Real, Nothing} = nothing,
        return_sparse::Bool = false
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    n_rows, n_cols = dims
    total = min(n_rows, n_cols)
    num_blocks = fld(total, block_size)
    remainder = total - num_blocks * block_size
    if remainder != 0
        @warn "\n
        With block_size=$block_size on a $n_rows×$n_cols matrix,
        only $num_blocks block(s) of size $block_size fit,
        leaving $remainder row(s)/column(s) unused.
        \n"
    end
    weights = isa(block_weight, AbstractVector) ? T.(block_weight) :
        fill(T(block_weight), num_blocks)
    length(weights) == num_blocks || throw(
        DimensionMismatch(
            "weight vector must have length = number of blocks ($num_blocks), " *
                "got $(length(weights))."
        )
    )
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, n_rows, n_cols)
    for block in 1:num_blocks
        row_start = (block - 1) * block_size + 1
        row_end = row_start + block_size - 1
        col_start = (block - 1) * block_size + 1
        col_end = col_start + block_size - 1
        reservoir_matrix[row_start:row_end, col_start:col_end] .= weights[block]
    end
    scale_radius!(reservoir_matrix, radius)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    permutation_init([rng], [T], dims...;
        weight=0.1, permutation_matrix=nothing, return_sparse=false,
        radius=nothing, kwargs...)

Creates a permutation reservoir as described in [Boedecker2009](@cite), by first
initializing a scaled identity (self-loops) and then
applying a column permutation.

This construction yields:

```math
    \widehat{W} = \lambda P
```

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

  - `weight`: Weight used for the initial self-loop initialization (and the magnitude
    of the nonzeros after permutation). Default is 0.1.
  - `permutation_matrix`: Optional permutation matrix to apply. If `nothing`, a random
    permutation is generated (using `rng`) and applied.
  - `return_sparse`: flag for returning a `sparse` matrix.
    `true` requires `SparseArrays` to be loaded.
    Default is `false`.
  - `radius`: The desired spectral radius of the reservoir.
    If `nothing` is passed, no scaling takes place.
    Defaults to `nothing`.
  - `signs`: Controls sign flips. Use [`RandomSigns`](@ref),
        [`RegularSigns`](@ref), or [`IrrationalDigitSigns`](@ref). Pass `nothing` to
        leave signs
        unchanged. Default is `nothing`.

## Examples

Default kwargs:

```jldoctest forcon
julia> m = permutation_init(5, 5);

julia> size(m) == (5, 5) && count(!iszero, m) == 5 && sort(vec(m[m .!= 0])) == fill(0.1f0, 5)
true
```

Changing the weights magnitudes to a different unique value:

```jldoctest forcon
julia> m = permutation_init(5, 5; weight=0.99);

julia> size(m) == (5, 5) && count(!iszero, m) == 5 && sort(vec(m[m .!= 0])) == fill(0.99f0, 5)
true
```

Changing the weights signs with different sign patterns:

```jldoctest forcon
julia> m = permutation_init(5, 5; signs = RandomSigns());

julia> size(m) == (5, 5) && count(!iszero, m) == 5 && sort(abs.(vec(m[m .!= 0]))) == fill(0.1f0, 5)
true
```

Changing the weights to random numbers. Note that the length of the given array
must be at least as long as the subdiagonal one wants to fill:

```jldoctest forcon
julia> weights = Float32[0.2, 0.4, 0.6, 0.8, 1.0];

julia> reservoir_matrix = permutation_init(MersenneTwister(123), 5, 5; weight=weights);

julia> size(reservoir_matrix) == (5, 5) && sort(reservoir_matrix[reservoir_matrix .!= 0]) == weights
true
```

Returning a sparse matrix:

```jldoctest forcon
julia> reservoir_matrix = permutation_init(MersenneTwister(123), 5, 5; return_sparse=true);

julia> reservoir_matrix isa SparseMatrixCSC && size(reservoir_matrix) == (5, 5) &&
           nnz(reservoir_matrix) == 5 && sort(abs.(nonzeros(reservoir_matrix))) == fill(0.1f0, 5)
true
```

"""
function permutation_init(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        weight = T(0.1), return_sparse::Bool = false,
        permutation_matrix::Union{Nothing, AbstractMatrix} = nothing,
        radius::Union{Real, Nothing} = nothing,
        kwargs...
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    self_loop!(rng, reservoir_matrix, weight; kwargs...)
    permute_matrix!(rng, reservoir_matrix, permutation_matrix)
    scale_radius!(reservoir_matrix, radius)
    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    diagonal_init([rng], [T], dims...;
        return_sparse=false, weight=randn,
        kwargs...)

Creates a diagonal reservoir [Fette2005](@cite).

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix.

## Keyword arguments

- `weight`: Weight used for the initial self-loop initialization. Can be a single number,
  vector, or function to generate an array. Default is `randn`.
- `return_sparse`: flag for returning a `sparse` matrix.
  `true` requires `SparseArrays` to be loaded.
  Default is `false`.
- `return_diag`: flag for returning a `Diagonal` matrix. If both `return_diag`
  and `return_sparse` are set to `true` priority is given to `return_diag`.
  Default is `false`.
- `radius`: The desired spectral radius of the reservoir.
  If `nothing` is passed, no scaling takes place.
  Defaults to `nothing`.
- `signs`: Controls sign flips. Use [`RandomSigns`](@ref), [`RegularSigns`](@ref), or
  [`IrrationalDigitSigns`](@ref). Pass `nothing` to leave signs
        unchanged. Default is `nothing`.

## Examples

Default kwargs:

```jldoctest diaginit
julia> rr = diagonal_init(5, 5)
5×5 Matrix{Float32}:
 -0.359729  0.0       0.0      0.0      0.0
  0.0       1.08721   0.0      0.0      0.0
  0.0       0.0      -0.41959  0.0      0.0
  0.0       0.0       0.0      0.71891  0.0
  0.0       0.0       0.0      0.0      0.420247
```

Changing the weights magnitudes to a different unique value:

```jldoctest diaginit
julia> rr = diagonal_init(5, 5; weight=0.1)
5×5 Matrix{Float32}:
 0.1  0.0  0.0  0.0  0.0
 0.0  0.1  0.0  0.0  0.0
 0.0  0.0  0.1  0.0  0.0
 0.0  0.0  0.0  0.1  0.0
 0.0  0.0  0.0  0.0  0.1
```

Changing the weights signs with different sign patterns:


Changing the weights to random numbers. Note that the length of the given array
must be at least as long as the subdiagonal one wants to fill:

```jldoctest diaginit
julia> rr = diagonal_init(5, 5; weight=0.1, signs = RandomSigns())
5×5 Matrix{Float32}:
 0.1   0.0  0.0   0.0  0.0
 0.0  -0.1  0.0   0.0  0.0
 0.0   0.0  0.1   0.0  0.0
 0.0   0.0  0.0  -0.1  0.0
 0.0   0.0  0.0   0.0  0.1

julia> rr = diagonal_init(5, 5; weight=0.1, signs = IrrationalDigitSigns())
5×5 Matrix{Float32}:
 -0.1  0.0   0.0   0.0   0.0
  0.0  0.1   0.0   0.0   0.0
  0.0  0.0  -0.1   0.0   0.0
  0.0  0.0   0.0  -0.1   0.0
  0.0  0.0   0.0   0.0  -0.1
```

Returning a sparse matrix:

```jldoctest diaginit
julia> using SparseArrays

julia> rr = diagonal_init(5, 5; return_sparse=true)
5×5 SparseMatrixCSC{Float32, Int64} with 5 stored entries:
 -0.359729   ⋅         ⋅        ⋅        ⋅
   ⋅        1.08721    ⋅        ⋅        ⋅
   ⋅         ⋅       -0.41959   ⋅        ⋅
   ⋅         ⋅         ⋅       0.71891   ⋅
   ⋅         ⋅         ⋅        ⋅       0.420247
```

Returning a diagonal matrix:

```jldoctest diaginit
julia> rr = diagonal_init(MersenneTwister(123), 5, 5; return_diag=true);

julia> rr isa Diagonal{Float32} && size(rr) == (5, 5)
true
```

"""
function diagonal_init(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        weight = randn, return_sparse::Bool = false,
        return_diag::Bool = false, kwargs...
    ) where {T <: Number}
    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dims...)
    self_loop!(rng, reservoir_matrix, weight; kwargs...)
    if return_diag
        return Diagonal(diag(reservoir_matrix))
    else
        return return_init_as(Val(return_sparse), reservoir_matrix)
    end
end

@doc raw"""
    wigner_init([rng], [T], dim.;
        std=1.0, std_diag=0.5, return_symmetric)

Create and return a dense random wigner initialized reservoir matrix.
We follow as outlined in [Verzelli2022](@cite) and previously [Inubushi2017](@cite)
The off-diagonal elements will be scaled by `std` while the diagonal elements will be scaled by `std_diag`.
if `2 std_diag == std`, then `std` machtes the resulting spectral radius of the matrix.

## Arguments

  - `rng`: Random number generator.
  - `T`: Type of the elements in the reservoir matrix.
    Default is `Float32`.
  - `dims`: Dimension of the (symmetric) reservoir matrix. Either a single integer or a pair of integers. Pair of integers must match.

## Keyword arguments

  - `std`: The desired scaling for the standard deviation of the off_diagonal elements.
    Defaults to 1.0.
  - `std_diag`: The desired scaling for the standard deviation of the diagonal elements.
    Defaults to 0.5.
  - `return_symmetric`: If `true`, returns a LinearAlgebra.Symmetric type matrix.
    Defaults to `false`.
    ## Examples

    Default kwargs:

    ```jldoctest diaginit
    julia> rr = wigner_init(MersenneTwister(123), 5, 5);

    julia> size(rr) == (5, 5) && eltype(rr) == Float32 && issymmetric(rr)
    true
    ```

    Returning a Symmetric matrix:

    ```jldoctest diaginit
    julia> rr = wigner_init(MersenneTwister(123), 5, 5; return_symmetric=true);

    julia> rr isa Symmetric{Float32} && size(rr) == (5, 5)
    true
    ```
    Returning with different standard deviation on diagonal and off diagonal:

    ```jldoctest diaginit
    julia> rr = wigner_init(MersenneTwister(123), 5, 5; std_diag=5, std=1e-3);

    julia> issymmetric(rr) && maximum(abs, diag(rr)) > maximum(abs, rr .- Diagonal(diag(rr)))
    true
    ```

"""
function wigner_init(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        std::Number = T(1.0), std_diag::Number = T(0.5),
        return_symmetric::Bool = false
    ) where {T <: Number}
    check_res_size(dims...)
    dim = dims[1]
    reservoir_matrix = DeviceAgnostic.zeros(rng, T, dim, dim)
    sqrt_dim = T(sqrt(dim))
    diag = std_diag / sqrt_dim
    off_diag = std / sqrt_dim
    for i in 1:dim
        reservoir_matrix[i, i] = diag * T(randn(rng))
        for j in (i + 1):dim
            reservoir_matrix[i, j] = off_diag * T(randn(rng))
            reservoir_matrix[j, i] = reservoir_matrix[i, j]
        end
    end
    if return_symmetric
        return Symmetric(reservoir_matrix)
    end
    return reservoir_matrix
end

@doc raw"""
    lower_triangular([rng], [T], dims...; radius=1.0, sparsity=0.9, return_sparse=false)

Create and return a sparse reservoir matrix with a lower triangular topology [Cossu2025](@cite).
This function populates the main diagonal and the immediately adjacent lower sub-diagonals 
with random uniform weights in the range `(-1, 1)` until the target `sparsity` is reached. 
It guarantees structural symmetry by only adding complete diagonals.

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix. Must be square.

## Keyword arguments

  - `radius`: The desired spectral radius of the reservoir. Defaults to 1.0.
  - `sparsity`: The exact target fraction of zero elements in the matrix. 
    To hit this target precisely while preventing spatial bias, 
    any remaining weights needed for the final partial sub-diagonal are randomly distributed across its indices. 
    Defaults to 0.9.
  - `return_sparse`: Flag for returning a `SparseMatrixCSC` instead of a dense matrix. 
    Setting to `true` requires `SparseArrays` to be loaded. Defaults to `false`.

## Examples

Default call:

```jldoctest lowertriangular
julia> W = lower_triangular(MersenneTwister(123), 5, 5);

julia> size(W) == (5, 5) && eltype(W) == Float32 && all(iszero, W[i, j] for i in axes(W, 1) for j in (i + 1):size(W, 2))
true
```

Returning a `SparseMatrixCSC`:

```jldoctest lowertriangular
julia> W_sparse = lower_triangular(MersenneTwister(123), 6, 6; sparsity=0.8, return_sparse=true);

julia> W_sparse isa SparseMatrixCSC{Float32} && size(W_sparse) == (6, 6)
true
```

Scaling to a custom spectral radius:

```jldoctest lowertriangular
julia> W_scaled = lower_triangular(MersenneTwister(123), Float16, 4, 4; radius=2.5);

julia> size(W_scaled) == (4, 4) && eltype(W_scaled) == Float16 && count(!iszero, W_scaled) >= 4
true
```
"""
function lower_triangular(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        radius = T(1.0), sparsity = 0.9, return_sparse = false
    ) where {T <: Number}

    throw_sparse_error(return_sparse)
    check_res_size(dims...)
    res_size = dims[1]

    reservoir_matrix = DeviceAgnostic.zeros(rng, T, res_size, res_size)

    weights = DeviceAgnostic.rand(rng, T, res_size) .* T(2.0) .- T(1.0)
    self_loop!(rng, reservoir_matrix, weights)

    target_non_zeros = round(Int, res_size * res_size * (1.0 - sparsity))
    current_non_zeros = res_size # from the self-loops
    shift = 1

    while current_non_zeros < target_non_zeros && shift < res_size
        diag_length = res_size - shift
        remaining_non_zeros = target_non_zeros - current_non_zeros
        if remaining_non_zeros >= diag_length
            # Fill the entire diagonal
            weights = DeviceAgnostic.rand(rng, T, diag_length) .* T(2.0) .- T(1.0)
            current_non_zeros += diag_length
        else
            # We only need a fraction of this diagonal to hit the exact target
            weights = DeviceAgnostic.zeros(rng, T, diag_length)

            # Randomly distribute the remaining_non_zeros weights to avoid biasing the top-left
            active_indices = Random.randperm(rng, diag_length)[1:remaining_non_zeros]
            weights[active_indices] = DeviceAgnostic.rand(rng, T, remaining_non_zeros) .* T(2.0) .- T(1.0)

            current_non_zeros += remaining_non_zeros
        end

        delay_line!(rng, reservoir_matrix, weights, shift)
        shift += 1
    end

    scale_radius!(reservoir_matrix, radius)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    band_init([rng], [T], dims...; radius=1.0, sparsity=0.9, return_sparse=false)

Create and return a sparse reservoir matrix with a band topology [Cossu2025](@cite).
This function populates the main diagonal (self-loops) and iteratively expands outward to the 
immediately adjacent lower (delay lines) and upper (backward connections) sub-diagonals 
with random uniform weights in the range `(-1, 1)` until the target `sparsity` is reached. 

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix. Must be square.

## Keyword arguments

  - `radius`: The desired spectral radius of the reservoir. Scaling is
    applied after the weights are drawn, so a very small radius can round
    small weights to zero in narrow element types (e.g. `Float16`);
    `radius = 0` returns a zero matrix. Defaults to 1.0.
  - `sparsity`: The approximate target fraction of zero elements in the matrix. 
    To closely approximate this target, if the required number of connections does not 
    completely fill the outermost active diagonals, the remaining weights are randomly 
    distributed across the available indices. Note: because lower sub-diagonals (delay lines) 
    are populated before their corresponding upper sub-diagonals (backward connections), 
    there is an inherent structural bias where the final partial band may favor lower connections. 
    The weights described here are the weights as drawn, before the spectral-radius scaling below.
    Defaults to 0.9.
  - `return_sparse`: Flag for returning a `SparseMatrixCSC` instead of a dense matrix. 
    Setting to `true` requires `SparseArrays` to be loaded. Defaults to `false`.

## Examples

Default call (creating a dense matrix with a banded structure):

```jldoctest bandinit
julia> W = band_init(MersenneTwister(123), 5, 5);

julia> size(W) == (5, 5) && eltype(W) == Float32 && count(!iszero, W) >= 5
true
```

Returning a SparseMatrixCSC 
(showing the exact sparsity random-allocation on the outer bands):
```jldoctest bandinit
julia> W_sparse = band_init(MersenneTwister(123), 6, 6; sparsity=0.6, return_sparse=true);

julia> W_sparse isa SparseMatrixCSC{Float32} && size(W_sparse) == (6, 6)
true
```

Scaling to a custom spectral radius with explicit typecasting:
```jldoctest bandinit
julia> W_scaled = band_init(MersenneTwister(123), Float16, 4, 4; radius=2.5);

julia> size(W_scaled) == (4, 4) && eltype(W_scaled) == Float16 && count(!iszero, W_scaled) >= 4
true
```
"""
function band_init(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        radius = T(1.0), sparsity = 0.9, return_sparse = false
    ) where {T <: Number}

    throw_sparse_error(return_sparse)
    check_res_size(dims...)

    # Sparsity value check
    if !(0 <= sparsity <= 1)
        throw(ArgumentError("sparsity must be in the range [0, 1], got $sparsity"))
    end

    res_size = dims[1]

    reservoir_matrix = DeviceAgnostic.zeros(rng, T, res_size, res_size)

    weights = DeviceAgnostic.rand(rng, T, res_size) .* T(2.0) .- T(1.0)
    self_loop!(rng, reservoir_matrix, weights)

    target_non_zeros = round(Int, res_size * res_size * (1.0 - sparsity))
    current_non_zeros = res_size # from the self-loops
    shift = 1

    while current_non_zeros < target_non_zeros && shift < res_size
        diag_length = res_size - shift
        remaining_non_zeros = target_non_zeros - current_non_zeros

        # Delay Line for Lower Diagonals
        fill_length_lower = min(diag_length, remaining_non_zeros)
        weights_lower = DeviceAgnostic.zeros(rng, T, diag_length)

        # Choose a random index and fill it with a value sampled from Uniform(-1, +1)
        lower_index = Random.randperm(rng, diag_length)[1:fill_length_lower]
        weights_lower[lower_index] = DeviceAgnostic.rand(rng, T, fill_length_lower) .* T(2.0) .- T(1.0)
        delay_line!(rng, reservoir_matrix, weights_lower, shift)
        current_non_zeros += fill_length_lower

        # Backward Connection for Upper Diagonals
        if current_non_zeros < target_non_zeros

            remaining_non_zeros -= fill_length_lower
            fill_length_upper = min(diag_length, remaining_non_zeros)
            weights_upper = DeviceAgnostic.zeros(rng, T, diag_length)

            # Choose a random index and fill it with a value sampled from Uniform(-1, +1)
            upper_index = Random.randperm(rng, diag_length)[1:fill_length_upper]
            weights_upper[upper_index] = DeviceAgnostic.rand(rng, T, fill_length_upper) .* T(2.0) .- T(1.0)
            backward_connection!(rng, reservoir_matrix, weights_upper, shift)

            current_non_zeros += fill_length_upper
        end

        shift += 1
    end

    scale_radius!(reservoir_matrix, radius)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

# Draw one uniform(-1, 1) weight of type `T`, redrawing the (exactly
# representable, e.g. `Float16(0.5)`) raw draw that maps to zero. A zero
# weight shared by a whole diagonal would erase that diagonal, silently
# drop the requested connections and can leave a zero spectral radius that
# `scale_radius!` cannot rescale.
function _nonzero_uniform_draw(rng::AbstractRNG, ::Type{T}) where {T <: Number}
    val = DeviceAgnostic.rand(rng, T) .* T(2.0) .- T(1.0)
    while iszero(val)
        val = DeviceAgnostic.rand(rng, T) .* T(2.0) .- T(1.0)
    end
    return val
end

@doc raw"""
    toeplitz_init([rng], [T], dims...; radius=1.0, sparsity=0.9, return_sparse=false)

Create and return a sparse reservoir matrix with a Toeplitz-like topology [Cossu2025](@cite).
This function builds outward from the main diagonal, generating a single random uniform weight 
in the range `(-1, 1)` for each diagonal and applying that identical weight to every active 
element along that specific diagonal. This structure is highly beneficial for 
minimal-complexity Echo State Networks (ESNs).

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix. Must be square.

## Keyword arguments

  - `radius`: The desired spectral radius of the reservoir. Scaling is
    applied after the weights are drawn, so a very small radius can round
    small weights to zero in narrow element types (e.g. `Float16`);
    `radius = 0` returns a zero matrix. Defaults to 1.0.
  - `sparsity`: The approximate target fraction of zero elements in the matrix. 
    To closely approximate this target, if the required number of connections does not 
    completely fill the outermost active diagonals, the remaining weights are randomly 
    distributed across the available indices. Note: because lower sub-diagonals (delay lines) 
    are populated before their corresponding upper sub-diagonals (backward connections), 
    there is an inherent structural bias where the final partial band may favor lower connections. 
    The weights described here are the weights as drawn, before the spectral-radius scaling below.
    Defaults to 0.9.
  - `return_sparse`: Flag for returning a `SparseMatrixCSC` instead of a dense matrix. 
    Setting to `true` requires `SparseArrays` to be loaded. Defaults to `false`.

## Examples

Default call (creating a dense matrix with shared weights along each diagonal):

```jldoctest toeplitz
julia> W = toeplitz_init(MersenneTwister(123), 5, 5; sparsity=0.5);

julia> size(W) == (5, 5) && eltype(W) == Float32 && all(W[i, i] == W[1, 1] for i in axes(W, 1))
true
```

Returning a SparseMatrixCSC (showing the exact sparsity gap on the outer bands):

```jldoctest toeplitz
julia> W_sparse = toeplitz_init(MersenneTwister(123), 6, 6; sparsity=0.6, return_sparse=true);

julia> W_sparse isa SparseMatrixCSC{Float32} && size(W_sparse) == (6, 6)
true
```
"""
function toeplitz_init(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        radius = T(1.0), sparsity = 0.9, return_sparse = false
    ) where {T <: Number}

    throw_sparse_error(return_sparse)
    check_res_size(dims...)

    # Sparsity value check
    if !(0 <= sparsity <= 1)
        throw(ArgumentError("sparsity must be in the range [0, 1], got $sparsity"))
    end

    res_size = dims[1]

    reservoir_matrix = DeviceAgnostic.zeros(rng, T, res_size, res_size)

    # 1. MAIN DIAGONAL: Generate one scalar, copy it across the whole diagonal
    main_val = _nonzero_uniform_draw(rng, T)
    weights = DeviceAgnostic.ones(rng, T, res_size) .* main_val
    self_loop!(rng, reservoir_matrix, weights)

    # Budget from the allocated matrix, not from `res_size * res_size`: with
    # narrow integer dimensions (e.g. `Int16(200)`) the product overflows
    # before it is converted to `Int`.
    target_non_zeros = round(Int, length(reservoir_matrix) * (1.0 - sparsity))
    current_non_zeros = res_size # from the self-loops
    shift = 1

    while current_non_zeros < target_non_zeros && shift < res_size
        diag_length = res_size - shift
        remaining_non_zeros = target_non_zeros - current_non_zeros

        # Delay Line for Lower Diagonals
        fill_length_lower = min(diag_length, remaining_non_zeros)
        weights_lower = DeviceAgnostic.zeros(rng, T, diag_length)

        # Generate ONE scalar value for the entire lower sub-diagonal
        lower_val = _nonzero_uniform_draw(rng, T)

        lower_index = Random.randperm(rng, diag_length)[1:fill_length_lower]
        weights_lower[lower_index] = DeviceAgnostic.ones(rng, T, fill_length_lower) .* lower_val
        delay_line!(rng, reservoir_matrix, weights_lower, shift)
        current_non_zeros += fill_length_lower

        # Backward Connection for Upper Diagonals
        if current_non_zeros < target_non_zeros
            remaining_non_zeros -= fill_length_lower
            fill_length_upper = min(diag_length, remaining_non_zeros)
            weights_upper = DeviceAgnostic.zeros(rng, T, diag_length)

            # Generate ONE scalar value for the entire upper sub-diagonal
            upper_val = _nonzero_uniform_draw(rng, T)

            upper_index = Random.randperm(rng, diag_length)[1:fill_length_upper]
            weights_upper[upper_index] = DeviceAgnostic.ones(rng, T, fill_length_upper) .* upper_val
            backward_connection!(rng, reservoir_matrix, weights_upper, shift)

            current_non_zeros += fill_length_upper
        end

        shift += 1
    end

    scale_radius!(reservoir_matrix, radius)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

@doc raw"""
    circulant_init([rng], [T], dims...; radius=1.0, sparsity=0.9, return_sparse=false)

Create and return a sparse reservoir matrix with a circulant-like topology [Cossu2025](@cite).
A circulant matrix is fully determined by one weight per wrapped diagonal: every element
on the same wrapped diagonal shares a single random uniform weight in the range `(-1, 1)`,
i.e. `W[i, j] = c[(j - i) mod n]`. This function builds outward from the main diagonal,
adding one wrapped diagonal at a time on each side (the lower side first, wrapping around
the corners, so the simple cycle is the first wrapped diagonal added) until the target
`sparsity` is reached. Note that, as with [`toeplitz_init`](@ref), a partially filled
outermost diagonal is only approximately circulant.

## Arguments

  - `rng`: Random number generator. Default is `Xoshiro(1234)`.
  - `T`: Type of the elements in the reservoir matrix. Use `Float16`,
    `Float32`, or `Float64` for `T`. The default is `Float32`.
  - `dims`: Dimensions of the reservoir matrix. Must be square.

## Keyword arguments

  - `radius`: The desired spectral radius of the reservoir. Scaling is
    applied after the weights are drawn, so a very small radius can round
    small weights to zero in narrow element types (e.g. `Float16`);
    `radius = 0` returns a zero matrix. Defaults to 1.0.
  - `sparsity`: The approximate target fraction of zero elements in the matrix.
    To closely approximate this target, if the required number of connections does not
    completely fill the outermost active wrapped diagonals, the remaining weights are
    randomly distributed across the available indices. The main diagonal is always
    selected, which caps the target sparsity at `1 - 1/n` for an `n × n` reservoir.
    That selection describes the weights as drawn, before the spectral-radius
    scaling: scaling can round a small drawn weight to zero in a narrow element
    type, so a selected diagonal may still come back empty.
    Defaults to 0.9.
  - `return_sparse`: Flag for returning a `SparseMatrixCSC` instead of a dense matrix.
    Setting to `true` requires `SparseArrays` to be loaded. Defaults to `false`.

## Examples

Default call (creating a dense matrix with shared weights along each wrapped diagonal):

```jldoctest circulant
julia> W = circulant_init(MersenneTwister(123), 5, 5; sparsity=0.5);

julia> size(W) == (5, 5) && eltype(W) == Float32
true
```

With `sparsity=0.0` every wrapped diagonal is filled as drawn (before the
spectral-radius scaling), so the matrix is exactly circulant: shifting every
row and column cyclically leaves it unchanged.

```jldoctest circulant
julia> W_full = circulant_init(MersenneTwister(123), 5, 5; sparsity=0.0);

julia> all(W_full[i, j] == W_full[mod1(i + 1, 5), mod1(j + 1, 5)] for i in 1:5, j in 1:5)
true
```

Returning a SparseMatrixCSC:

```jldoctest circulant
julia> W_sparse = circulant_init(MersenneTwister(123), 6, 6; sparsity=0.6, return_sparse=true);

julia> W_sparse isa SparseMatrixCSC{Float32} && size(W_sparse) == (6, 6)
true
```

Scaling to a custom spectral radius:

```jldoctest circulant
julia> W_scaled = circulant_init(MersenneTwister(123), Float16, 4, 4; radius=2.5);

julia> size(W_scaled) == (4, 4) && eltype(W_scaled) == Float16 && count(!iszero, W_scaled) >= 4
true
```
"""
function circulant_init(
        rng::AbstractRNG, ::Type{T}, dims::Integer...;
        radius = T(1.0), sparsity = 0.9, return_sparse = false
    ) where {T <: Number}

    throw_sparse_error(return_sparse)
    check_res_size(dims...)

    # Sparsity value check
    if !(0 <= sparsity <= 1)
        throw(ArgumentError("sparsity must be in the range [0, 1], got $sparsity"))
    end

    res_size = dims[1]

    reservoir_matrix = DeviceAgnostic.zeros(rng, T, res_size, res_size)

    # 1. MAIN DIAGONAL: Generate one scalar, copy it across the whole diagonal
    main_val = _nonzero_uniform_draw(rng, T)
    weights = DeviceAgnostic.ones(rng, T, res_size) .* main_val
    self_loop!(rng, reservoir_matrix, weights)

    # Budget from the allocated matrix, not from `res_size * res_size`: with
    # narrow integer dimensions (e.g. `Int16(200)`) the product overflows
    # before it is converted to `Int`.
    target_non_zeros = round(Int, length(reservoir_matrix) * (1.0 - sparsity))
    current_non_zeros = res_size # from the self-loops
    shift = 1

    # Wrapped diagonals come in pairs (k = shift and k = res_size - shift), one on
    # each side of the main diagonal. At shift == res_size / 2 (even sizes) the pair
    # coincides into a single wrapped diagonal, filled only once.
    while current_non_zeros < target_non_zeros && 2 * shift <= res_size
        lower_k = res_size - shift
        upper_k = shift
        ks = lower_k == upper_k ? (lower_k,) : (lower_k, upper_k)
        for k in ks
            current_non_zeros >= target_non_zeros && break
            remaining_non_zeros = target_non_zeros - current_non_zeros
            fill_length = min(res_size, remaining_non_zeros)

            # Generate ONE scalar value for the entire wrapped diagonal
            diag_val = _nonzero_uniform_draw(rng, T)

            # A wrapped diagonal has exactly res_size entries: (i, mod1(i + k, res_size)).
            # If only part of it is needed, distribute the weights randomly across it.
            active_rows = Random.randperm(rng, res_size)[1:fill_length]
            for i in active_rows
                reservoir_matrix[i, mod1(i + k, res_size)] = diag_val
            end
            current_non_zeros += fill_length
        end
        shift += 1
    end

    scale_radius!(reservoir_matrix, radius)

    return return_init_as(Val(return_sparse), reservoir_matrix)
end

### fallbacks
#fallbacks for initializers #eventually to remove once migrated to WeightInitializers.jl
for initializer in (
        :rand_sparse, :delay_line, :delayline_backward, :cycle_jumps,
        :simple_cycle, :pseudo_svd, :chaotic_init, :scaled_rand, :weighted_init,
        :weighted_minimal, :informed_init, :minimal_init, :chebyshev_mapping,
        :logistic_mapping, :modified_lm, :low_connectivity, :lower_triangular, :double_cycle,
        :selfloop_cycle, :selfloop_backward_cycle, :selfloop_delayline_backward, :selfloop_forwardconnection,
        :forward_connection, :true_doublecycle, :block_diagonal, :permutation_init,
        :diagonal_init, :wigner_init, :rand_hyper, :band_init, :toeplitz_init,
        :dale_sparse, :scale_free, :small_world, :circulant_init,
    )
    @eval begin
        function ($initializer)(dims::Integer...; kwargs...)
            return $initializer(Utils.default_rng(), Float32, dims...; kwargs...)
        end
        function ($initializer)(rng::AbstractRNG, dims::Integer...; kwargs...)
            return $initializer(rng, Float32, dims...; kwargs...)
        end
        function ($initializer)(::Type{T}, dims::Integer...; kwargs...) where {T <: Number}
            return $initializer(Utils.default_rng(), T, dims...; kwargs...)
        end

        # Partial application
        function ($initializer)(rng::AbstractRNG; kwargs...)
            return PartialFunction.Partial{Nothing}($initializer, rng, kwargs)
        end
        function ($initializer)(::Type{T}; kwargs...) where {T <: Number}
            return PartialFunction.Partial{T}($initializer, nothing, kwargs)
        end
        function ($initializer)(rng::AbstractRNG, ::Type{T}; kwargs...) where {T <: Number}
            return PartialFunction.Partial{T}($initializer, rng, kwargs)
        end
        function ($initializer)(; kwargs...)
            return PartialFunction.Partial{Nothing}($initializer, nothing, kwargs)
        end
    end
end
