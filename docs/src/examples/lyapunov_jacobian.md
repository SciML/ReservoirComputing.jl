# Closed-loop Jacobian and Lyapunov exponents

During autonomous prediction, a trained [`ESN`](@ref) defines a closed-loop
dynamical system on its reservoir state space. Differentiating that map along a
trajectory gives the tangent-space dynamics needed to estimate the Lyapunov
spectrum directly from data, following [Pathak2017](@cite).

## Training on Lorenz

We integrate the Lorenz system ($\sigma = 10$, $\rho = 28$, $\beta = 8/3$) with
`ABM54()` and train an [`ESN`](@ref) with [`NLAT1`](@ref) to predict one step
ahead. Using `Float64` initializers avoids mixed-precision arithmetic against
the ODE trajectory, and `radius = 0.1` keeps spurious reservoir exponents well
below the physical spectrum (examined in the final section).

```@example lyapunov
using ReservoirComputing
using LuxCore: setup, apply
using OrdinaryDiffEqAdamsBashforthMoulton
using LinearAlgebra, Random, Plots

function lorenz!(du, u, p, t)
    du[1] = 10.0 * (u[2] - u[1])
    du[2] = u[1] * (28.0 - u[3]) - u[2]
    du[3] = u[1] * u[2] - (8 / 3) * u[3]
end

dt = 0.02
prob = ODEProblem(lorenz!, [1.0, 0.0, 0.0], (0.0, 300.0))
sol = solve(prob, ABM54(); dt = dt)
data = reduce(hcat, sol.u)

shift, train_len = 500, 10_000
input_data = data[:, shift:(shift + train_len - 1)]
target_data = data[:, (shift + 1):(shift + train_len)]

rng = MersenneTwister(17)
esn = ESN(
    3, 300, 3;
    init_reservoir = rand_sparse(Float64; radius = 0.1, sparsity = 6 / 300),
    init_input = weighted_init(Float64; scaling = 0.1),
    state_modifiers = NLAT1,
)
ps, st = setup(rng, esn)
ps, st = train(
    esn, input_data, target_data, ps, st;
    objective = RidgeRegression(1.0e-7), washout = 200,
)
nothing # hide
```

## Closed-loop map and Jacobian

With a linear readout and [`NLAT1`](@ref) modifier, feeding the predicted output
back as the next input defines the map $\mathbf{x}_{t+1} = F(\mathbf{x}_t)$:

```math
\begin{aligned}
    \mathbf{z} &= \mathrm{NLAT1}(\mathbf{x}), \\
    \mathbf{u} &= \mathbf{W}_{\text{out}}\, \mathbf{z}, \\
    \mathbf{a} &= \mathbf{W}_{\text{in}}\, \mathbf{u} + \mathbf{W}_r\, \mathbf{x} + \mathbf{b}, \\
    F(\mathbf{x}) &= (1 - \alpha)\, \mathbf{x} + \alpha \tanh(\mathbf{a}).
\end{aligned}
```

Since [`NLAT1`](@ref) is elementwise, its Jacobian
$M(\mathbf{x}) = \mathrm{diag}(\mathbf{m})$ has entries $m_i = 2x_i$ for odd
$i$ and $m_i = 1$ for even $i$. Applying the chain rule gives

```math
DF(\mathbf{x}) = (1 - \alpha)\, \mathbf{I}
    + \alpha\, \mathrm{diag}\!\bigl(1 - \tanh^2(\mathbf{a})\bigr)
      \bigl(\mathbf{W}_r + \mathbf{W}_{\text{in}} \mathbf{W}_{\text{out}} M(\mathbf{x})\bigr).
```

First we express $F$ using `LuxCore.apply` and confirm it matches [`predict`](@ref)
in closed loop. Step 1 of [`predict`](@ref) is driven by `initialdata` to obtain
the starting carry; every subsequent transition is $F(\mathbf{x}_t)$.

```@example lyapunov
function closed_loop_step(esn, reservoir_state::AbstractVector, ps, st)
    features = reservoir_state
    for (modifier, ps_mod, st_mod) in
        zip(esn.state_modifiers, ps.state_modifiers, st.state_modifiers)
        features, _ = apply(modifier, features, ps_mod, st_mod)
    end
    readout_out, _ = apply(esn.readout, features, ps.readout, st.readout)
    (next_state, _), _ = apply(
        esn.reservoir.cell,
        (readout_out, (reservoir_state,)),
        ps.reservoir,
        st.reservoir.cell,
    )
    return vec(next_state)
end

n_check = 50
initial_input = target_data[:, end]
predicted, _ = predict(esn, n_check, ps, st; initialdata = initial_input)
_, st_step = apply(esn, initial_input, ps, st)
rolled_state = vec(first(st_step.reservoir.carry))

max_rollout_err = 0.0
for step in 2:n_check
    global rolled_state = closed_loop_step(esn, rolled_state, ps, st)
    readout_out, _ = apply(esn.readout, NLAT1(rolled_state), ps.readout, st.readout)
    global max_rollout_err = max(max_rollout_err, maximum(abs.(readout_out .- predicted[:, step])))
end
println("max rollout error vs predict: ", max_rollout_err)
```

For the analytical Jacobian, scaling the columns of $\mathbf{W}_{\text{out}}$
by $\mathbf{m}$ forms $\mathbf{W}_{\text{out}} M(\mathbf{x})$ without
allocating an $N_r \times N_r$ diagonal matrix.

```@example lyapunov
function closed_loop_jacobian(esn, reservoir_state::AbstractVector, ps)
    input_matrix = ps.reservoir.input_matrix
    reservoir_matrix = ps.reservoir.reservoir_matrix
    readout_weight = ps.readout.weight
    bias = hasproperty(ps.reservoir, :bias) ? ps.reservoir.bias : nothing

    preactivation = input_matrix * (readout_weight * NLAT1(reservoir_state)) .+
        reservoir_matrix * reservoir_state
    bias !== nothing && (preactivation = preactivation .+ bias)
    state_eltype = eltype(preactivation)
    raw_leak = esn.reservoir.cell.leak_coefficient
    leak = raw_leak isa Number ? convert(state_eltype, raw_leak) :
        convert.(state_eltype, raw_leak)

    dphi = one(state_eltype) .- tanh.(preactivation) .^ 2
    mod_diag = [
        isodd(i) ? 2 * reservoir_state[i] : one(state_eltype)
        for i in eachindex(reservoir_state)
    ]
    jac = (leak .* dphi) .* (reservoir_matrix .+ input_matrix * (readout_weight .* mod_diag'))
    view(jac, diagind(jac)) .+= one(state_eltype) .- leak
    return jac
end

probe_state = vec(first(st.reservoir.carry))
jac_analytical = closed_loop_jacobian(esn, probe_state, ps)

eps_fd = 1.0e-6
jac_fd = similar(jac_analytical)
for j in eachindex(probe_state)
    state_plus = copy(probe_state)
    state_minus = copy(probe_state)
    state_plus[j] += eps_fd
    state_minus[j] -= eps_fd
    jac_fd[:, j] .= (
        closed_loop_step(esn, state_plus, ps, st) .-
            closed_loop_step(esn, state_minus, ps, st)
    ) ./ (2 * eps_fd)
end
println("max |J_analytical - J_fd|: ", maximum(abs.(jac_analytical .- jac_fd)))
```

For other activations, readout activations, or custom `state_modifiers`,
`ForwardDiff.jl` differentiates `closed_loop_step` directly:

```julia
using ForwardDiff
jac_ad = ForwardDiff.jacobian(state -> closed_loop_step(esn, state, ps, st), probe_state)
```

## Lyapunov spectrum along the trajectory

To compute the leading $k$ Lyapunov exponents, propagate an orthonormal
$N_r \times k$ tangent basis $\mathbf{Q}_t$ with repeated QR
re-orthonormalization:

```math
\mathbf{Q}_{t+1} \mathbf{R}_{t+1} = \mathrm{qr}\!\bigl(DF(\mathbf{x}_t)\mathbf{Q}_t\bigr),
\qquad
\lambda_i(T) = \frac{1}{T \Delta t} \sum_{t=1}^{T} \log \lvert R_{t+1}[i, i] \rvert.
```

Because only the product $DF(\mathbf{x}_t)\mathbf{Q}_t$ is needed, each step
applies the Jacobian directly to the $k$ columns of $\mathbf{Q}_t$ instead of
forming a dense $N_r \times N_r$ matrix.

```@example lyapunov
function lyapunov_spectrum(
        esn, initial_state::AbstractVector, ps, dt::Real,
        n_steps::Integer, n_exponents::Integer; warmup::Integer = 500,
    )
    input_matrix = ps.reservoir.input_matrix
    reservoir_matrix = ps.reservoir.reservoir_matrix
    readout_weight = ps.readout.weight
    bias = hasproperty(ps.reservoir, :bias) ? ps.reservoir.bias : nothing
    state_eltype = eltype(initial_state)
    raw_leak = esn.reservoir.cell.leak_coefficient
    leak = raw_leak isa Number ? convert(state_eltype, raw_leak) :
        convert.(state_eltype, raw_leak)
    one_minus_leak = one(state_eltype) .- leak

    reservoir_state = copy(initial_state)
    for _ in 1:warmup
        preactivation = input_matrix * (readout_weight * NLAT1(reservoir_state)) .+
            reservoir_matrix * reservoir_state
        bias !== nothing && (preactivation = preactivation .+ bias)
        reservoir_state = one_minus_leak .* reservoir_state .+
            leak .* tanh.(preactivation)
    end

    n_reservoir = length(reservoir_state)
    tangent_basis = Matrix(
        qr(randn(MersenneTwister(123), state_eltype, n_reservoir, n_exponents)).Q
    )
    mod_diag = similar(reservoir_state)
    lyap_sum = zeros(state_eltype, n_exponents)
    history = Matrix{state_eltype}(undef, n_exponents, n_steps)

    for step in 1:n_steps
        preactivation = input_matrix * (readout_weight * NLAT1(reservoir_state)) .+
            reservoir_matrix * reservoir_state
        bias !== nothing && (preactivation = preactivation .+ bias)
        hidden_state = tanh.(preactivation)
        dphi = one(state_eltype) .- hidden_state .^ 2
        for i in eachindex(reservoir_state)
            mod_diag[i] = isodd(i) ? 2 * reservoir_state[i] : one(state_eltype)
        end
        dpreactivation = input_matrix * (readout_weight * (mod_diag .* tangent_basis)) .+
            reservoir_matrix * tangent_basis
        propagated = one_minus_leak .* tangent_basis .+ (leak .* dphi) .* dpreactivation
        fact = qr!(propagated)
        tangent_basis = Matrix(fact.Q)
        for j in 1:n_exponents
            lyap_sum[j] += log(abs(fact.R[j, j]))
            history[j, step] = lyap_sum[j] / (step * dt)
        end
        reservoir_state = one_minus_leak .* reservoir_state .+ leak .* hidden_state
    end
    return lyap_sum ./ (n_steps * dt), history
end

n_steps = 10_000
exponents, history = lyapunov_spectrum(esn, probe_state, ps, dt, n_steps, 5)
kaplan_yorke = 2 + (exponents[1] + exponents[2]) / abs(exponents[3])

println("ESN exponents (1:4):  ", round.(exponents[1:4]; digits = 4))
println("sum(1:3):             ", round(sum(exponents[1:3]); digits = 4), "  (Lorenz: -13.6667)")
println("Kaplan-Yorke dim:     ", round(kaplan_yorke; digits = 4), "  (Lorenz: 2.0621)")
```

```@example lyapunov
ref_lyap = [0.9056, 0.0, -14.5723]
times = (1:n_steps) .* dt
stride = 10
idx = stride:stride:n_steps

top_plot = plot(
    times[idx], history[1, idx];
    label = "λ₁ (ESN)", ylabel = "exponent", ylims = (-0.5, 1.8),
)
plot!(top_plot, times[idx], history[2, idx]; label = "λ₂ (ESN)")
hline!(top_plot, ref_lyap[1:2]; color = :black, linestyle = :dash, label = "Lorenz ref")

bot_plot = plot(
    times[idx], history[3, idx];
    label = "λ₃ (ESN)", xlabel = "t", ylabel = "exponent", ylims = (-17.0, -12.0),
)
hline!(bot_plot, [ref_lyap[3]]; color = :black, linestyle = :dash, label = "Lorenz ref")

plot(top_plot, bot_plot; layout = (2, 1), size = (700, 500))
```

## Spurious reservoir exponents and spectral radius

An $N_r$-node ESN has $N_r$ Lyapunov exponents: three correspond to the Lorenz
attractor and the rest are spurious reservoir modes. Larger spectral radii slow
down the decay of those spurious modes; at the `radius = 1.2` forecasting setup
from [Chaos forecasting with an ESN](../tutorials/lorenz_basic.md), they can
sit above $\lambda_3 = -14.5723$ and mask it even when $\lambda_1$ and
$\lambda_2$ match well.

```@example lyapunov
rng_high = MersenneTwister(17)
esn_high = ESN(
    3, 300, 3;
    init_reservoir = rand_sparse(Float64; radius = 1.2, sparsity = 6 / 300),
    init_input = weighted_init(Float64; scaling = 0.1),
    state_modifiers = NLAT1,
)
ps_high, st_high = setup(rng_high, esn_high)
ps_high, st_high = train(
    esn_high, input_data, target_data, ps_high, st_high;
    objective = RidgeRegression(1.0e-7), washout = 200,
)
probe_high = vec(first(st_high.reservoir.carry))
exponents_high, _ = lyapunov_spectrum(esn_high, probe_high, ps_high, dt, n_steps, 5)

println("radius = 0.1 (1:5): ", round.(exponents; digits = 3))
println("radius = 1.2 (1:5): ", round.(exponents_high; digits = 3))
```

```@example lyapunov
scatter(
    1:5, exponents;
    label = "radius = 0.1", markersize = 6,
    xlabel = "index", ylabel = "Lyapunov exponent",
    xticks = 1:5, ylims = (-100, 10),
)
scatter!(1:5, exponents_high; label = "radius = 1.2", markersize = 6, marker = :diamond)
scatter!(1:3, ref_lyap; label = "Lorenz ref", markersize = 7, marker = :xcross, color = :black)
```
