# ReservoirComputing.jl

ReservoirComputing.jl is a versatile and user-friendly Julia package designed
for the implementation of Reservoir Computing models, such as Echo State Networks (ESNs),
liquid state machines, and conceptors.
Reservoir Computing expands the input data into a higher-dimensional
space, leveraging regression techniques for effective model training.
This approach can be thought as a kernel method with an explicit kernel trick.

!!! info "Introductory material"
    
    This library assumes some basic knowledge of Reservoir Computing.
    For a good introduction, we suggest the following papers:
    the first two are the seminal papers about ESN and liquid state machines,
    the others are in-depth review papers that should cover all the needed
    information. For the majority of the algorithms implemented in this library
    we cited in the documentation the original work introducing them.
    If you ever are in doubt about a method or a function just type `? function`
    in the Julia REPL to read the relevant notes.
    
      - Jaeger, Herbert: The “echo state” approach to analyzing and training
          recurrent neural networks-with an erratum note.
      - Maass W, Natschläger T, Markram H: Real-time computing without
          stable states: a new framework for neural computation based on
          perturbations.
      - Lukoševičius, Mantas: A practical guide to applying echo state networks.
          Neural networks: Tricks of the trade.
      - Lukoševičius, Mantas, and Herbert Jaeger: Reservoir computing approaches
          to recurrent neural network training.

!!! info "Performance tip"
    
    For faster computations on the CPU it is suggested to add `using MKL`
    to the script. For clarity's sake this library will not be indicated 
    under every example in the documentation.
    
!!! warn "Lux's states vs reservoir computing states"
    
    ReservoirComputing.jl builds on Lux.jl. As such, it inherits the model’s states `st`
    juggling and naming. This contrasts with the naming of the internal expansions
    of the input data, which in reservoir computing literature are also known as states.
    Since we cannot avoid using the same name for two different things, we tried to make
    it as explicit as possible in the documentation when we refer to one or the other.
    If you feel that this is causing confusion in some places, please open an issue!


## Upgrading

If you are updating from a `0.12` release toward v1, see
[Migrating to v1](migration_to_v1.md) for renames, removals, and behavior changes.

## Installation

To install ReservoirComputing.jl, ensure you have Julia version 1.10 or higher.
Follow these steps:

1. Open the Julia command line.
2. Enter the Pkg REPL mode by pressing ].
3. Type `add ReservoirComputing` and press Enter.

Alternatively, do:

```julia
using Pkg
Pkg.add("ReservoirComputing")
```

For a more customized installation or to contribute to the package,
consider cloning the repository:

```julia
using Pkg
Pkg.add(url = "https://github.com/SciML/ReservoirComputing.jl.git")
```

or `dev` the package.

## Features Overview

- Base layers for reservoir computing model construction
  such as [`ReservoirChain`](@ref).
- Additional, lower level building blocks for custom reservoir computers,
  such as [`Collect`](@ref), [`ESNCell`](@ref), [`ES2NCell`](@ref),
  [`DelayLayer`](@ref), [`NonlinearFeaturesLayer`](@ref), [`LinearReadout`](@ref),
  [`SVMReadout`](@ref), and more.
- Fully built models:
    + ESN variations:
        * [Echo state networks](https://doi.org/10.1126/science.1091277)  [`ESN`](@ref)
        * [Echo state networks with delays](https://doi.org/10.1063/5.0258250)  [`DelayESN`](@ref)/[`InputDelayESN`](@ref)/[`StateDelayESN`](@ref)
        * [Edge of stability echo state networks](https://doi.org/10.1109/tnnls.2024.3400045)  [`ES2N`](@ref)
        * [Euler state networks](https://doi.org/10.1016/j.neucom.2024.127411)  [`EuSN`](@ref)
        * [Hybrid echo state networks](https://doi.org/10.1063/1.5028373)  [`HybridESN`](@ref)
        * [Neuromorphic reservoir computing](https://doi.org/10.1063/5.0282708)  [`EIESN`](@ref)/[`AdditiveEIESN`](@ref)
        * [Support vector echo-state machine](https://doi.org/10.1109/TNN.2006.885113)  [`SVESM`](@ref)
        * [Residual echo state networks](https://doi.org/10.1016/j.neucom.2024.127966)  [`ResESN`](@ref)
        * [Reservoir memory networks](https://doi.org/10.14428/ESANN/2024.ES2024-117) [`RMNCell`](@ref)/[`RMNESN`](@ref)/[`RMNResESN`](@ref)
        * [Deep echo state networks](https://doi.org/10.1016/j.neunet.2018.08.002)  [`DeepESN`](@ref)
        * [Local information flow echo state network](https://doi.org/10.1007/s11071-025-10942-6)  [`LIFESN`](@ref)
    + [Liquid state machines](https://doi.org/10.1162/089976602760407955)  [`LSM`](@ref)
    + [Conceptors](https://arxiv.org/abs/1403.3369)  [`Conceptor`](@ref)
    + [Next generation reservoir computing](https://doi.org/10.1038/s41467-021-25801-2)  [`NGRC`](@ref)
    + [Reservoir computing with cellular automata](https://arxiv.org/abs/1410.0162)  [`RECA`](@ref)
- Wrappers:
    + [Deep reservoirs](https://doi.org/10.1016/j.neunet.2018.08.002)  [`DeepReservoir`](@ref)
    + [Local information flow](https://doi.org/10.1007/s11071-025-10942-6)  [`LocalInformationFlow`](@ref)
- Continuous time reservoirs:
    + [`SciMLProblemReservoir`](@ref)
    + [Continuous-time echo state networks](https://doi.org/10.1007/978-3-642-35289-8_36)  [`ContinuousESN`](@ref)
- 20+ reservoir initializers and 5+ input layer initializers
- 5+ reservoir states modification algorithms
- Sparse matrix computation through
  [SparseArrays.jl](https://docs.julialang.org/en/v1/stdlib/SparseArrays/)
- `StateSpaceSet` inputs and outputs for `train` and `predict` through
  [StateSpaceSets.jl](https://github.com/JuliaDynamics/StateSpaceSets.jl)
- Multiple training algorithms via [LIBSVM.jl](https://github.com/JuliaML/LIBSVM.jl)
  and [MLJLinearModels.jl](https://github.com/JuliaAI/MLJLinearModels.jl)
- Ridge training via [LinearSolve.jl](https://github.com/SciML/LinearSolve.jl)
  (LinearSolve's `QRFactorization`, reexported by ReservoirComputing, is the default;
  other algorithms selectable)
- Online training with recursive least squares
  
## Contributing

Contributions to ReservoirComputing.jl are highly encouraged and appreciated.
Whether it's through implementing new RC model variations,
enhancing documentation, adding examples, or any improvement,
your contribution is valuable.
We welcome posts of relevant papers or ideas in the issues section.
For deeper insights into the library's functionality, the API section in the
documentation is a great resource. For any queries not suited for issues,
please reach out to the lead developers via Slack or email.
See [CONTRIBUTING.md](https://github.com/SciML/ReservoirComputing.jl/blob/master/CONTRIBUTING.md).

## Citing

If you use ReservoirComputing.jl in your work, we kindly ask you to cite it.
Here is the BibTeX entry for your convenience:

```bibtex
@article{martinuzzi2022reservoircomputing,
  author = {Francesco Martinuzzi and Chris Rackauckas and Anas Abdelrehim and Miguel D. Mahecha and Karin Mora},
  title = {ReservoirComputing.jl: An Efficient and Modular Library for Reservoir Computing Models},
  journal = {Journal of Machine Learning Research},
  year = {2022},
  volume = {23},
  number = {288},
  pages = {1--8},
  url = {http://jmlr.org/papers/v23/22-0611.html}
}
```

## Reproducibility

```@raw html
<details><summary>The documentation of this SciML package was built using these direct dependencies,</summary>
```

```@example
using Pkg # hide
Pkg.status() # hide
```

```@raw html
</details>
```

```@raw html
<details><summary>and using this machine and Julia version.</summary>
```

```@example
using InteractiveUtils # hide
versioninfo() # hide
```

```@raw html
</details>
```

```@raw html
<details><summary>A more complete overview of all dependencies and their versions is also provided.</summary>
```

```@example
using Pkg # hide
Pkg.status(; mode=PKGMODE_MANIFEST) # hide
```

```@raw html
</details>
```

```@eval
using TOML
using Markdown
version = TOML.parse(read("../../Project.toml", String))["version"]
name = TOML.parse(read("../../Project.toml", String))["name"]
link_manifest = "https://github.com/SciML/" * name * ".jl/tree/gh-pages/v" * version *
                "/assets/Manifest.toml"
link_project = "https://github.com/SciML/" * name * ".jl/tree/gh-pages/v" * version *
               "/assets/Project.toml"
Markdown.parse("""You can also download the
[manifest]($link_manifest)
file and the
[project]($link_project)
file.
""")
```
