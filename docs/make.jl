using Documenter, DocumenterCitations, DocumenterInterLinks, ReservoirComputing,
    ReservoirComputingBenchmarks, SparseArrays, Test

DocMeta.setdocmeta!(
    ReservoirComputing,
    :DocTestSetup,
    :(using ReservoirComputing, Random, SparseArrays, LinearAlgebra, Test);
    recursive = true,
)

DocMeta.setdocmeta!(
    ReservoirComputingBenchmarks,
    :DocTestSetup,
    :(using ReservoirComputingBenchmarks, ReservoirComputing, Random);
    recursive = true,
)

cp("./docs/Manifest.toml", "./docs/src/assets/Manifest.toml"; force = true)
cp("./docs/Project.toml", "./docs/src/assets/Project.toml"; force = true)

ENV["PLOTS_TEST"] = "true"
ENV["GKSwstype"] = "100"
include("pages.jl")
mathengine = Documenter.MathJax()

bib = CitationBibliography(
    joinpath(@__DIR__, "src", "refs.bib");
    style = :authoryear
)

links = InterLinks(
    "Lux" => "https://lux.csail.mit.edu/stable/"
)

const RCBenchmarksExt = Base.get_extension(
    ReservoirComputingBenchmarks, :RCBenchmarksReservoirComputingExt
)

makedocs(;
    modules = [ReservoirComputing, ReservoirComputingBenchmarks, RCBenchmarksExt],
    sitename = "ReservoirComputing.jl",
    clean = true,
    doctest = true,
    checkdocs = :exports,
    linkcheck = false,
    plugins = [links, bib],
    format = Documenter.HTML(;
        mathengine,
        assets = ["assets/favicon.ico"],
        canonical = "https://docs.sciml.ai/ReservoirComputing/stable/"
    ),
    pages = pages
)

deploydocs(;
    repo = "github.com/SciML/ReservoirComputing.jl.git",
    push_preview = true
)
