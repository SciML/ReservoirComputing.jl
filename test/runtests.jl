using SciMLTesting

# The Core folder-discovery mode runs each top-level `test/*.jl` file in its own
# `@safetestset` module, in sorted order, in a single Julia process. A signal 11
# kills the process and `Pkg.test` reports only the last printed Test Summary,
# so the 10-15 s gap observed after `Core/deprecated.jl` on the minimum-dependency
# (`downgrade.yml`, Julia 1.10.14) was not attributable: it could have been
# teardown of the `deprecated.jl` module or startup of `inits_tests.jl`. The files
# themselves now print a flushed start marker (see `test/inits_tests.jl`) so the
# next signal 11 is localized to the file that was running. No bounds, compat or
# assertion is changed here.
run_tests()
