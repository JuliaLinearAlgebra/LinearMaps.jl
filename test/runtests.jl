using LinearMaps, ParallelTestRunner

# Every other file in this directory is run in its own module, distributed over several
# processes. To run selected files only, use, e.g.,
# `Pkg.test("LinearMaps"; test_args=["blockmap", "kronecker"])`.
runtests(LinearMaps, ARGS)
