using Documenter, LinearMaps

# types are printed without module name only if they are available in Main, as in the REPL
@eval Main using LinearMaps

# doctest outputs contain `Int64`, so they only match on 64-bit systems
Sys.WORD_SIZE == 64 && doctest(LinearMaps)
