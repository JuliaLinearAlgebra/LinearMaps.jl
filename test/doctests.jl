using Documenter, LinearMaps

# doctest outputs contain `Int64`, so they only match on 64-bit systems
Sys.WORD_SIZE == 64 && doctest(LinearMaps)
