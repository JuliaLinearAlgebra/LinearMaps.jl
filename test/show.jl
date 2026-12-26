using Test, LinearMaps, LinearAlgebra

@testset "show" begin
    A = rand(3, 3)
    L = LinearMap(A)
    W = "  3×3 $(LinearMaps.WrappedMap){Float64} of\n    " * summary(A)
    F = lu(A)
    @test sprint(show, InverseMap(L)) == "3×3 $InverseMap{Float64} of\n" * W
    @test sprint(show, InverseMap(F)) == "3×3 $InverseMap{Float64} of\n  " * summary(F)
    @test sprint(show, LinearMap(L, (4, 4); offset=(1, 1))) == "4×4 $(LinearMaps.EmbeddedMap){Float64} of\n" * W
    @test sprint(show, khatrirao(L, A)) == "9×3 $(LinearMaps.KhatriRaoMap){Float64} with 2 maps:\n$W\n  " * summary(A)
    @test sprint(show, facesplitting(A, A)) ==
        "3×9 $(LinearMaps.FaceSplittingMap){Float64} with 2 maps:\n  $(summary(A))\n  $(summary(A))"
    # long lists of maps are truncated
    for n in (1, 2, 11, 12, 20)
        S = sum(fill(L, n))
        lines = split(sprint(show, S), '\n')
        @test length(lines) == 1 + (n > 11 ? 2 * 11 + 1 : 2n)
        @test count(==("  ⋮"), lines) == (n > 11)
        @test length(split(sprint(show, S; context=:limit => false), '\n')) == 1 + 2n
    end
end
