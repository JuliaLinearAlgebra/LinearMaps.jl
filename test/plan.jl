using Test, LinearMaps, LinearAlgebra

iip(M) = LinearMap{eltype(M)}((y, x) -> mul!(y, M, x), (y, x) -> mul!(y, M', x), size(M)...; ismutating=true)
oop(M) = LinearMap{eltype(M)}(x -> M * x, x -> M' * x, size(M)...; ismutating=false)
alloc(y, L, x, αβ...) = (mul!(y, L, x, αβ...); @allocated mul!(y, L, x, αβ...))

@testset "plans for scaled maps" begin
    D = LinearMap(Diagonal(rand(500)))
    H = LinearMap{Float64}(cumsum!, (y, x) -> reverse!(cumsum!(y, reverse(x))), 500; ismutating=true)
    for z in (rand(500), rand(500, 3))
        K = 2D * H
        for (Q, K) in ((LinearMaps.plan(K, z), K), (LinearMaps.plan(K, z)', K'))
            @test mul!(copy(z), Q, z, 2, 3) ≈ mul!(copy(z), K, z, 2, 3)
        end
        @test alloc(copy(z), LinearMaps.plan(K, z), z, 2.0, 3.0) < 500
    end
end

@testset "plans for linear combinations" begin
    A, B, C, D = rand(200, 300), rand(ComplexF64, 200, 300), rand(200, 100), rand(100, 300)
    for (L, M, inplace) in ((iip(A) + 2LinearMap(B), A + 2B, true),
                            (oop(A) + iip(B), A + B, false),
                            (3(iip(C) * iip(D) + iip(A)), 3(C * D + A), true),
                            ((iip(C) + LinearMap(C)) * iip(D), 2C * D, true),
                            (LinearMaps.LinearCombination{Float64}(LinearMap{Float64}[iip(A), iip(A), LinearMap(A)]), 3A, true)),
            k in ((), 3)
        T = eltype(L)
        x, y = rand(T, 300, k...), rand(T, 200, k...)
        P = LinearMaps.plan(L, x)
        for (Q, N, u, v) in ((P, M, x, y), (P', M', y, x))
            @test mul!(copy(v), Q, u) ≈ N * u
            @test mul!(copy(v), Q, u, 2, 0) ≈ 2N * u
            @test mul!(copy(v), Q, u, 2, 3) ≈ 2N * u + 3v
            if inplace # allocate less than the shortest vector
                @test alloc(copy(v), Q, u) < 800
                @test alloc(copy(v), Q, u, 2.0, 3.0) < 800
            end
        end
        @test mul!(copy(x), transpose(P), y) ≈ transpose(M) * y
        @test mul!(copy(M), P, 2, 3, 4) ≈ 10M
    end
    x = rand(300)
    @test LinearMaps.plan(LinearMaps.LinearCombination{Float64}((iip(A),)), x) * x ≈ A * x
    # no need for storage
    L = LinearMap(A) + LinearMap(B)
    @test LinearMaps.plan(L, x) == L
end

@testset "plans for products" begin
    # the intermediate sizes both grow and shrink
    A, B, C, D = rand(4, 7), rand(7, 2), rand(ComplexF64, 2, 9), rand(ComplexF64, 9, 5)
    L4 = iip(A) * LinearMap(B) * oop(C) * iip(D)
    for (L, M) in ((iip(A) * LinearMap(B), A * B), (LinearMap(B) * iip(C) * oop(D), B * C * D), (L4, A * B * C * D),
                   (LinearMaps.CompositeMap{ComplexF64}(LinearMap[L4.maps...]), A * B * C * D))
        T = eltype(M)
        for k in ((), 3)
            x, y = rand(T, size(M, 2), k...), rand(T, size(M, 1), k...)
            P = L.maps isa Tuple ? @inferred(LinearMaps.plan(L, x)) : LinearMaps.plan(L, x)
            @test size(P) == size(L) && eltype(P) == T
            for (Q, N, u, v) in ((P, M, x, y), (P', M', y, x), (transpose(P), transpose(M), y, x))
                @test all(b -> any(a -> a === b, (P.buffers.source, P.buffers.dest)), (Q.buffers.source, Q.buffers.dest)) # shared storage
                @test mul!(copy(v), Q, u) ≈ N * u
                @test mul!(copy(v), Q, u, 2, 0) ≈ 2N * u
                @test mul!(copy(v), Q, u, 2, 3) ≈ 2N * u + 3v
                @test mul!(copy(v), Q, u, 0, 3) ≈ 3v
                @test mul!(copy(u'), v', Q) ≈ v' * N
                @test Q * u[:, 1] ≈ N * u[:, 1]
                @test Matrix(Q) ≈ N
            end
        end
    end
    # plans can be combined with other maps
    F = LinearMap{Float64}(cumsum!, (y, x) -> reverse!(cumsum!(y, reverse(x))), 5; ismutating=true)
    W = LinearMap(rand(5, 5))
    L, x, X = W * F * W, rand(5), rand(5, 3)
    P = LinearMaps.plan(L, x)
    @test (P + 2P') * x ≈ L * x + 2L' * x
    @test (P * P) * x ≈ L * (L * x)
    @test [P; P'] * x ≈ [L * x; L' * x]
    @test mul!(zeros(5, 3), P, X) ≈ Matrix(L) * X
    @test LinearMaps.plan(L, X) * x ≈ L * x
    # no temporary arrays, but array views may be allocated with bounds checking
    F!, D = LinearMap{Float64}(cumsum!, cumsum!, 500; ismutating=true), LinearMap(Diagonal(rand(500)))
    for K in (D * D, D * F! * D, F! * F! * F!), z in (rand(500), rand(500, 3))
        R = LinearMaps.plan(K, z)
        for Q in (R, R')
            @test alloc(copy(z), Q, z) < 500
            @test alloc(copy(z), Q, z, 2.0, 3.0) < 500
        end
    end
    @test issymmetric(LinearMaps.plan(W' * W, x)) && ishermitian(LinearMaps.plan(W' * W, x))
    @test occursin("5×5 LinearMaps.CompositeMap{Float64} with 3 maps", sprint(show, P))
    @test LinearMaps.plan(W, x) === W
    # wrong element type or number of columns
    @test_throws ArgumentError P * rand(ComplexF64, 5)
    @test_throws DimensionMismatch mul!(zeros(5, 4), LinearMaps.plan(L, X), rand(5, 4))
    @test_throws DimensionMismatch P * rand(6)
end
