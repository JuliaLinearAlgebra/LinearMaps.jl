using Test, LinearMaps, LinearAlgebra
using Quaternions: quat

function left_tester(L::LinearMap{T}) where {T}
    M, N = size(L)
    A = Matrix(L)

    x = rand(T, N)
    y = rand(T, M)

    # *
    @test y' * A ≈ y' * L
    @test (y' * A) * x ≈ y' * (L * x) # associative
    @test transpose(y) * A ≈ transpose(y) * L

    # mul!
    α = rand(T); β = rand(T)
    b1 = y' * A
    b2 = similar(b1)
    bt = copy(b1')'
    bm = Matrix(bt)
    @test mul!(b2, y', L) ≈ mul!(bt, y', L) ≈ mul!(bm, y', L)
    @test mul!(b2, y', L) === b2
    @test b1 ≈ b2 ≈ bt
    @test mul!(copy(b2), y', L, α, β) ≈ b2*β + y'A*α

    b1 = transpose(y) * A
    b2 = similar(b1)
    bt = transpose(copy(transpose(b1)))
    @test mul!(b2, transpose(y), L) ≈ mul!(bt, transpose(y), L)
    @test b1 ≈ b2 ≈ bt
    @test mul!(copy(b2), transpose(y), L, α, β) ≈ b2*β + transpose(y)*A*α

    Y = rand(T, M, 3)
    X = similar(Y, 3, N)
    Xt = copy(X')'
    @test Y'L isa LinearMap
    @test Matrix(Y'L) ≈ Y'A
    @test mul!(X, Y', L) ≈ mul!(Xt, Y', L) ≈ Y'A
    @test mul!(Xt, Y', L) === Xt
    @test mul!(copy(X), Y', L, α, β) ≈ X*β + Y'A*α
    @test mul!(X, Y', L) === X
    @test mul!(X, Y', L, α, β) === X

    @test transpose(Y)*L isa LinearMap
    @test Matrix(transpose(Y)*L) ≈ transpose(Y)*A
    @test mul!(X, transpose(Y), L) ≈ mul!(Xt, transpose(Y), L) ≈ transpose(Y)*A
    @test mul!(Xt, transpose(Y), L) === Xt
    @test mul!(copy(X), transpose(Y), L, α, β) ≈ X*β + transpose(Y)*A*α
    @test mul!(X, transpose(Y), L) === X
    @test mul!(X, transpose(Y), L, α, β) === X

    return true
end

@testset "left multiplication" begin
    T = ComplexF32
    N = 5
    L = LinearMap{T}(cumsum, reverse ∘ cumsum ∘ reverse, N)

    @test left_tester(L) # FunctionMap
    @test left_tester(adjoint(L)) # AdjointMap
    @test left_tester(transpose(L)) # TransposeMap
    @test left_tester(L'*L) # CompositeMap
    @test left_tester(2rand(T)*L) # ScaledMap
    @test left_tester(kron(L, L')) # KroneckerMap
    @test left_tester(2rand(T)*L + 3rand(T)*L') # LinearCombination
    @test left_tester([L L]) # BlockMap

    W = LinearMap(randn(T,5,4)) # WrappedMap
    @test left_tester(W)
    @test left_tester(W')
    @test left_tester(transpose(W))
    
    J = LinearMap(1.0I, 5) # UniformScalingMap
    @test left_tester(J)
end

@testset "left multiplication with matrices" begin
    n = 4
    for T in (Float64, ComplexF64)
        A, B, α, β = rand(T, n, n), rand(T, n, n), rand(T), rand(T)
        L, K = LinearMap(A), LinearMap(B)
        F = LinearMap{T}((y, x) -> mul!(y, A, x), (y, x) -> mul!(y, A', x), n)
        for M in (α*L, L + K, L * K, F, α*F, F + K, [L F], [L; F], [L F; F K], cat(L, F; dims=(1,2)),
                    LinearMap(F, (6, 6); offset=(1, 1)), kron(F, K))
            m, k = size(M)
            MM = Matrix(M)
            for Y in (rand(T, 3, m), rand(T, m, 3)', transpose(rand(T, m, 3)))
                Z, Y0 = rand(T, 3, k), copy(Y)
                @test mul!(copy(Z), Y, M) ≈ Y * MM
                @test mul!(copy(Z), Y, M, α, 0) ≈ Y * MM * α
                @test mul!(copy(Z), Y, M, α, β) ≈ Y * MM * α + Z * β
                @test mul!(view(copy(Z), :, :), Y, M, α, 1) ≈ Y * MM * α + Z
                @test Y == Y0
            end
        end
        # no intermediate arrays (wrappers may be allocated on older Julia versions)
        X, Y = zeros(T, n, n), rand(T, n, n)
        for M in (2.0L, L + K)
            mul!(X, Y, M)
            @test (@allocated mul!(X, Y, M)) < sizeof(T) * n + 32
        end
    end
end

@testset "non-commutative left multiplication" begin
    q(d...) = [quat(rand(4)...) for _ in CartesianIndices(d)]
    A, B, y, Y, α = q(3, 3), q(3, 3), q(3), q(3, 2), quat(1.0, 2.0, 3.0, 4.0)
    prod(Y, M) = [sum(Y[i, l] * M[l, j] for l in axes(M, 1)) for i in axes(Y, 1), j in axes(M, 2)]
    L, K = LinearMap(A), LinearMap(B)
    for (M, MM) in ((L, A), (L + K, A + B), (L * K, prod(A, B)))
        @test collect(transpose(y) * M) ≈ prod(transpose(y), MM)
        @test collect(y' * M) ≈ prod(y', MM)
        for Z in (transpose(Y), Y')
            @test mul!(similar(Y, 2, 3), Z, M) ≈ prod(Z, MM)
            X = q(2, 3)
            @test mul!(copy(X), Z, M, α, 2) ≈ prod(Z, MM) * α + X * 2
        end
    end
end
