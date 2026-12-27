using Test, LinearMaps, LinearAlgebra, SparseArrays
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
        for M in (α*L, L * K, F, F + K, [L F; F K], LinearMap(F, (6, 6); offset=(1, 1)), kron(F, K))
            m, k = size(M)
            MM = Matrix(M)
            for Y in (rand(T, 3, m), rand(T, m, 3)', transpose(rand(T, m, 3)))
                Z, Y0 = rand(T, 3, k), copy(Y)
                @test mul!(copy(Z), Y, M) ≈ Y * MM
                for b in (zero(T), one(T), β)
                    @test mul!(copy(Z), Y, M, α, b) ≈ Y * MM * α + Z * b
                end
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

@testset "left multiplication with AbstractQs" begin
    for T in (Float64, ComplexF64), F in (qr(rand(T, 4, 4)), qr(sparse(rand(T, 4, 4))))
        Q = F.Q
        M = Q * Matrix{T}(I, 4, 4)
        L = LinearMap(Q)
        K = rand(T, 4, 4)
        Y = rand(T, 3, 4)
        for (A, R) in ((L, M), (L', M'), (transpose(L), transpose(M)), (2L, 2M),
                        (LinearMap(K) * L, K * M), ([L LinearMap(K)], [M K]))
            Z = rand(T, 3, size(R, 2))
            @test mul!(copy(Z), Y, A) ≈ Y * R
            @test mul!(copy(Z), Y, A, 2, 0) ≈ 2Y * R
            @test mul!(copy(Z), Y, A, 2, 3) ≈ 2Y * R + 3Z
            @test mul!(copy(Z), Y, A, 0, 3) ≈ 3Z
        end
        # transposed input
        @test mul!(zeros(T, 3, 4), transpose(permutedims(Y)), LinearMap(K) * L) ≈ Y * K * M
        # embedded matrix
        E = LinearMap(LinearMap(K), (6, 4); offset=(1, 0))
        @test mul!(zeros(T, 4, 4), [Y Y; Y Y][1:4, 1:6], E) ≈ [Y Y; Y Y][1:4, 2:5] * K
        # result with non-contiguous columns
        Z = view(zeros(T, 6, 4), 1:2:5, :)
        @test mul!(Z, Y, L) ≈ Y * M
        @test mul!(view(zeros(T, 2, 4), 1, :), L, K[:, 1]) ≈ M * K[:, 1]
    end
    # multiplication is performed in place
    L = LinearMap(qr(rand(200, 200)).Q)
    X, Y = zeros(200, 200), rand(200, 200)
    rmul!(X, L.lmap')
    mul!(X, Y, 2L)
    @test (@allocated mul!(X, Y, 2L)) < (@allocated rmul!(X, L.lmap)) + sizeof(X) ÷ 2
end

@testset "multiplication of row vectors with AbstractQs" begin
    n = 100
    alloc(x, y, L) = @allocated mul!(x', y', L)
    for T in (Float64, ComplexF64)
        Q = qr(rand(T, n, n)).Q
        M = Q * Matrix{T}(I, n, n)
        x, y = zeros(T, n), rand(T, n)
        for (L, LM) in ((LinearMap(Q), M), (LinearMap(Q)', M'))
            xt = x'
            @test mul!(xt, y', L) === xt
            @test xt ≈ y' * LM
            @test mul!(copy(x)', y', L, 2, 3) ≈ 2 * (y' * LM) + 3x'
            @test mul!(x', reshape(collect(y'), 1, n), L) ≈ y' * LM
            alloc(x, y, L)
            @test alloc(x, y, L) < 2 * sizeof(x)
        end
    end
end
