using Test, LinearMaps, LinearAlgebra, SparseArrays, Quaternions

@testset "Kronecker products and sums" begin
    @testset "Kronecker product" begin
        A = rand(ComplexF64, 3, 3)
        B = rand(ComplexF64, 2, 2)
        K = kron(A, B)
        LA = LinearMap(A)
        LB = LinearMap(B)
        LK = @inferred kron(LA, LB)
        LKv = @inferred LinearMaps.KroneckerMap{ComplexF64}([LA, LB])
        @test LK * ones(6) ≈ LKv * ones(6)
        @test Matrix(LK) ≈ K
        @test LKv.maps isa Vector
        LKv = LinearMaps.KroneckerMap{ComplexF64}([LA, LB, LA])
        @test kron(A, B, A) * ones(18) ≈ LKv * ones(18)
        @test kron(LA, 2LB) isa LinearMaps.ScaledMap
        @test kron(3LA, LB) isa LinearMaps.ScaledMap
        @test kron(3LA, 2LB) isa LinearMaps.ScaledMap
        @test kron(3LA, 2LB).λ == 6
        @test kron(kron(LA, LA), 2LB) isa LinearMaps.ScaledMap
        @test kron(3LA, kron(LB, LB)) isa LinearMaps.ScaledMap
        @test_throws ErrorException LinearMaps.KroneckerMap{Float64}((LA, LB))
        @test occursin("6×6 LinearMaps.KroneckerMap{$(eltype(LK))}", sprint((t, s) -> show(t, "text/plain", s), LK))
        @test @inferred size(LK) == size(K)
        @test LinearMaps.MulStyle(LK) === LinearMaps.ThreeArg()
        for i in (1, 2)
            @test @inferred size(LK, i) == size(K, i)
        end
        C = randn(3, 4); D = randn(6, 5); v = ones(size(C, 2) * size(D, 2))
        for (L, M) in (
            (kron(LinearMap(C), D), kron(C, D)),
            (kron(LinearMap(LinearMap(C)), D), kron(C, D)),
            (kron(LinearMap(D), C), kron(D, C)),
            (kron(LinearMap(LinearMap(D)), C), kron(D, C))
            )
            @test Matrix(L) ≈ M
            @test L * v ≈ M * v
        end
        L = ones(3) ⊗ (b = rand(ComplexF64, 4))
        @test L * [2] ≈ kron(ones(3), b) * 2
        @test Matrix(L) ≈ kron(ones(3), b) rtol=2eps(Float64)
        L = ones(3) ⊗ ones(ComplexF64, 4)'
        v = rand(4)
        @test Matrix(L) == ones(3,4)
        @test L*v ≈ fill(sum(v), 3)

        for transform in (identity, transpose, adjoint)
            @test Matrix(transform(LK)) ≈ transform(Matrix(LK)) ≈ transform(K)
            @test Matrix(kron(transform(LA), transform(LB))) ≈ transform(K)
            @test Matrix(transform(LinearMap(LK))) ≈ transform(Matrix(LK)) ≈ transform(K)
        end
        @test kron(LA, kron(LA, B)) == kron(LA, LA, LB)
        @test kron(kron(LA, LB), kron(LA, LB)) == kron(LA, LB, LA, LB) == ⊗(LA, LB, LA, LB)
        @test kron(A, A, A) ≈ Matrix(@inferred kron(LA, LA, LA)) ≈ Matrix(@inferred LA^⊗(3)) ≈ Matrix(@inferred A^⊗(3))
        LAs = LinearMap(sparse(A))
        K = @inferred kron(A, A, A, LAs)
        @inferred squarekron(A, A, LAs)
        K2 = squarekron(A, A, A, LAs)
        @test K isa LinearMaps.KroneckerMap
        @test Matrix(K) ≈ Matrix(K2) ≈ kron(A, A, A, A)
        @test convert(AbstractMatrix, K) isa SparseMatrixCSC
        @test convert(AbstractMatrix, K) ≈ kron(A, A, A, A)
        @test sparse(K) ≈ kron(A, A, A, A)
        @test Matrix(@inferred K*K) ≈ kron(A, A, A, A)*kron(A, A, A, A)
        K4 = @inferred kron(A, B, B, LB)
        # check that matrices don't get Kronecker-multiplied, but that everything is lazy
        @test K4.maps[1].lmap === A
        @test @inferred kron(LA, LB)' == @inferred kron(LA', LB')
        @test (@inferred kron(LA, B)) == (@inferred kron(LA, LB)) == (@inferred kron(A, LB))
        @test @inferred ishermitian(kron(LA'LA, LB'LB))
        A = rand(2, 5); B = rand(4, 2)
        K = @inferred kron(A, LinearMap(B))
        v = rand(size(K, 2))
        @test K*v ≈ kron(A, B)*v
        @test Matrix(K) ≈ kron(A, B)
        K = @inferred kron(LinearMap(B), A)
        v = rand(size(K, 2))
        @test K*v ≈ kron(B, A)*v
        @test Matrix(K) ≈ kron(B, A)
        A = rand(3, 3); B = rand(2, 2); LA = LinearMap(A); LB = LinearMap(B)
        @test @inferred issymmetric(kron(LA'LA, LB'LB))
        @test @inferred ishermitian(kron(LA'LA, LB'LB))
        # use mixed-product rule
        K = kron(LA, LB) * kron(LA, LB) * kron(LA, LB)
        Kv = LinearMaps.CompositeMap{ComplexF64}(fill(LA ⊗ LB, 3))
        @test kron(A, B)^3 * ones(6) ≈ Kv * ones(6)
        @test Matrix(K) ≈ kron(A, B)^3
        A = [0 1; 0 0]
        B = [0 0; 1 0]
        J = LinearMap(I, 1)
        @test Matrix(kron(J, A*B)) == Matrix(kron(J, A) * kron(J, B))
        # example that doesn't use mixed-product rule
        A = rand(3, 2); B = rand(2, 3)
        K = @inferred kron(A, LinearMap(B))
        @test Matrix(@inferred K*K) ≈ kron(A, B)*kron(A, B)
        A = rand(3, 2); B = rand(4, 3)
        @test Matrix(kron(LinearMap(A), B, [A A])*kron(LinearMap(A), B, A')) ≈ kron(A, B, [A A])*kron(A, B, A')

        m = 3
        A = rand(m, m)
        F = LinearMap(x -> A*x, m, m)
        S = sparse(I, m, m)
        J = LinearMap(I, m)
        @test kron(J, J) == LinearMap(I, m*m)
        v = rand(m^3)
        for (K, M) in ((⊗(A, J, J), kron(A, S, S)),
                       (⊗(J, A, J), kron(S, A, S)),
                       (⊗(J, J, A), kron(S, S, A)),
                       (⊗(F, J, J), kron(A, S, S)),
                       (⊗(J, F, J), kron(S, A, S)),
                       (⊗(J, J, F), kron(S, S, A)))
            @test K * v ≈ M * v
            @test Matrix(K) ≈ M
        end
    end

    @testset "Kronecker sum" begin
        A = rand(Float64, 3, 3)
        B = rand(Float64, 2, 2)
        LA = LinearMap(A)
        LB = LinearMap(B)
        KS = @inferred kronsum(LA, B)
        KS2 = @inferred sumkronsum(LA, B)
        @test occursin("6×6 LinearMaps.KroneckerSumMap{Float64}", sprint((t, s) -> show(t, "text/plain", s), KS))
        @test_throws ArgumentError kronsum(LA, [B B]) # non-square map
        KSmat = kron(A, Matrix(I, 2, 2)) + kron(Matrix(I, 3, 3), B)
        @test Matrix(KS) ≈ Matrix(KS2) ≈ Matrix(kron(A, LinearMap(I, 2)) + kron(LinearMap(I, 3), B))
        v = ones(size(KS, 2))
        @test KS * v ≈ KS2 * v ≈ KSmat * v
        @test size(KS) == size(kron(A, Matrix(I, 2, 2)))
        for transform in (identity, transpose, adjoint)
            @test Matrix(transform(KS)) ≈ transform(Matrix(KS)) ≈ transform(KSmat)
            @test Matrix(kronsum(transform(LA), transform(LB))) ≈ transform(KSmat)
            @test Matrix(transform(LinearMap(kronsum(LA, LB)))) ≈ Matrix(transform(KS)) ≈ transform(KSmat)
        end
        @test @inferred(kronsum(A, A, LB)) == @inferred(⊕(A, A, B))
        @test Matrix(@inferred LA^⊕(2)) == Matrix(@inferred A^⊕(2)) ≈ Matrix(kronsum(LA, A))
        @test Matrix(@inferred LA^⊕(3)) == Matrix(@inferred A^⊕(3)) ≈ Matrix(kronsum(LA, A, A))
        @test @inferred(kronsum(LA, LA, LB)) == @inferred(kronsum(LA, kronsum(LA, LB))) == @inferred(kronsum(A, A, B))
        @test Matrix(@inferred kronsum(A, B, A, B, A, B)) ≈ Matrix(@inferred kronsum(LA, LB, LA, LB, LA, LB))
        T = typeof(kron(Diagonal(rand(3)), sprand(3, 3, 0.3)))
        @test convert(AbstractMatrix, kronsum(sparse(A), sparse(B), sparse(A))) isa T
        @test convert(AbstractMatrix, kronsum(A, B, A)) == Matrix(kronsum(A, B, A))
        @test sparse(kronsum(sparse(A), B, A)) == Matrix(kronsum(sparse(A), B, A))
    end
end

@testset "empty Kronecker products" begin
    for maps in ((), LinearMap[], LinearMap{Float64}[])
        @test_throws AssertionError LinearMaps.KroneckerMap{Float64}(maps)
    end
end

@testset "Kronecker products of a single map" begin
    A = rand(3, 2)
    for maps in ((LinearMap(A),), [LinearMap(A)])
        K = LinearMaps.KroneckerMap{Float64}(maps)
        @test K * [1, 2] ≈ A * [1, 2]
        @test Matrix(K) ≈ A
        @test Matrix(K') ≈ A'
        @test sparse(K) ≈ convert(AbstractMatrix, K) ≈ A
    end
end

@testset "Kronecker powers" begin
    @test_throws ArgumentError (⊗)(1)
    @test_throws ArgumentError (⊕)(1)
end

@testset "AbstractQ factors" begin
    A = rand(3, 3)
    L = LinearMap(A)
    Q = qr(rand(2, 2)).Q
    MQ = Q * Matrix(I, 2, 2)
    @test kron(L, Q) * ones(6) ≈ kron(A, MQ) * ones(6)
    @test kron(Q, L) * ones(6) ≈ kron(MQ, A) * ones(6)
    @test kron(Q, Q, L) * ones(12) ≈ kron(MQ, MQ, A) * ones(12)
    @test kron(L, Q, L) * ones(18) ≈ kron(A, MQ, A) * ones(18)
end

@testset "positive definite Kronecker products and sums" begin
    A = rand(3, 3)
    P = LinearMap(A'A + I; issymmetric=true, ishermitian=true, isposdef=true)
    H = LinearMap(A'A + I; issymmetric=true, ishermitian=true)
    @test isposdef(kron(P, P)) && isposdef(kronsum(P, P))
    @test !isposdef(kron(P, H)) && !isposdef(kronsum(H, P))
end

@testset "mixed-product rule" begin
    A, B = rand(ComplexF64, 2, 30), rand(30, 2)
    LA, LB = LinearMap(A), LinearMap(B)
    F = LinearMap{Float64}(x -> B * x, x -> B' * x, 30, 2)
    short, long = kron(LA, LA), kron(LB, F) # intermediate vector of length 900
    vec(P) = LinearMaps.CompositeMap{ComplexF64}([P.maps...])
    M = kron(A * B, A * B)
    for (P, mixed, R) in ((short * long, true, M), (short * long * short * long, true, M * M),
                          (long * short, false, kron(B, B) * kron(A, A)), # long output
                          (kron(LA, LA, LA) * kron(LB, long), true, kron(A * B, A * B, A * B)),
                          (kron(LA, LA) * LinearMaps.KroneckerMap{Float64}((LB * LinearMap(I, 2), LB)), true, M),
                          # incompatible factors
                          (kron(LA, LA) * kron(LinearMap(rand(1, 1)), LinearMap(rand(900, 4))), false, nothing),
                          (kron(LA, LA, LA) * kron(long, LB), true, kron(A * B, A * B, A * B)),
                          (kron(LA, LA, LA) * kron(LinearMap(kron(B, B)), LB), false, kron(A * B, A * B, A * B))),
            L in (P, vec(P))
        @test LinearMaps._usemixedproduct(L) == mixed
        x = rand(ComplexF64, size(L, 2))
        N = foldl((x, y) -> y * x, map(Matrix, L.maps))
        @test L * x ≈ N * x
        isnothing(R) || @test N ≈ R
        @test mul!(ones(ComplexF64, size(L, 1)), L, x, 2, 3) ≈ 2 * (N * x) .+ 3
    end
end

@testset "Kronecker products and sums of non-commuting numbers" begin
    q(m, n) = [quat(rand(4)...) for _ in 1:m, _ in 1:n]
    A, B, C = q(3, 2), q(2, 4), q(2, 2)
    LA, LB, LC = map(LinearMap, (A, B, C))
    one2 = Matrix{eltype(C)}(I, 2, 2)
    S = q(3, 3)
    for (L, M) in ((kron(LA, LB), kron(A, B)), (kron(LA, LB, LC), kron(A, B, C)),
                   (LinearMaps.KroneckerMap{eltype(A)}([LA, LB, LC]), kron(A, B, C)),
                   (kron(LA, LinearMap(I, 2)), kron(A, one2)), (kron(LinearMap(I, 2), LB), kron(one2, B)),
                   (kron(LA, LinearMap(rand(1, 1))) , nothing),
                   (kron(LA, LC) * kron(LC, LC), kron(A, C) * kron(C, C)),
                   (kronsum(S, C), kron(S, one2) + kron(Matrix{eltype(S)}(I, 3, 3), C)))
        N = isnothing(M) ? Matrix(L) : M
        x, y = q(size(N, 2), 1)[:, 1], q(size(N, 1), 1)[:, 1]
        @test L * x ≈ N * x
        @test L' * y ≈ N' * y
        # products of non-commuting numbers don't satisfy transpose(A * B) = transpose(B) * transpose(A)
        L isa LinearMaps.CompositeMap || @test transpose(L) * y ≈ transpose(N) * y
    end
end

@testset "products of many factors, applied to vectors and matrices" begin
    q(m, n) = [quat(rand(4)...) for _ in 1:m, _ in 1:n]
    A, B, C, D = rand(2, 3), rand(ComplexF64, 4, 2), rand(3, 3), rand(1, 3)
    F = LinearMap{Float64}((y, x) -> mul!(y, C, x), (y, x) -> mul!(y, C', x), 3; ismutating=true)
    J, I3 = LinearMap(2.0im * I, 3), Matrix(2.0im * I, 3, 3)
    LA, LB, LC, LD = map(LinearMap, (A, B, C, D))
    for (maps, M) in (((LA, LB, LC, LD), kron(A, B, C, D)), ((LA, F, LB), kron(A, C, B)),
                      ((J, LB, J), kron(I3, B, I3)), ((LB, J, J), kron(B, I3, I3)), ((J, J, F), kron(I3, I3, C)),
                      (map(LinearMap, (q(2, 3), q(3, 2), q(2, 1))), nothing))
        T = mapreduce(eltype, promote_type, maps)
        K = LinearMaps.KroneckerMap{T}(maps)
        N = isnothing(M) ? Matrix(K) : M
        # to limit compilation time, only use complex numbers and quaternions, and
        # don't test all combinations of tuples, vectors and adjoints
        for (L, R) in ((K, N), (LinearMaps.KroneckerMap{T}(LinearMap[maps...])', N')), k in (0, 1, 4)
            X = T <: Union{Real,Complex} ? rand(T, size(L, 2), k) : q(size(L, 2), k)
            Y = zeros(T, size(L, 1), k)
            @test mul!(Y, L, X) ≈ R * X
            k == 1 && @test L * vec(X) ≈ R * vec(X)
            T <: Union{Real,Complex} && @test mul!(copy(Y), L, X, 2, 3) ≈ 2R * X + 3Y
        end
    end
    # non-contiguous arrays
    for (K, N) in ((kron(LA, F, LB), kron(A, C, B)), (kron(J, LB, J), kron(I3, B, I3)))
        X, Z = rand(ComplexF64, size(K, 2), 4), zeros(ComplexF64, size(K, 1) + 1, 6)
        @test mul!(view(Z, 1:size(K, 1), 2:5), K, view(X, :, 1:4)) ≈ N * X
        @test iszero(Z[end, :]) && iszero(Z[:, [1, 6]])
    end
end

@testset "products of vectors don't need intermediate storage" begin
    a, b = rand(20), rand(30)
    alloc(Y, L, X) = @allocated mul!(Y, L, X)
    for (L, M, X) in ((kron(LinearMap(a), LinearMap(b)), kron(a, b), rand(1, 4)),
                      (kron(LinearMap(a), LinearMap(b')), a * b', rand(30, 4)))
        Y = zeros(size(L, 1), 4)
        @test mul!(Y, L, X) ≈ M * X
        alloc(Y, L, X)
        @test alloc(Y, L, X) <= 64
    end
end

@testset "multiplication of Kronecker products and sums from the left" begin
    iip(M) = LinearMap{eltype(M)}((y, x) -> mul!(y, M, x), (y, x) -> mul!(y, M', x), size(M)...; ismutating=true)
    alloc(Y, X, L, αβ...) = (mul!(Y, X, L, αβ...); @allocated mul!(Y, X, L, αβ...))
    quats(m, n) = [quat(rand(4)...) for _ in 1:m, _ in 1:n]
    Id(n) = Matrix(1.0I, n, n)
    for random in ((m, n) -> rand(ComplexF64, m, n), quats)
        A, B, C, D, E = random(4, 3), random(2, 5), random(2, 3), random(3, 3), random(4, 4)
        maps = Any[(LinearMap(A) ⊗ B, kron(A, B)), (LinearMap(B) ⊗ A, kron(B, A)),
                    (LinearMap(A) ⊗ B ⊗ C, kron(A, B, C)), (LinearMap(A) ⊗ LinearMap(2I, 3), kron(A, 2Id(3))),
                    (LinearMap(2I, 3) ⊗ LinearMap(A), kron(2Id(3), A)), (LinearMap(D) ⊕ E, kron(D, Id(4)) + kron(Id(3), E)),
                    (LinearMap(A[:, 1]) ⊗ LinearMap(B), kron(A[:, 1:1], B))]
        random === quats || push!(maps, (iip(A) ⊗ iip(B), kron(A, B)),
                    (iip(D) ⊕ LinearMap(E), kron(D, Id(4)) + kron(Id(3), E)))
        for (L, M) in maps, k in (1, 3)
            X, Y, Z = random(k, size(M, 1)), random(k, size(M, 2)), random(k + 2, size(M, 1))
            @test mul!(copy(Y), X, L) ≈ X * M
            @test mul!(copy(Y), X, L, 2, 3) ≈ 2X * M + 3Y
            # rows are not contiguous
            @test mul!(copy(Y), view(Z, 2:k+1, :), L) ≈ Z[2:k+1, :] * M
            @test mul!(copy(Y), view(Z, 2:k+1, :), L, 2, 3) ≈ 2Z[2:k+1, :] * M + 3Y
        end
    end
    # one intermediate array at most
    A, B, X = rand(20, 20), rand(20, 20), rand(30, 400)
    @test alloc(copy(X), X, LinearMap(A) ⊗ B, 2.0, 3.0) < 1.5sizeof(X)
    @test alloc(copy(X), X, LinearMap(A) ⊕ B, 2.0, 3.0) < 0.5sizeof(X)
end
