using Test, LinearMaps, LinearAlgebra, SparseArrays
using Quaternions: Quaternion

@testset "conversion" begin
    A = 2 * rand(ComplexF64, (20, 10)) .- 1
    v = rand(ComplexF64, 10)
    w = rand(ComplexF64, 20)
    V = rand(ComplexF64, 10, 3)
    W = rand(ComplexF64, 20, 3)
    α = rand()
    β = rand()
    M = @inferred LinearMap(A)
    N = @inferred LinearMap(M)
    U = @inferred LinearMap(v)

    @test Matrix(M) == A
    @test Array(M) == A
    @test convert(AbstractArray, M) == A
    @test convert(AbstractMatrix, M) === A
    @test convert(Matrix, M) === A
    @test convert(Array, M) === A
    @test convert(AbstractMatrix, M) == A
    @test convert(Matrix, M) == A
    @test convert(Array, M) == A
    @test Matrix(M') == A'
    @test Matrix(transpose(M)) == copy(transpose(A))
    @test convert(AbstractMatrix, M') isa Adjoint
    @test convert(Matrix, M*3I) == A*3
    @test convert(Matrix, M+M) == A + A
    @test all(Matrix(U) .== v)
    @test convert(Matrix{ComplexF32}, U) isa Matrix{ComplexF32}

    # UniformScalingMap
    J = LinearMap(α*I, 10)
    JM = convert(AbstractMatrix, J)
    @test JM == Diagonal(fill(α, 10))

    # ScaledMap
    q = rand(ComplexF64)
    A = rand(ComplexF64, 3, 3)
    @test convert(Matrix, q*LinearMap(A)) ≈ q*A
    qAs = convert(SparseMatrixCSC, q*LinearMap(A))
    @test qAs ≈ q*A
    @test qAs isa SparseMatrixCSC

    # CompositeMap of MatrixMap and UniformScalingMap
    q = Quaternion(rand(4)...)
    A = Quaternion.(rand(3,3), rand(3,3), rand(3,3), rand(3,3))
    for mat in (Matrix, SparseMatrixCSC)
        Aqmat = convert(mat, LinearMap(A)*q)
        @test Aqmat ≈ A*q
        @test Aqmat isa mat
        qAmat = convert(mat, q*LinearMap(A))
        @test qAmat ≈ q*A
        @test qAmat isa mat
    end

    # sparse matrix generation/conversion
    @test sparse(M) == sparse(Array(M))
    @test convert(SparseMatrixCSC, M) == sparse(Array(M))

    B = copy(A)
    B[rand(1:length(A), 30)] .= 0
    MS = LinearMap(B)
    @test sparse(MS) == sparse(Array(MS)) == sparse(B)

    J = LinearMap(I, 10)
    @test J isa LinearMap{Bool}
    @test sparse(J) == Matrix{Bool}(I, 10, 10)
    @test nnz(sparse(J)) == 10

    # scaled maps preserve the structure of the wrapped matrix
    for M in (sparse(B), Diagonal(rand(10)), Symmetric(rand(10, 10)))
        C = convert(AbstractMatrix, 2LinearMap(M))
        @test C == 2M
        @test typeof(C) == typeof(2M)
    end
end

@testset "conversion of maps that alter their input" begin
    A, B = rand(3, 3), rand(3, 3)
    F! = LinearMap{Float64}((y, x) -> (mul!(y, A, x); x .= 7; y), 3; ismutating=true)
    F = LinearMap{Float64}(x -> (y = A * x; x .= 7; y), 3; ismutating=false)
    for L in (F!, F)
        @test Matrix(L) ≈ sparse(L) ≈ A
        @test mul!(copy(B), L, 2, 3, 4) ≈ 6A + 4B
        B0 = copy(B)
        @test Matrix(L * LinearMap(B)) ≈ A * B
        @test B == B0
    end
end

@testset "conversion of maps of vectors" begin
    for T in (Float64, ComplexF64, Quaternion{Float64})
        r(n...) = T <: Quaternion ? [Quaternion(rand(4)...) for _ in CartesianIndices(n)] : rand(T, n...)
        A, v, w = r(3, 3), r(3), r(1)
        V, W = reshape(v, 3, 1), reshape(w, 1, 1)
        LA, Lv, Lw = LinearMap(A), LinearMap(v), LinearMap(w)
        for (L, M) in ((Lv, V), (Lv', V'), (LA * Lv, A * V), (Lv * Lw, V * W), ((Lv * Lw)', (V * W)'),
                       (Lv' * Lv, V' * V), (Lv * v', V * V'), (Lv + Lv, 2V), (Lv * w[1], V * w[1]),
                       ([LA v], [A V]), ([Lv; Lw], [V; W]), (kron(Lv, LA), kron(V, A)),
                       (cat(LA, v; dims=(1, 2)), [A zeros(3, 1); zeros(3, 3) V]))
            for f in (Matrix, sparse, L -> convert(AbstractMatrix, L), L -> convert(SparseMatrixCSC, L))
                @test f(L) isa AbstractMatrix
                @test f(L) ≈ M
            end
        end
    end
end

@testset "conversion to sparse arrays" begin
    # products with UniformScalingMaps
    for q in (3, Quaternion(rand(4)...)), S in (sprand(5, 5, 0.3), sparse([Quaternion(rand(4)...) for _ in 1:5, _ in 1:5]))
        LS, J = LinearMap(S), LinearMap(q * I, 5)
        for (L, M) in ((prod((LS, J)), S * q), (prod((J, LS)), q * S), (prod((LS, J, LS)), S * q * S),
                       (prod((J, J)), q * q * I(5)))
            @test L isa LinearMaps.CompositeMap
            @test sparse(L) isa SparseMatrixCSC
            @test sparse(L) ≈ M
        end
    end

    A, B = sprand(ComplexF64, 5, 5, 0.3), sprand(5, 5, 0.3)
    LA, LB = LinearMap(A), LinearMap(B)
    F = LinearMap{Float64}(x -> B * x, x -> B' * x, 5)

    # sparse returns a copy, as for arrays
    @test convert(SparseMatrixCSC, LA) === A
    for L in (LA, LA', 1LA, sum([LA]), prod((LA,)), sum((LA,)), [LA;], blockdiag(LA), LinearMap(LA))
        S = sparse(L)
        fill!(nonzeros(S), 0)
        @test !iszero(A)
    end

    for (L, M) in ((LA + LB, A + B), (LA + 3I, A + 3I), (LA + F, A + B), (LA * LB * LA, A * B * A),
                   (2 * (LA + LB), 2 * (A + B)), (kron(LA, LB), kron(A, B)), (F, B),
                   (kronsum(LA, LB), kron(A, I(5)) + kron(I(5), B)))
        for (N, R) in ((L, M), (L', M'), (transpose(L), transpose(M)))
            @test sparse(N) isa SparseMatrixCSC
            @test convert(SparseMatrixCSC, N) isa SparseMatrixCSC
            @test sparse(N) ≈ R
        end
    end
    for T in (Float64, ComplexF64), n in (5, 3)
        L = LinearMap(qr(rand(T, 5, n)).Q)
        @test sparse(L) ≈ convert(AbstractMatrix, L) ≈ Matrix(L)
        @test Matrix(transpose(L) * L) ≈ transpose(Matrix(L)) * Matrix(L)
        @test Matrix(transpose(L) * L') ≈ transpose(Matrix(L)) * Matrix(L)'
    end
end
