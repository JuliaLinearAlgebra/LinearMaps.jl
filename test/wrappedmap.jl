using Test, LinearMaps, LinearAlgebra, SparseArrays
using Quaternions: quat

@testset "wrapped maps" begin
    A = rand(10, 20)
    B = rand(ComplexF64, 10, 20)
    SA = Hermitian(A'A + I)
    SB = Hermitian(B'B + I)
    L = @inferred LinearMap{Float64}(A)
    @test summary(L) == "10×20 LinearMaps.WrappedMap{Float64}"
    @test occursin("10×20 LinearMaps.WrappedMap{Float64}", sprint((t, s) -> show(t, "text/plain", s), L))
    MA = @inferred LinearMap(SA, isposdef=true)
    MB = @inferred LinearMap(SB, isposdef=true)
    @test eltype(Matrix{Complex{Float32}}(LinearMap(A))) <: Complex
    @test size(L) == size(A)
    @test @inferred !issymmetric(L)
    @test @inferred issymmetric(MA)
    @test @inferred !issymmetric(MB)
    @test @inferred isposdef(MA)
    @test @inferred isposdef(MB)

    A = 2 * rand(ComplexF64, (20, 10)) .- 1
    v = rand(ComplexF64, 10)
    w = rand(ComplexF64, 20)
    u = rand(ComplexF64, 20, 1)
    V = rand(ComplexF64, 10, 3)
    W = rand(ComplexF64, 20, 3)
    Av = A * v
    AV = A * V
    M = @inferred LinearMap(A)
    N = @inferred LinearMap(M)

    @test @inferred M' * w == A' * w
    @test @inferred mul!(copy(V), adjoint(M), W) ≈ A' * W
    @test @inferred transpose(M) * w == transpose(A) * w
    @test @inferred transpose(LinearMap(transpose(M))) * v == A * v
    @test @inferred LinearMap(M')' * v == A * v
    @test @inferred(transpose(transpose(M))) === M
    @test @inferred(adjoint(adjoint(M))) === M
    Mherm = @inferred LinearMap(Hermitian(A'A), isposdef=true)
    @test @inferred ishermitian(Mherm)
    @test @inferred !issymmetric(Mherm)
    @test @inferred !issymmetric(transpose(Mherm))
    @test @inferred ishermitian(transpose(Mherm))
    @test @inferred ishermitian(Mherm')
    @test @inferred isposdef(Mherm)
    @test @inferred isposdef(transpose(Mherm))
    @test @inferred isposdef(adjoint(Mherm))
    @test @inferred !(transpose(M) == adjoint(M))
    @test @inferred !(adjoint(M) == transpose(M))
    @test @inferred transpose(M') * v ≈ transpose(A') * v
    @test @inferred transpose(LinearMap(M')) * v ≈ transpose(A') * v
    @test @inferred LinearMap(transpose(M))' * v ≈ transpose(A)' * v
    @test @inferred transpose(LinearMap(transpose(M))) * v ≈ Av
    @test @inferred adjoint(LinearMap(adjoint(M))) * v ≈ Av

    for w in (vec(u), u)
        @test @inferred mul!(copy(w), transpose(LinearMap(M')), v) ≈ transpose(A') * v
        @test @inferred mul!(copy(w), LinearMap(transpose(M))', v) ≈ transpose(A)' * v
        @test @inferred mul!(copy(w), transpose(LinearMap(transpose(M))), v) ≈ Av
        @test @inferred mul!(copy(w), adjoint(LinearMap(adjoint(M))), v) ≈ Av
    end
    @test @inferred mul!(copy(W), transpose(LinearMap(M')), V) ≈ transpose(A') * V
    @test @inferred mul!(copy(W), LinearMap(transpose(M))', V) ≈ transpose(A)' * V
    @test @inferred mul!(copy(W), transpose(LinearMap(transpose(M))), V) ≈ AV
    @test @inferred mul!(copy(W), adjoint(LinearMap(adjoint(M))), V) ≈ AV
    @test @inferred mul!(copy(V), transpose(M), W) ≈ transpose(A) * W
    @test @inferred mul!(copy(V), adjoint(M), W) ≈ A' * W

    B = @inferred LinearMap(Symmetric(rand(10, 10)))
    @test transpose(B) == B
    @test B == transpose(B)

    B = @inferred LinearMap(Hermitian(rand(ComplexF64, 10, 10)))
    @test adjoint(B) == B
    @test B == B'

    N = 10
    Id = LinearMap(identity, N; issymmetric=true)
    A = rand(N, N)
    B = similar(A)
    @test mul!(copy(B), Id, A) == A
    @test mul!(B, A, Id) == B == A
    @test mul!(copy(B), A, LinearMap(Matrix(Id))) == A
    @test mul!(B, Id, A, true, true) ≈ 2A
    @test mul!(B, A, Id, true, true) == B == 3A
    @test mul!(copy(B), A, LinearMap(Matrix(Id)), true, true) == 4A

    # wrapped vectors viewed as column matrices
    u = ones(1); U = @inferred LinearMap(u)
    @test U isa LinearMap{Float64}
    @test issymmetric(U)
    @test ishermitian(U)
    @test isposdef(U)
    U = @inferred LinearMap(u.*im)
    @test U isa LinearMap{ComplexF64}
    @test issymmetric(U)
    @test !ishermitian(U)
    @test !isposdef(U)
    # symmetry
    O4 = ones(4)
    O3 = ones(3)
    Z3 = zeros(3)
    for M in (Bidiagonal(O4, O3, :U),
              Bidiagonal(O4, Z3, :L),
              Diagonal(O4),
              Diagonal(im*O4),
              SymTridiagonal(O4, O3),
              Tridiagonal(O3, O4, O3),
              Tridiagonal(O3, O4, Z3),
              sparse(Tridiagonal(O3, O4, O3)),
              sparse(Diagonal(im*O4)),
            )
        @test issymmetric(LinearMap(M)) == issymmetric(M)
        @test ishermitian(LinearMap(M)) == ishermitian(M)
    end

    # AbstractQ
    Q = qr(rand(10, 20)).Q
    Qmap = @inferred LinearMap(Q)
    @test size(Qmap) == (10, 10)
    @test LinearMaps.MulStyle(Qmap) === LinearMaps.ThreeArg()
    @test !issymmetric(Qmap)
    @test !ishermitian(Qmap)
    @test !isposdef(Qmap)
    MQ = Q * Matrix(I, 10, 10)
    for (L, M) in ((Qmap, MQ), (Qmap', MQ')), x in (rand(10), rand(10, 2)), α in (0, 1, 2), β in (0, 1, 3)
        y = rand(size(x)...)
        @test mul!(copy(y), L, x, α, β) ≈ M * x * α + y * β
    end
    Y = rand(10, 10)
    @test mul!(copy(Y), Qmap, 2) ≈ 2MQ
    @test mul!(copy(Y), Qmap', 2) ≈ 2MQ'
    @test mul!(copy(Y), Qmap, 2, 3, 4) ≈ 6MQ + 4Y
    @test Matrix(2Qmap) ≈ 2MQ
    @test (2Qmap) * ones(10) ≈ 2MQ * ones(10)
end

@testset "wrapped AbstractQs" begin
    for T in (Float64, ComplexF64), F in (qr(rand(T, 5, 3)), qr(rand(T, 5, 5)), hessenberg(rand(T, 5, 5)))
        L = LinearMap(F.Q)
        M = F.Q * Matrix{T}(I, 5, 5)
        x, X, Z = rand(T, 5), rand(T, 5, 2), rand(T, 2, 5)
        @test size(Matrix(L)) == size(L) == (5, 5)
        @test Matrix(L) ≈ convert(Matrix, L) ≈ M
        for transform in (identity, adjoint, transpose, transpose ∘ adjoint)
            tL, tM = transform(L), transform(M)
            @test Matrix(tL) ≈ tM
            @test tL * x ≈ tM * x
            @test mul!(copy(X), tL, X) ≈ tM * X
            @test mul!(copy(x), tL, x, 2, 3) ≈ 2tM * x + 3x
            @test mul!(copy(X), tL, X, 2, 3) ≈ 2tM * X + 3X
            @test mul!(copy(M), tL, 2) ≈ 2tM
            @test mul!(copy(M), tL, 2, 3, 4) ≈ 6tM + 4M
            @test transpose(x) * tL ≈ transpose(x) * tM
            @test mul!(copy(Z), Z, tL) ≈ Z * tM
            @test mul!(copy(Z), Z, tL, 2, 3) ≈ 2Z * tM + 3Z
        end
        @test mul!(copy(Z), Z, transpose(L), 2, 0) ≈ 2Z * transpose(M)
        @test mul!(copy(Z), Z, L * LinearMap(M)) ≈ Z * M * M
        @test LinearMaps._unsafe_mul!(copy(M), F.Q, F.Q, 2, 3) ≈ 2M * M + 3M
        @test Matrix(L * L) ≈ M * M
        @test transpose(transpose(L)) == L
    end
end

@testset "wrapped linear maps" begin
    A = rand(ComplexF64, 4, 4)
    L = LinearMap(A)
    W = LinearMap(L)
    @test LinearMaps.MulStyle(W) === LinearMaps.FiveArg()
    F, F! = LinearMap(cumsum, 4), LinearMap(cumsum!, 4)
    @test LinearMaps.MulStyle(LinearMap(F)) === LinearMaps.TwoArg()
    @test LinearMaps.MulStyle(LinearMap(F!)) === LinearMaps.ThreeArg()
    @test LinearMap(F) * ones(4) == LinearMap(F!) * ones(4) == 1:4
    @test W == LinearMap(LinearMap(copy(A)))
    @test W != LinearMap(L; isposdef=true)
    for transform in (identity, adjoint, transpose)
        Y = rand(ComplexF64, 4, 4)
        @test mul!(copy(Y), transform(W), 2) ≈ 2transform(A)
        @test mul!(copy(Y), transform(W), 2, 3, 4) ≈ 6transform(A) + 4Y
    end
    S, x, y = W + W', rand(ComplexF64, 4), zeros(ComplexF64, 4)
    mul!(y, S, x)
    @test y ≈ (A + A') * x
    @test (@allocated mul!(y, S, x)) == 0
end

@testset "axes and conversion of wrapped vectors" begin
    v = rand(4)
    V = LinearMap(v)
    @test axes(V) == (1:4, 1:1)
    @test convert(AbstractMatrix, V) == Matrix(V) == reshape(v, 4, 1)
    @test Matrix(2LinearMap(V)) ≈ 2reshape(v, 4, 1)
end

@testset "default properties" begin
    A = rand(3, 3)
    @test ishermitian(LinearMap(A + A'; issymmetric=true))
    @test !ishermitian(LinearMap(complex(A + A'); issymmetric=true))
    @test !ishermitian(LinearMap(A + A'; issymmetric=true, ishermitian=false))
    @test isposdef(LinearMap(Diagonal([1, 2])))
    @test !isposdef(LinearMap(Diagonal([1, -2])))
    q = quat(1.0, 2.0, 3.0, 4.0)
    @test !isposdef(LinearMap(Diagonal([q])))
    @test !isposdef(LinearMap([q]))
end
