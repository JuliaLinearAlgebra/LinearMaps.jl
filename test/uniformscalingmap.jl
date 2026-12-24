using Test, LinearMaps, LinearAlgebra
using Quaternions: quat

@testset "identity/scaling map" begin
    @test_throws ArgumentError LinearMaps.UniformScalingMap(true, -1)
    m = 5
    A = 2 * rand(ComplexF64, (m, m)) .- 1
    B = rand(size(A)...)
    M = @inferred 1 * LinearMap(A)
    N = @inferred LinearMap(B)
    LC = @inferred M + N
    v = rand(ComplexF64, m)
    w = similar(v)
    Id = @inferred LinearMap(I, m)
    @test occursin("$m×$m LinearMaps.UniformScalingMap{Bool}", sprint((t, s) -> show(t, "text/plain", s), Id))
    @test_throws ErrorException LinearMaps.UniformScalingMap(1, m, 2m)
    @test_throws ErrorException LinearMaps.UniformScalingMap(1, (m, 2m))
    for J in (LinearMap(2I, m), LinearMap(2I, m, m))
        @test J === LinearMaps.UniformScalingMap(2, m)
    end
    for J in (LinearMap{Float64}(2I, m), LinearMap{Float64}(2I, m, m))
        @test J === LinearMaps.UniformScalingMap(2.0, m)
    end
    @test_throws ErrorException LinearMap(I, m, 2m)
    @test_throws ErrorException LinearMap{Float64}(I, m, 2m)
    @test size(Id) == (m, m)
    @test @inferred isreal(Id)
    @test @inferred issymmetric(Id)
    @test @inferred ishermitian(Id)
    @test @inferred isposdef(Id)
    @test Id * v == v
    @test (2 * M' + 3 * I) * v == 2 * A'v + 3v
    @test (3 * I + 2 * M') * v ≈ 3v + 2 * A'v rtol=2eps()
    @test (2 * M' - 3 * I) * v == 2 * A'v - 3v
    @test (3 * I - 2 * M') * v ≈ 3v - 2 * A'v rtol=2eps()
    @test transpose(LinearMap(2 * M' + 3 * I)) * v ≈ transpose(2 * A' + 3 * I) * v
    @test LinearMap(2 * M' + 0I)' * v ≈ (2 * A')' * v
    for λ in (0, 1, rand()), α in (0, 1, rand()), β in (0, 1, rand()), sz in (m, (m,5))
        Λ = @inferred LinearMap(λ*I, m)
        x = rand(Float64, sz)
        y = ones(Float64, sz)
        mul!(y, Λ, x, α, β)
        @test (@allocated mul!(y, Λ, x, α, β)) == 0
        y = copy(x)
        @inferred mul!(y, Λ, x, α, β)
        @test y ≈ λ * x * α + β * x
    end
    for elty in (Float64, ComplexF64), transform in (identity, transpose, adjoint)
        λ = rand(elty)
        x = rand(m)
        J = @inferred LinearMap(LinearMaps.UniformScalingMap(λ, m))
        @test transform(J) * x == transform(λ) * x
        J = @inferred LinearMap(λ*I, m)
        @test (λ * J) * x == (J * λ) * x == (λ * λ) * x
    end
    X = rand(m, m); Y = similar(X)
    @test mul!(Y, Id, X) == X
    @test Id*X isa LinearMap
    @test X*Id isa LinearMap
    @test Matrix(Id*X) == X
    @test Matrix(X*Id) == X
    @test Matrix(Id + X) == I + X
    @test Matrix(X + Id) == X + I
end

@testset "products with scaling maps" begin
    n = 4
    A = rand(ComplexF64, n, n)
    L, F = LinearMap(A), LinearMap{ComplexF64}(x -> A * x, x -> A' * x, n)
    J = LinearMap(2I, n)
    x = rand(ComplexF64, n)
    for (M, MM) in ((L, A), (F, A), (3L, 3A), (L * F, A * A))
        @test @inferred(J * M) isa LinearMaps.ScaledMap
        @test @inferred(M * J) isa LinearMaps.ScaledMap
        @test (J * M) * x ≈ (M * J) * x ≈ 2MM * x
        @test (J * M)' * x ≈ (M * J)' * x ≈ 2MM' * x
        @test_throws DimensionMismatch LinearMap(2I, n + 1) * M
        @test_throws DimensionMismatch M * LinearMap(2I, n + 1)
    end
    @test @inferred(J * LinearMap(im * I, n)) === LinearMaps.UniformScalingMap(2im, n)
    @test_throws DimensionMismatch J * LinearMap(I, n + 1)
    R = LinearMap(rand(2, n))
    @test Matrix(LinearMap(2I, 2) * R) ≈ Matrix(R * J) ≈ 2Matrix(R)
    @test_throws DimensionMismatch J * R
    y = similar(x)
    for M in (J * L, L * J)
        mul!(y, M, x)
        @test (@allocated mul!(y, M, x)) == 0
    end
    for t in (adjoint, transpose)
        @test t(x) * J ≈ 2t(x)
        @test_throws DimensionMismatch t(rand(n + 1)) * J
    end
    # non-commutative case
    q = quat(1.0, 2.0, 3.0, 4.0)
    Q = LinearMap(q * I, n)
    v = [quat(rand(4)...) for _ in 1:n]
    B = rand(n, n)
    @test (Q * LinearMap(B)) * v ≈ q * (B * v)
    @test (LinearMap(B) * Q) * v ≈ B * (q * v)
end
