using LinearMaps, LinearAlgebra, Test

@testset "trace" begin
    for A in (randn(5, 5), randn(ComplexF64, 5, 5))
        @test tr(LinearMap(A)) == tr(A)
        @test tr(transpose(LinearMap(A))) == tr(A)
        @test tr(adjoint(LinearMap(A))) == tr(A')
    end
    @test tr(LinearMap(3I, 10)) == 30
    @test tr(LinearMap{Int}(cumsum, 10)) == 10
    @test tr(LinearMap{Int}(cumsum, reverse∘cumsum∘reverse, 10)') == 10
    @test tr(LinearMap{Complex{Int}}(cumsum, reverse∘cumsum∘reverse, 10)') == 10
    @test tr(LinearMap{Int}(cumsum!, 10)) == 10
    @test tr(2LinearMap{Int}(cumsum!, 10)) == 20
    A = randn(3, 5); B = copy(transpose(A))
    @test tr(A ⊗ B) ≈ tr(kron(A, B)) atol=1e-10
    @test tr(A ⊗ B ⊗ A ⊗ B) ≈ tr(kron(A, B, A, B)) atol=1e-10
    A = randn(5, 5); B = copy(transpose(A))
    @test tr(A ⊗ B) ≈ tr(kron(A, B)) atol=1e-10
    @test tr(A ⊗ B ⊗ A) ≈ tr(kron(A, B, A)) atol=1e-10
    @test tr(A ⊗ B ⊗ A ⊗ B) ≈ tr(kron(A, B, A, B)) atol=1e-10
    v = A[:,1]
    @test tr(v ⊗ v') ≈ norm(v)^2
    v = [randn(2,2) for _ in 1:3]
    @test tr(v ⊗ v') ≈ mapreduce(*, +, v, v')
    @test tr(LinearMap{Int}(cumsum!, 10) ⊕ LinearMap{Int}(cumsum!, 10)) == 200
    @test tr(FillMap(true, 5, 5)) == 5
    # one-element vectors and AbstractQs
    for L in (LinearMap([2.0]), LinearMap([2.0])', LinearMap([2.0]'))
        @test tr(L) === 2.0
    end
    for Q in (qr(rand(5, 5)).Q, qr(rand(ComplexF64, 5, 3)).Q)
        L = LinearMap(Q)
        @test tr(L) ≈ sum(i -> Matrix(L)[i, i], 1:5) atol=1e-10
        @test tr(L') ≈ conj(tr(L)) atol=1e-10
    end
    # sums and block-diagonal maps
    A, B, C = rand(5, 5), rand(ComplexF64, 5, 5), rand(2, 3)
    @test tr(LinearMap(A) + LinearMap(B) + 2I) ≈ tr(A + B + 2I)
    @test tr(cat(LinearMap(A), B; dims=(1, 2))) ≈ tr(A) + tr(B)
    D = cat(LinearMap(C), C'; dims=(1, 2)) # blocks are not square
    @test tr(D) ≈ tr(Matrix(D))
end

@testset "trace of maps that alter their input" begin
    A = rand(3, 3)
    F! = LinearMap{Float64}((y, x) -> (mul!(y, A, x); x .= 7; y), 3; ismutating=true)
    F = LinearMap{Float64}(x -> (y = A * x; x .= 7; y), 3; ismutating=false)
    @test tr(F!) ≈ tr(F) ≈ tr(A)
end
