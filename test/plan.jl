using Test, LinearMaps, LinearAlgebra

iip(M) = LinearMap{eltype(M)}((y, x) -> mul!(y, M, x), (y, x) -> mul!(y, M', x), size(M)...; ismutating=true)
oop(M) = LinearMap{eltype(M)}(x -> M * x, x -> M' * x, size(M)...; ismutating=false)
alloc(y, L, x, αβ...) = (mul!(y, L, x, αβ...); @allocated mul!(y, L, x, αβ...))

# custom map x -> A * (B * x), as described in the documentation
struct TwoStepMap{T,M<:Matrix{T}} <: LinearMap{T}
    A::M
    B::M
end
Base.size(L::TwoStepMap) = (size(L.A, 1), size(L.B, 2))
LinearMaps._unsafe_mul!(y, L::TwoStepMap, x::AbstractVector) = mul!(y, L.A, L.B * x)
# no storage for rank-1 maps
LinearMaps.allocate_buffers(L::TwoStepMap, spec) =
    size(L.B, 1) == 1 ? (;) : (; z = LinearMaps.allocate(spec, size(L.B, 1)))
LinearMaps.buffered_mul!(y, L::TwoStepMap, buffers, x) = mul!(y, L.A, mul!(buffers.z, L.B, x))
for (Map, f) in ((:AdjointMap, :adjoint), (:TransposeMap, :transpose))
    @eval LinearMaps.buffered_mul!(y, L::LinearMaps.$Map{<:Any,<:TwoStepMap}, buffers, x) =
        mul!(y, $f(L.lmap.B), mul!(buffers.z, $f(L.lmap.A), x))
end

# custom map x -> A * (B * x) that contains linear maps, can add to the output, and is
# applied to matrices column by column
struct AddingMap{T,L1<:LinearMap{T},L2<:LinearMap{T}} <: LinearMap{T}
    A::L1
    B::L2
end
Base.size(L::AddingMap) = (size(L.A, 1), size(L.B, 2))
LinearMaps.plan(L::AddingMap, spec::LinearMaps.MatrixSpec) = LinearMaps.plan(L, LinearMaps.vector_spec(spec))
LinearMaps.plan_parts(L::AddingMap, spec) = AddingMap(LinearMaps.plan(L.A, spec), LinearMaps.plan(L.B, spec))
LinearMaps.allocate_buffers(L::AddingMap, spec) = (; z = LinearMaps.allocate(spec, size(L.B, 1)))
LinearMaps.MulStyle(L::AddingMap, buffers::NamedTuple) = LinearMaps.FiveArg()
LinearMaps.buffered_mul!(y, L::AddingMap, buffers, x::AbstractVector, α=true, β=false) =
    (mul!(buffers.z, L.B, x); mul!(y, L.A, buffers.z, α, β); nothing) # return value is ignored

@testset "plans for custom maps" begin
    A, B = rand(ComplexF64, 4, 7), rand(ComplexF64, 7, 5)
    L, M = TwoStepMap(A, B), A * B
    for k in ((), 3)
        x, y = rand(ComplexF64, 5, k...), rand(ComplexF64, 4, k...)
        P = LinearMaps.plan(L, x)
        for (Q, N, u, v) in ((P, M, x, y), (P', M', y, x), (transpose(P), transpose(M), y, x),
                                (transpose(P'), conj(M), x, y), (LinearMaps.plan(L', y), M', y, x))
            @test Q isa LinearMaps.BufferedMap
            @test mul!(copy(v), Q, u) ≈ N * u
            @test mul!(copy(v), Q, u, 2, 3) ≈ 2N * u + 3v
            @test Matrix(Q) ≈ N
        end
    end
    L, x = TwoStepMap(A[:, 1:1], B[1:1, :]), rand(ComplexF64, 5)
    P = LinearMaps.plan(L, x)
    @test keys(P.buffers) == (:result,)
    @test P * x ≈ L * x
    @test mul!(ones(ComplexF64, 4), P, x, 2, 3) ≈ 2(L * x) .+ 3
    # contained maps, and addition to the output
    A, B, C = rand(400, 700), rand(700, 500), rand(500, 300)
    L, M = AddingMap(LinearMap(A), iip(B) * LinearMap(C)), A * B * C
    for x in (rand(300), rand(300, 3))
        P, y = LinearMaps.plan(L, x), rand(400, size(x)[2:end]...)
        @test keys(P.buffers) == (:z,)
        @test mul!(copy(y), P, x) ≈ M * x
        @test mul!(copy(y), P, x, 2, 3) ≈ 2M * x + 3y
        @test Matrix(P) ≈ M
        @test alloc(copy(y), P, x, 2.0, 3.0) < 1000
    end
end

@testset "plans for scaled maps" begin
    D = LinearMap(Diagonal(rand(500)))
    H = LinearMap{Float64}(cumsum!, (y, x) -> reverse!(cumsum!(y, reverse(x))), 500; ismutating=true)
    for z in (rand(500), rand(500, 3))
        K = 2D * H
        for (Q, K) in ((LinearMaps.plan(K, z), K), (LinearMaps.plan(K, z)', K'))
            @test mul!(copy(z), Q, z, 2, 3) ≈ mul!(copy(z), K, z, 2, 3)
        end
        @test alloc(copy(z), LinearMaps.plan(K, z), z, 2.0, 3.0) < 1000
    end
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
    @test LinearMaps.plan(L, X) == P
    # no temporary arrays, but array views may be allocated with bounds checking
    F!, D = LinearMap{Float64}(cumsum!, cumsum!, 500; ismutating=true), LinearMap(Diagonal(rand(500)))
    for K in (D * D, D * F! * D, F! * F! * F!), z in (rand(500), rand(500, 3))
        R = LinearMaps.plan(K, z)
        for Q in (R, R')
            @test alloc(copy(z), Q, z) < 1000
            @test alloc(copy(z), Q, z, 2.0, 3.0) < 1000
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

@testset "plans for Kronecker products and sums" begin
    A, B, C, D = rand(20, 30), rand(25, 12), rand(6, 9), rand(16, 16)
    E = rand(ComplexF64, 16, 16)
    for (L, k) in ((iip(C) ⊗ iip(B) ⊗ A, 3), (LinearMap(E) ⊗ iip(E), ()), (LinearMap(2I, 4) ⊗ iip(C), 3),
                    ((iip(A) * iip(A')) ⊗ (iip(B) * LinearMap(B')), ()), (kronsum(D, iip(D) * iip(D)), 3))
        T, M = eltype(L), Matrix(L)
        x, y = rand(T, size(L, 2), k...), rand(T, size(L, 1), k...)
        P = LinearMaps.plan(L, x)
        for (Q, N, u, v) in ((P, M, x, y), (P', M', y, x))
            @test mul!(copy(v), Q, u) ≈ N * u
            @test mul!(copy(v), Q, u, 2, 3) ≈ 2N * u + 3v
        end
        @test mul!(copy(x'), y', P) ≈ y' * M
        @test mul!(copy(x), transpose(P), y) ≈ transpose(M) * y
    end
    # no intermediate matrices, but views and reshaped arrays may be allocated
    for L in (LinearMap(C) ⊗ B ⊗ A, (LinearMap(A) ⊗ B) * (LinearMap(A') ⊗ B'))
        x, y = rand(size(L, 2), 3), rand(size(L, 1), 3)
        P = LinearMaps.plan(L, x)
        for (Q, K, u, v) in ((P, L, x, y), (P', L', y, x))
            @test mul!(copy(v), Q, u, 2, 3) ≈ mul!(copy(v), K, u, 2, 3)
            @test alloc(copy(v), Q, u) < 3000
            @test alloc(copy(v), Q, u, 2.0, 3.0) < 3000
        end
    end
    # no storage for intermediate results
    for L in (LinearMap(A[:, 1]) ⊗ B[:, 1], LinearMap(A[:, 1]) ⊗ B[:, 1]')
        x = rand(size(L, 2))
        P = LinearMaps.plan(L, x)
        @test P * x ≈ Matrix(L) * x
        @test mul!(ones(size(L, 1)), P, x, 2, 3) ≈ 2Matrix(L) * x .+ 3
    end
    # mixed-product rule
    u, v = rand(100, 1), rand(100, 1)
    L = (LinearMap(u') ⊗ v') * (LinearMap(v) ⊗ u)
    P = LinearMaps.plan(L, rand(1))
    @test P.map isa LinearMaps.KroneckerMap
    @test P * [2.0] ≈ L * [2.0]
end

@testset "plans for Khatri-Rao and face-splitting products" begin
    A, B, C = rand(5, 300), rand(8, 300), rand(ComplexF64, 5, 300)
    for L in (khatrirao(A, B), khatrirao(B, C), facesplitting(A', B')),
            k in ((), 3)
        T, M = eltype(L), Matrix(L)
        x, y = rand(T, size(L, 2), k...), rand(T, size(L, 1), k...)
        P = LinearMaps.plan(L, x)
        for (Q, N, u, v) in ((P, M, x, y), (P', M', y, x), (transpose(P), transpose(M), y, x))
            @test mul!(copy(v), Q, u) ≈ N * u
            @test mul!(copy(v), Q, u, 2, 3) ≈ 2N * u + 3v
            T <: Real || continue
            @test alloc(copy(v), Q, u) < 2000 # less than a column of the intermediate matrix
            @test alloc(copy(v), Q, u, 2.0, 3.0) < 2000
        end
        @test mul!(copy(M), P, 2, 3, 4) ≈ 10M
    end
    # adjoints of Khatri-Rao products of linear maps are not defined
    M, x = Matrix(khatrirao(A, B)), rand(300)
    for (F, G) in ((iip(A), B), (A, iip(B)), (LinearMap(A), LinearMap(B)))
        @test mul!(ones(40), LinearMaps.plan(khatrirao(F, G), x), x, 2, 3) ≈ 2M * x .+ 3
        @test mul!(ones(40), LinearMaps.plan(khatrirao(G, F), x), x) ≈ Matrix(khatrirao(G, F)) * x
    end
end

@testset "plans as part of other maps" begin
    A, B, C = rand(300, 300), rand(300, 300), rand(300, 300)
    W = LinearMap(C)
    for k in ((), 3)
        P = LinearMaps.plan(iip(A) * iip(B), rand(300, k...))
        @test LinearMaps.plan(P, rand(300, k...)) === P
        # storage for the result is contained in P
        for (L, M) in ((P + W, A * B + C), (W + P, A * B + C), ([P; P], [A * B; A * B]))
            x, y = rand(300, k...), rand(size(L, 1), k...)
            @test mul!(copy(y), L, x) ≈ M * x
            @test mul!(copy(y), L, x, 2, 3) ≈ 2M * x + 3y
            @test alloc(copy(y), L, x) < 2000 # less than the shortest vector
            @test alloc(copy(y), L, x, 2.0, 3.0) < 2000
        end
    end
end
