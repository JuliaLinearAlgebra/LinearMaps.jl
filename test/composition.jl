using Test, LinearMaps, LinearAlgebra, SparseArrays
using LinearMaps: LinearMapVector, LinearMapTuple

@testset "composition" begin
    F = @inferred FunctionMap{Float64,false}(cumsum, reverse ∘ cumsum ∘ reverse, 10)
    @test F == LinearMap(cumsum, reverse ∘ cumsum ∘ reverse, 10; ismutating=false)
    FC = LinearMap{ComplexF64}(cumsum, reverse ∘ cumsum ∘ reverse, 10; ismutating=false)
    FCM = @inferred LinearMaps.CompositeMap{ComplexF64}((FC,))
    FCMv = @inferred LinearMaps.CompositeMap{ComplexF64}([FC,])
    FCiip = LinearMaps.CompositeMap{ComplexF64}((LinearMap{ComplexF64}(cumsum!, 10),))
    FCiipv = LinearMaps.CompositeMap{ComplexF64}([LinearMap{ComplexF64}(cumsum!, 10),])
    FCM2v = @inferred LinearMaps.CompositeMap{ComplexF64}([FC, FC])
    FCM2iipv = @inferred LinearMaps.CompositeMap{ComplexF64}([FCiip, FCiip])
    L = LowerTriangular(ones(10,10))
    @test_throws DimensionMismatch F * LinearMap(zeros(2,2))
    @test_throws ErrorException LinearMaps.CompositeMap{Float64}((FC, LinearMap(rand(10,10))))
    A = 2 * rand(ComplexF64, (10, 10)) .- 1
    B = rand(size(A)...)
    H = LinearMap(Hermitian(A'A))
    S = LinearMap(Symmetric(real(A)'real(A)))
    M = @inferred 1 * LinearMap(A)
    N = @inferred LinearMap(B)
    v = rand(ComplexF64, 10)
    α = rand(ComplexF64)
    @test FCiip * v == FCM * v == F * v == FCMv * v == FCiipv * v
    @test FCM2v * v == F * F * v == FCM2iipv * v
    @test mul!(zero([v v]), FCM, [v v]) == [F*v F*v]
    @test @inferred (F * F) * v == @inferred F * (F * v)
    @test @inferred (F * A) * v == @inferred F * (A * v)
    @test LinearMaps._compositemul!(zero(F * A * v), F * A, v, zero(A*v)) ≈ (F * A) * v
    @test @inferred (A * F) * v == @inferred A * (F * v)
    @test @inferred A * (F * F) * v == @inferred A * (F * (F * v))
    F2 = F*F
    FC2 = FC*FC
    F4 = FC2 * F2
    F4v = @inferred LinearMaps.CompositeMap{ComplexF64}([FC2, F2])
    @test occursin("10×10 LinearMaps.CompositeMap{$(eltype(F4))}", sprint((t, s) -> show(t, "text/plain", s), F4))
    @test length(F4.maps) == 4
    @test (@inferred F4 * v) == F4v * v == (@inferred F * (F * (F * (F * v))))
    @test @inferred Matrix(M * transpose(M)) ≈ A * transpose(A)
    @test @inferred !isposdef(M * transpose(M))
    @test @inferred isposdef(LinearMap(M * M', isposdef=true))
    @test @inferred issymmetric(N * N')
    @test @inferred ishermitian(N * N')
    @test @inferred !issymmetric(M' * M)
    @test @inferred ishermitian(M' * M)
    @test @inferred issymmetric(F'F)
    @test @inferred issymmetric(F'*S*F)
    @test @inferred ishermitian(F'F)
    @test @inferred ishermitian(LinearMaps.CompositeMap{ComplexF64}([F, F']))
    @test @inferred ishermitian(F'*H*F)
    @test @inferred ishermitian(LinearMaps.CompositeMap{ComplexF64}([F, H, F']))
    @test @inferred !issymmetric(FC'FC)
    @test @inferred ishermitian(FC'FC)
    @test @inferred ishermitian(FC'*H*FC)
    @test @inferred issymmetric(transpose(F) * F * 3)
    @test @inferred issymmetric(transpose(F) * 3 * F)
    @test @inferred !isposdef(-5*transpose(F) * F)
    @test @inferred ishermitian((M * F)' * M * 4 * F)
    @test @inferred transpose(M * F) == @inferred transpose(F) * transpose(M)
    @test @inferred (4*((-3*M)*2)) == @inferred -12M*2
    @test @inferred (4*((3*(-M))*2)*(-5)) == @inferred -12M*(-10)
    L = @inferred 3 * F + 1im * A + F * M' * F
    LF = 3 * Matrix(F) + 1im * A + Matrix(F) * Matrix(M)' * Matrix(F)
    @test Array(L) ≈ LF
    R1 = rand(ComplexF64, 10, 10); L1 = LinearMap(R1)
    R2 = rand(ComplexF64, 10, 10); L2 = LinearMap(R2)
    R3 = rand(ComplexF64, 10, 10); L3 = LinearMap(R3)
    CompositeR = *(R1, R2, R3)
    CompositeL = prod(LinearMap, [R1, R2, R3])
    @test prod([L1, L2, LinearMap(randn(10, 10))]) isa LinearMaps.CompositeMap{ComplexF64,<:LinearMapVector}
    @test (@inferred prod([L1, L2, L3])) isa LinearMaps.CompositeMap{<:Any,<:LinearMapVector}
    @test prod([L1, L2, L3]) == (@inferred L1 * prod([L2, L3])) == (@inferred prod([L1, L2]) * L3)
    @test (@inferred prod((L1, L2, L3))) isa LinearMaps.CompositeMap{<:Any,<:LinearMapTuple}
    # the methods for tuples of maps must not intersect tuples of other types (invalidations)
    @test !any(m -> m.module === LinearMaps,
        methods(mapreduce, Tuple{typeof(identity), typeof(Base.mul_prod), Tuple{Vararg{Int}}}))
    @test which(mapreduce, Tuple{typeof(identity), typeof(Base.mul_prod), Tuple{}}).module === Base
    @test (@inferred L1 * L2 * L3) == CompositeL == prod([L1, L2, L3])
    @test Matrix(L1 * L2) ≈ sparse(L1 * L2) ≈ R1 * R2
    @test Matrix(@inferred((α * L1) * (L2 * L3))::LinearMaps.ScaledMap) ≈ α * CompositeR
    @test Matrix(@inferred((L1 * L2) * (L3 * α))::LinearMaps.ScaledMap) ≈ α * CompositeR
    @test @inferred transpose(CompositeL) == transpose(L3) * transpose(L2) * transpose(L1)
    @test @inferred adjoint(CompositeL) == L3' * L2' * L1'
    @test @inferred adjoint(adjoint((CompositeL))) == CompositeL
    @test transpose(transpose((CompositeL))) == CompositeL
    Lt = @inferred transpose(LinearMap(CompositeL))
    @test Lt * v ≈ transpose(CompositeR) * v
    Lc = @inferred adjoint(LinearMap(CompositeL))
    @test Lc * v ≈ adjoint(CompositeR) * v

    # convert to AbstractMatrix
    for A in (LinearMap(sprandn(10, 10, 0.3)), LinearMap(rand()*I, 10))
        for B in (LinearMap(sprandn(10, 10, 0.3)), LinearMap(rand()*I, 10))
            AA = convert(AbstractMatrix, A*B)
            if A isa LinearMaps.UniformScalingMap && B isa LinearMaps.UniformScalingMap
                @test isdiag(AA)
            else
                @test issparse(AA)
            end
        end
    end

    # test inplace operations
    w = similar(v)
    mul!(w, L, v)
    @test w ≈ LF * v

    # test composition of several maps with shared data #31
    global sizes = ( (5, 2), (3, 3), (3, 2), (2, 2), (9, 2), (7, 1) )
    N = length(sizes) - 1
    global Lf = []
    global Lt = []
    global Lc = []

    # build list of operators [LN, ..., L2, L1] for each mode
    for (fi, i) in [ (Symbol("f$i"), i) for i in 1:N]
        @eval begin
            function ($fi)(source)
                dest = ones(prod(sizes[$i + 1]))
                tmp = reshape(source, sizes[$i])
                return conj.($i * dest)
            end
            insert!(Lf, 1, LinearMap($fi, prod(sizes[$i + 1]), prod(sizes[$i])))
            insert!(Lt, 1, LinearMap(x -> x, $fi, prod(sizes[$i]), prod(sizes[$i + 1])))
            insert!(Lc, 1, LinearMap{ComplexF64}(x -> x, $fi, prod(sizes[$i]), prod(sizes[$i + 1])))
        end
    end
    @test size(prod(Lf[1:N])) == (prod(sizes[end]), prod(sizes[1]))
    @test isreal(prod(Lf[1:N]))
    # multiply as composition and as recursion
    v1 = ones(prod(sizes[1]))
    u1 = ones(prod(sizes[1]))
    w1 = im.*ones(ComplexF64, prod(sizes[1]))
    for i = N:-1:1
        v2 = prod(Lf[i:N]) * ones(prod(sizes[1]))
        i < N && (y2 = mul!(zero(v2), prod(Lf[i:N]), ones(prod(sizes[1]))))
        u2 = transpose(LinearMap(prod(Lt[N:-1:i]))) * ones(prod(sizes[1]))
        w2 = adjoint(LinearMap(prod(Lc[N:-1:i]))) * ones(prod(sizes[1]))

        v1 = Lf[i] * v1
        u1 = transpose(Lt[i]) * u1
        w1 = adjoint(Lc[i]) * w1

        @test v1 == v2
        i < N && @test v2 == y2
        @test u1 == u2
        @test w1 == w2
    end
    L1 = LinearMap(rand(2,3))
    L2 = LinearMap(rand(4,2))
    L3 = LinearMap(rand(3, 4))
    L4 = LinearMap(rand(5, 3))
    Ls = L4*L3*L2*L1
    X = rand(size(Ls, 2), 10)
    Y = similar(X, (size(Ls, 1), size(X, 2)))
    @test mul!(Y, Ls, X) ≈ L4.lmap * L3.lmap * L2.lmap * L1.lmap * X

    # test isposdef on a case where sufficient conditions work
    B = LinearMap([1 0; 0 1], isposdef=true) # isposdef!
    C = B' * B * B * B * B # no B' at end on purpose
    @test @inferred isposdef(C)
    @test @inferred isposdef(LinearMaps.CompositeMap{Float64}([B, B, B, B, B']))
    @test @inferred isposdef(B * B) # even case for empty tuple test
    @test @inferred isposdef(LinearMaps.CompositeMap{Float64}([B, B]))

    M = LinearMap(cumsum, 3)
    for i in 1:4
        P = prod(fill(M, i))
        @test P isa LinearMaps.CompositeMap{<:Any,<:LinearMapVector}
        @test P * ones(3) == (LowerTriangular(ones(3,3))^i) * ones(3)
    end
end

# test product of 2-arg FunctionMaps
# the following tests don't work when wrapped in a testset
N = 100
function planA()
    y = zeros(N) # workspace
    A = LinearMap{Float64}(x -> (y .= x .+ 1; y), N)
    return A, y
end
function planB()
    y = zeros(N) # workspace
    A = LinearMap{Float64}(x -> (y .= x ./ 2; y), N)
    return A, y
end
A, ya = planA()
B, yb = planB()
x = zeros(N)
C = @inferred A*B; C*x
@test C*x === ya == ones(N)
D = @inferred B*A; D*x
@test D*x === yb == fill(0.5, N)
@test (@allocated C*x) == 0
mul!(deepcopy(ya), C, x)
y = deepcopy(ya)
@test (@allocated mul!(y, C, x)) == 0

@testset "composition of zero or one map" begin
    for maps in ((), LinearMap[], LinearMap{Float64}[])
        @test_throws AssertionError LinearMaps.CompositeMap{Float64}(maps)
    end
    @test_throws AssertionError prod(LinearMap[])
    @test_throws AssertionError prod(LinearMap{Float64}[])

    A = Matrix(LowerTriangular(ones(3, 3)))
    x = rand(3)
    X = rand(3, 2)
    FiveArgMap = LinearMap(A)
    ThreeArgMap = LinearMap{Float64}(cumsum!, 3; ismutating=true)
    TwoArgMap = LinearMap{Float64}(cumsum, 3; ismutating=false)
    for L in (FiveArgMap, ThreeArgMap, TwoArgMap), maps in ((L,), [L], LinearMap[L])
        C = LinearMaps.CompositeMap{Float64}(maps)
        @test size(C) == (3, 3)
        @test C * x ≈ A * x
        @test Matrix(C) ≈ A
        for z in (x, X)
            @test mul!(similar(z), C, z) ≈ A * z
            @test mul!(ones(size(z)), C, z, 2, 3) ≈ 2 * (A * z) .+ 3
        end
    end
end

@testset "products do not reuse arrays returned by their maps" begin
    x = [1.0, 2.0, 3.0]
    L = LowerTriangular(ones(3, 3))
    A, B, C = rand(3, 3), rand(3, 5), rand(5, 3)
    Z = rand(ComplexF64, 3, 3)
    workspace = zeros(3)
    CS! = LinearMap{Float64}(cumsum!, 3; ismutating=true)
    Id = LinearMap{Float64}(identity, 3) # returns its argument
    W = LinearMap{Float64}(x -> (workspace .= 2 .* x; workspace), 3) # returns its workspace
    LA, LB, LC, LZ = map(LinearMap, (A, B, C, Z))
    for (maps, M) in (((CS!, LA, LA, Id), L * A * A),
                      ((CS!, LB, LC, LA, Id), L * B * C * A),
                      ((CS!, LA, Id, LA), L * A * A),
                      ((CS!, LA, LA, Id, Id), L * A * A),
                      ((CS!, LB, LC, LA, W), 2 * L * B * C * A),
                      ((LA, LZ, LA, LA), A * Z * A * A)), # different eltypes
            P in (prod(maps), prod(LinearMap[maps...]))
        for _ in 1:2 # repeated application
            @test P * x ≈ M * [1, 2, 3]
            @test x == [1, 2, 3] # input is left untouched
            @test length(workspace) == 3
        end
        X = [x 2x]
        Y = ones(eltype(P), 3, 2)
        @test mul!(copy(Y), P, X) ≈ M * X
        for α in (0, 1, 2), β in (0, 1, 3)
            @test mul!(copy(Y), P, X, α, β) ≈ M * X * α + Y * β
        end
        @test X == [1 2; 2 4; 3 6]
    end
end

@testset "vector-backed products do not mutate their maps" begin
    x = [1.0, 2.0, 3.0]
    A = [1.0 2.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    B = [1.0 0.0 0.0; 3.0 1.0 0.0; 0.0 0.0 1.0]
    twoarg(M) = LinearMap{Float64}(x -> M * x, x -> M' * x, 3; ismutating=false)
    for (F, G) in ((LinearMap(A), LinearMap(B)), (twoarg(A), twoarg(B))),
            V in (LinearMap{Float64}, LinearMap)
        maps = V[F, G]
        P = prod(maps)
        @test maps[1] === F && maps[2] === G # input is left untouched
        @test P.maps !== maps
        for _ in 1:2 # repeated application
            @test P * x ≈ A * B * x
            @test mul!(similar(x), P, x) ≈ A * B * x
        end
        for f in (transpose, adjoint)
            @test f(P) * x ≈ f(A * B) * x
            @test f(P) * x ≈ f(A * B) * x
            @test P * x ≈ A * B * x
        end
        @test P.maps[1] === G && P.maps[2] === F
    end
end

@testset "multiplication with preallocated intermediate storage" begin
    A, B, C, D = rand(4, 6), rand(6, 3), rand(3, 5), rand(5, 5)
    F = LinearMap{Float64}((y, x) -> mul!(y, C, x), (y, x) -> mul!(y, C', x), 3, 5; ismutating=true)
    G = LinearMap{Float64}(x -> C * x, x -> C' * x, 3, 5)
    alloc(args...) = @allocated LinearMaps._compositemul!(args...)
    for (L, M) in ((LinearMap(A) * B, A * B), (LinearMap(A) * B * F, A * B * C),
                   (LinearMap(A) * B * F * D, A * B * C * D), (LinearMap(A) * B * G * D, A * B * C * D)),
            K in (L, LinearMaps.CompositeMap{Float64}(LinearMap{Float64}[L.maps...])),
            sz in ((), (2,))
        x, y = rand(size(M, 2), sz...), zeros(4, sz...)
        x0 = copy(x)
        # larger than or as large as needed
        for n in (6, 8)
            source, dest = fill(NaN, n, sz...), fill(NaN, n, sz...)
            @test LinearMaps._compositemul!(y, K, x, source, dest) === y
            @test y ≈ M * x0
            @test x == x0
            @test LinearMaps._compositemul!(y, K, x, source) ≈ M * x0
            if isempty(sz) && L === K && !any(==(G), L.maps)
                alloc(y, K, x, source, dest)
                @test alloc(y, K, x, source, dest) == 0
            end
        end
        @test LinearMaps._compositemul!(y, K, x) ≈ M * x0
    end
    # required sizes: 5 and 6 for the first array, 3 for the second one
    for P in (LinearMap(A) * B * C * D, LinearMaps.CompositeMap{Float64}(LinearMap{Float64}[(LinearMap(A) * B * C * D).maps...]))
        x, X, y, Y = rand(5), rand(5, 2), zeros(4), zeros(4, 2)
        mul(args...) = LinearMaps._compositemul!(args...)
        @test mul(y, P, x, zeros(6), zeros(3)) ≈ A * B * C * D * x
        @test mul(Y, P, X, zeros(6, 2), zeros(3, 2)) ≈ A * B * C * D * X
        err = DimensionMismatch("array `source` for intermediate results has size (5,), but needs to have at least size (6,)")
        @test_throws err mul(y, P, x, zeros(5), zeros(3))
        err = DimensionMismatch("array `dest` for intermediate results has size (2,), but needs to have at least size (3,)")
        @test_throws err mul(y, P, x, zeros(6), zeros(2))
        @test_throws DimensionMismatch mul(Y, P, X, zeros(6, 1), zeros(3, 2))
        @test_throws DimensionMismatch mul(Y, P, X, zeros(12), zeros(6))
    end
end

@testset "properties of products" begin
    B = rand(ComplexF64, 3, 3)
    LB = LinearMap(B)
    S = LinearMap(B + transpose(B); issymmetric=true, ishermitian=false)
    H = LinearMap(B + B'; ishermitian=true)
    D = LinearMap(B * B' + I; ishermitian=true, isposdef=true)
    for f in (identity, P -> prod(LinearMap[reverse(P.maps)...])) # tuple and vector
        @test issymmetric(f(transpose(LB) * S * LB))
        @test issymmetric(f(transpose(LB) * LB))
        @test !issymmetric(f(LB' * S * LB))
        @test ishermitian(f(LB' * H * LB))
        @test ishermitian(f(LB' * LB))
        @test !ishermitian(f(transpose(LB) * H * LB))
        @test !ishermitian(f(LB' * LB * LB))
        @test isposdef(f(D * D * D))
        @test isposdef(f(D * D))
        @test !isposdef(f(D * H * D))
    end
end

@testset "5-arg multiplication of products with matrices" begin
    A, B, C = rand(3, 4), rand(ComplexF64, 4, 2), rand(2, 5)
    F = LinearMap{Float64}(x -> A * x, x -> A' * x, 3, 4)
    X = rand(5, 2)
    Y = rand(ComplexF64, 3, 2)
    for maps in ((A, B, C), (F, B, C)), P in (prod(map(LinearMap, maps)), prod(LinearMap[map(LinearMap, maps)...]))
        for α in (0, 1, 2), β in (0, 1, 3)
            @test mul!(copy(Y), P, X, α, β) ≈ A * B * C * X * α + Y * β
        end
    end
end

@testset "number of intermediate matrices in products" begin
    n, k = 1000, 10
    F = LinearMap{Float64}(cumsum!, (y, x) -> y .= 2 .* x, n; ismutating=true)
    D = LinearMap(Diagonal(rand(n)))
    X, Y = rand(n, k), rand(n, k)
    # the overhead per column is much smaller than a column
    nmatrices(Y, L, X, αβ...) = (@allocated mul!(Y, L, X, αβ...)) ÷ sizeof(Y)
    # products of function maps reuse vectors, otherwise there is one matrix for each map but
    # the last one, unless that needs storage for adding to Y
    for (L, N, Nadd) in ((F * F, 0, 0), (F * F * F * F, 0, 0), (F * 2F', 0, 0),
                         (D * F, 1, 1), (F * D, 1, 2), (D * F * D, 2, 2))
        for (αβ, M) in (((), N), ((2.0, 0.0), N), ((2.0, 3.0), Nadd))
            nmatrices(Y, L, X, αβ...)
            @test nmatrices(Y, L, X, αβ...) == M
        end
    end
end

@testset "products of function maps with matrices" begin
    A, B, C, Z = rand(4, 6), rand(6, 3), rand(3, 5), rand(ComplexF64, 5, 5)
    iip(M) = LinearMap{eltype(M)}((y, x) -> mul!(y, M, x), (y, x) -> mul!(y, M', x), size(M)...; ismutating=true)
    oop(M) = LinearMap{eltype(M)}(x -> M * x, x -> M' * x, size(M)...; ismutating=false)
    P = iip(A) * oop(B) * iip(C)
    for (L, M) in ((iip(A) * iip(B), A * B), (P, A * B * C), (P', (A * B * C)'),
                   (LinearMaps.CompositeMap{Float64}(LinearMap[P.maps...]), A * B * C),
                   (oop(A) * iip(B) * oop(C) * iip(Z), A * B * C * Z)) # mixed eltypes
        (m, n), T = size(L), eltype(L)
        X, Y, V, W = rand(T, n, 3), rand(T, m, 3), rand(T, 3, m), rand(T, 3, n)
        X0 = copy(X)
        @test mul!(copy(Y), L, X) ≈ M * X
        @test mul!(copy(Y), L, sparse(X)) ≈ M * X
        @test mul!(copy(W), V, L) ≈ V * M
        for α in (0, 2), β in (0, 3)
            @test mul!(copy(Y), L, X, α, β) ≈ M * X * α + Y * β
        end
        @test mul!(copy(W), V, L, 2, 3) ≈ V * M * 2 + W * 3
        @test X == X0
    end
    X = rand(ComplexF64, 5, 3)
    @test mul!(zeros(ComplexF64, 4, 3), P, X) ≈ A * B * C * X
end

@testset "plans for products" begin
    iip(M) = LinearMap{eltype(M)}((y, x) -> mul!(y, M, x), (y, x) -> mul!(y, M', x), size(M)...; ismutating=true)
    oop(M) = LinearMap{eltype(M)}(x -> M * x, x -> M' * x, size(M)...; ismutating=false)
    alloc(y, L, x, αβ...) = (mul!(y, L, x, αβ...); @allocated mul!(y, L, x, αβ...))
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
    # multiples of products
    H = LinearMap{Float64}(cumsum!, (y, x) -> reverse!(cumsum!(y, reverse(x))), 500; ismutating=true)
    for z in (rand(500), rand(500, 3))
        K = 2D * H
        for (Q, K) in ((LinearMaps.plan(K, z), K), (LinearMaps.plan(K, z)', K'))
            @test mul!(copy(z), Q, z, 2, 3) ≈ mul!(copy(z), K, z, 2, 3)
        end
        @test alloc(copy(z), LinearMaps.plan(K, z), z, 2.0, 3.0) < 500
    end
    @test LinearMaps.plan(W, x) === W
    # wrong element type or number of columns
    @test_throws ArgumentError P * rand(ComplexF64, 5)
    @test_throws DimensionMismatch mul!(zeros(5, 4), LinearMaps.plan(L, X), rand(5, 4))
    @test_throws DimensionMismatch P * rand(6)
end
