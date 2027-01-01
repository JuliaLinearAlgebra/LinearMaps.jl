struct KroneckerMap{T, As<:LinearMapTupleOrVector} <: LinearMap{T}
    maps::As
    function KroneckerMap{T}(maps::LinearMapTupleOrVector) where {T}
        @assert length(maps) > 0 "KroneckerMap constructor needs at least one LinearMap"
        # maps are constructed during multiplication, so let the compiler elide this for tuples
        all(A -> promote_type(T, eltype(A)) == T, maps) ||
            error(lazy"eltypes $(map(eltype, maps)) cannot be promoted to $T in KroneckerMap constructor")
        return new{T,typeof(maps)}(maps)
    end
end

"""
    kron(A::LinearMap, B::LinearMap)::KroneckerMap
    kron(A, B, Cs...)::KroneckerMap

Construct a (lazy) representation of the Kronecker product `A⊗B`. One of the two factors
can be an `AbstractMatrix`, which is then promoted to a `LinearMap` automatically.

To avoid fallback to the generic [`Base.kron`](@ref) in the multi-map case,
there must be a `LinearMap` object among the first 8 arguments in usage like
`kron(A, B, Cs...)`.

For convenience, one can also use `A ⊗ B` or `⊗(A, B, Cs...)` (typed as `\\otimes+TAB`) to construct the
`KroneckerMap`, even when all arguments are of `AbstractMatrix` type.

If `A`, `B`, `C` and `D` are linear maps of such size that one can form the matrix
products `A*C` and `B*D`, then the mixed-product property `(A⊗B)*(C⊗D) = (A*C)⊗(B*D)`
holds. Upon vector multiplication, this rule is applied if it avoids intermediate vectors that
are much longer than both the input and the output.

# Examples
```jldoctest; setup=(using LinearAlgebra, SparseArrays, LinearMaps)
julia> J = LinearMap(I, 2) # 2×2 identity map
2×2 LinearMaps.UniformScalingMap{Bool} with scaling factor: true

julia> E = spdiagm(-1 => trues(1)); D = E + E' - 2I;

julia> Δ = kron(D, J) + kron(J, D); # discrete 2D-Laplace operator

julia> Matrix(Δ)
4×4 Matrix{Int64}:
 -4   1   1   0
  1  -4   0   1
  1   0  -4   1
  0   1   1  -4
```
"""
Base.kron(A::LinearMap, B::LinearMap) =
    KroneckerMap{promote_type(eltype(A), eltype(B))}((A, B))
Base.kron(A::LinearMap, B::KroneckerMap) =
    KroneckerMap{promote_type(eltype(A), eltype(B))}(_combine(A, B.maps))
Base.kron(A::KroneckerMap, B::LinearMap) =
    KroneckerMap{promote_type(eltype(A), eltype(B))}(_combine(A.maps, B))
Base.kron(A::KroneckerMap, B::KroneckerMap) =
    KroneckerMap{promote_type(eltype(A), eltype(B))}(_combine(A.maps, B.maps))
# hoist out scalings
Base.kron(A::ScaledMap, B::LinearMap) = A.λ * kron(A.lmap, B)
Base.kron(A::LinearMap, B::ScaledMap) = kron(A, B.lmap) * B.λ
Base.kron(A::ScaledMap, B::ScaledMap) = (A.λ * B.λ) * kron(A.lmap, B.lmap)
# reduce UniformScalingMaps
Base.kron(A::UniformScalingMap, B::UniformScalingMap) = UniformScalingMap(A.λ * B.λ, A.M * B.M)
# disambiguation
Base.kron(A::ScaledMap, B::KroneckerMap) = A.λ * kron(A.lmap, B)
Base.kron(A::KroneckerMap, B::ScaledMap) = kron(A, B.lmap) * B.λ
# generic definitions
Base.kron(A::LinearMap, B::LinearMap, C::LinearMap, Ds::LinearMap...) =
    kron(kron(A, B), C, Ds...)
Base.kron(A::AbstractVecOrMatOrQ, B::LinearMap) = kron(LinearMap(A), B)
Base.kron(A::LinearMap, B::AbstractVecOrMatOrQ) = kron(A, LinearMap(B))
# promote AbstractMatrix arguments to LinearMaps, then take LinearMap-Kronecker product
for k in 3:8 # is 8 sufficient?
    Is = ntuple(n->:($(Symbol(:A, n))::AbstractVecOrMatOrQ), Val(k-1))
    # yields (:A1, :A2, :A3, ..., :A(k-1))
    L = :($(Symbol(:A, k))::LinearMap)
    # yields :Ak::LinearMap
    mapargs = ntuple(n -> :(LinearMap($(Symbol(:A, n)))), Val(k-1))
    # yields (:LinearMap(A1), :LinearMap(A2), ..., :LinearMap(A(k-1)))

    @eval Base.kron($(Is...), $L, As::MapOrVecOrMat...) =
        kron($(mapargs...), $(Symbol(:A, k)), convert_to_lmaps(As...)...)
end

@doc raw"""
    squarekron(A₁::MapOrMatrix, A₂::MapOrMatrix, A₃::MapOrMatrix, Aᵢ::MapOrMatrix...)::CompositeMap

Construct a (lazy) representation of the Kronecker product `⨂ᵢ₌₁ⁿ Aᵢ` of at least 3 _square_
Kronecker factors. In contrast to [`kron`](@ref), this function assumes that all Kronecker
factors are square, and makes use of the following identity[^1]:

```math
\bigotimes_{i=1}^n A_i = \prod_{i=1}^n I_1 \otimes \ldots \otimes I_{i-1} \otimes A_i \otimes I_{i+1} \otimes \ldots \otimes I_n
```

where ``I_k`` is an identity matrix of the size of ``A_k``. By associativity, the
Kronecker product of the identity operators may be combined to larger identity operators
``I_{1:i-1}`` and ``I_{i+1:n}``, which yields

```math
\bigotimes_{i=1}^n A_i = \prod_{i=1}^n I_{1:i-1} \otimes A_i \otimes I_{i+1:n}
```

i.e., a `CompositeMap` where each factor is a Kronecker product consisting of three maps:
outer `UniformScalingMap`s and the respective Kronecker factor. This representation is
expected to yield significantly faster multiplication (and reduce memory allocation)
compared to [`kron`](@ref), but benchmarking intended use cases is highly recommended.

[^1]: Fernandes, P. and Plateau, B. and Stewart, W. J. ["Efficient Descriptor-Vector Multiplications in Stochastic Automata Networks"](https://doi.org/10.1145/278298.278303), _Journal of the ACM_, 45(3), 381–414, 1998.
"""
function squarekron(A::MapOrMatrix, B::MapOrMatrix, C::MapOrMatrix, Ds::MapOrMatrix...)
    maps = (A, B, C, Ds...)
    all(_issquare, maps) || throw(ArgumentError("operators need to be square in squarekron"))
    ns = map(a -> size(a, 1), maps)
    firstmap = first(maps) ⊗ UniformScalingMap(true, prod(ns[2:end]))
    lastmap  = UniformScalingMap(true, prod(ns[1:end-1])) ⊗ last(maps)
    middlemaps = prod(enumerate(maps[2:end-1])) do (i, map)
        UniformScalingMap(true, prod(ns[1:i])) ⊗ map ⊗ UniformScalingMap(true, prod(ns[i+2:end]))
    end
    return firstmap * middlemaps * lastmap
end

struct KronPower{p}
    function KronPower(p::Integer)
        p > 1 || throw(ArgumentError(lazy"the Kronecker power is only defined for exponents larger than 1, got $p"))
        return new{p}()
    end
end

"""
    ⊗(k::Integer)

Construct a lazy representation of the `k`-th Kronecker power
`A^⊗(k) = A ⊗ A ⊗ ... ⊗ A`, where `A` can be an `AbstractMatrix` or a `LinearMap`.
"""
⊗(k::Integer) = KronPower(k)

⊗(A, B, Cs...) = kron(convert_to_lmaps(A, B, Cs...)...)

Base.:(^)(A::MapOrMatrix, ::KronPower{p}) where {p} =
    kron(ntuple(n -> convert(LinearMap, A), Val(p))...)

Base.size(A::KroneckerMap) = map(*, size.(A.maps)...)

LinearAlgebra.issymmetric(A::KroneckerMap) = all(issymmetric, A.maps)
LinearAlgebra.ishermitian(A::KroneckerMap) = all(ishermitian, A.maps)
LinearAlgebra.isposdef(A::KroneckerMap) = all(isposdef, A.maps)

LinearAlgebra.adjoint(A::KroneckerMap{<:RealOrComplex}) =
    KroneckerMap{eltype(A)}(map(adjoint, A.maps))
# for potentially non-commutative number types, (a * b)' = b' * a', hence
# (A ⊗ B)' = (I ⊗ B') * (A' ⊗ I)
function LinearAlgebra.adjoint(K::KroneckerMap{T}) where {T}
    length(K.maps) == 1 && return KroneckerMap{T}(map(adjoint, K.maps))
    A, B = _splitkron(K)
    IA = UniformScalingMap(true, size(A, 2))
    IB = UniformScalingMap(true, size(B, 1))
    return KroneckerMap{T}((IA, adjoint(B))) * KroneckerMap{T}((adjoint(A), IB))
end
LinearAlgebra.transpose(A::KroneckerMap) = KroneckerMap{eltype(A)}(map(transpose, A.maps))

Base.:(==)(A::KroneckerMap, B::KroneckerMap) =
    (eltype(A) == eltype(B) && _equalmaps(A.maps, B.maps))

#################
# multiplication helper functions
#################

# Y = (A ⊗ B) * X, where X has k columns, using (A ⊗ B) * vec(Z) = vec(B * Z * transpose(A))
@inline function _kronmul!(Y, A, B, X, k)
    (ma, na), (mb, nb) = size(A), size(B)
    if !(eltype(A) <: RealOrComplex && eltype(B) <: RealOrComplex && eltype(X) <: RealOrComplex)
        # numbers may not commute: apply B first, and multiply by A from the left
        temp = similar(Y, (mb, na * k))
        _unsafe_mul!(temp, B, _reshape(X, (nb, na * k)))
        _rightmul!((Yj, Tj, A) -> _unsafe_mul!(transpose(Yj), A, transpose(Tj)), Y, temp, A, mb, k)
    elseif A isa UniformScalingMap
        _unsafe_mul!(_reshape(Y, (mb, ma * k)), B, _reshape(X, (nb, na * k)))
        isone(A.λ) || rmul!(Y, A.λ)
    elseif B isa UniformScalingMap
        _rightmul!(_mul_transpose!, Y, X, A, mb, k)
        isone(B.λ) || lmul!(B.λ, Y)
    # minimize intermediate memory allocation
    elseif nb * ma <= mb * na
        temp = similar(Y, (nb, ma * k))
        _rightmul!(_mul_transpose!, temp, X, A, nb, k)
        _unsafe_mul!(_reshape(Y, (mb, ma * k)), B, temp)
    else
        temp = similar(Y, (mb, na * k))
        _unsafe_mul!(temp, B, _reshape(X, (nb, na * k)))
        _rightmul!(_mul_transpose!, Y, temp, A, mb, k)
    end
    return Y
end

# avoid allocating a new array if the shape is right already
_reshape(X::AbstractArray, dims) = reshape(X, dims)
_reshape(X::Matrix, dims) = size(X) == dims ? X : reshape(X, dims)

_mul_transpose!(Y, X, A) = _unsafe_mul!(Y, X, transpose(A))

# apply mul!(Yⱼ, Xⱼ, A) to the k consecutive blocks Yⱼ and Xⱼ of Y and X with m rows each
@inline function _rightmul!(mul!::F, Y, X, A, m, k) where {F}
    ma, na = size(A)
    if k == 1
        mul!(_reshape(Y, (m, ma)), _reshape(X, (m, na)), A)
    else
        Ys, Xs = _reshape(Y, (m, ma * k)), _reshape(X, (m, na * k))
        for j in 1:k
            @views mul!(Ys[:, (j-1)*ma+1:j*ma], Xs[:, (j-1)*na+1:j*na], A)
        end
    end
    return Y
end

const VectorMap{T} = WrappedMap{T,<:AbstractVector}
const AdjOrTransVectorMap{T} = WrappedMap{T,<:LinearAlgebra.AdjOrTransAbsVec}

#################
# multiplication with vectors & matrices
#################

const OuterProductMap{T} = KroneckerMap{T, <:Tuple{VectorMap, AdjOrTransVectorMap}}
function _unsafe_mul!(y, L::OuterProductMap, x::AbstractVector)
    a, bt = L.maps
    mul!(y, a.lmap, bt.lmap * x)
end
function _unsafe_mul!(y, L::KroneckerMap{<:Any,<:Tuple{VectorMap,VectorMap}}, x::AbstractVector)
    a, b = L.maps
    kron!(y, a.lmap, b.lmap)
    rmul!(y, first(x))
    return y
end
_unsafe_mul!(Y, L::KroneckerMap{<:Any,<:Tuple{VectorMap,Union{VectorMap,AdjOrTransVectorMap}}}, X::AbstractMatrix) =
    _generic_map_mul!(Y, L, X)
function _unsafe_mul!(y, L::KroneckerMap, x::AbstractVector)
    require_one_based_indexing(y)
    length(L.maps) == 1 && return _unsafe_mul!(y, first(L.maps), x)
    _kronmul!(y, _splitkron(L)..., x, 1)
    return y
end
function _unsafe_mul!(Y, L::KroneckerMap, X::AbstractMatrix)
    require_one_based_indexing(Y)
    length(L.maps) == 1 && return _unsafe_mul!(Y, first(L.maps), X)
    if vec(Y) isa StridedVector && vec(X) isa StridedVector
        _kronmul!(Y, _splitkron(L)..., X, size(X, 2))
    else # reshaping prevents the use of BLAS, except for single columns
        _generic_map_mul!(Y, L, X)
    end
    return Y
end

# split a Kronecker product of at least two maps into the first map and the remaining product
_splitkron(K::KroneckerMap{<:Any,<:Tuple{LinearMap,LinearMap}}) = K.maps
function _splitkron(K::KroneckerMap{T}) where {T}
    rest = _tail(K.maps)
    return first(K.maps), length(rest) == 1 ? first(rest) : KroneckerMap{T}(rest)
end

# mixed-product rule
# (A₁⊗B₁⊗...) * (A₂⊗B₂⊗...) * ... * (Aᵣ⊗Bᵣ⊗...) = (A₁*A₂*...*Aᵣ) ⊗ (B₁*B₂*...*Bᵣ) ⊗ ...
function _unsafe_mul!(y,
                        L::CompositeMap{T,<:Union{Tuple{KroneckerMap,Vararg{KroneckerMap}},AbstractVector{<:KroneckerMap}}},
                        x::AbstractVector) where {T}
    if _usemixedproduct(L)
        factors = map(K -> K.maps, reverse(L.maps))
        return _unsafe_mul!(y, KroneckerMap{T}(map(*, factors...)), x)
    else
        return invoke(_unsafe_mul!, Tuple{Any,CompositeMap,AbstractVector}, y, L, x)
    end
end

# The mixed-product rule is typically slower than applying one Kronecker product after the
# other, unless this requires intermediate vectors much longer than the input and the output.
# In benchmarks with dense matrices, the break-even point was at a factor of 25 to 64 for
# large matrices, and higher for small ones, where the absolute difference is small.
function _usemixedproduct(L::CompositeMap{T}) where {T}
    T <: RealOrComplex || return false # requires commutativity
    maps = L.maps
    maximum(K -> size(K, 1), maps) > 50 * maximum(size(L)) || return false
    n = length(first(maps).maps)
    return all(K -> length(K.maps) == n, maps) &&
        all(((B, A),) -> all(_iscompatible, zip(A.maps, B.maps)), zip(_front(maps), _tail(maps)))
end

###############
# KroneckerSumMap
###############
struct KroneckerSumMap{T, As<:Tuple{LinearMap, LinearMap}} <: LinearMap{T}
    maps::As
    function KroneckerSumMap{T}(maps::Tuple{LinearMap,LinearMap}) where {T}
        A1, A2 = maps
        (_issquare(A1) && _issquare(A2)) ||
            throw(ArgumentError("operators need to be square in Kronecker sums"))
        for TA in Base.Iterators.map(eltype, maps)
            promote_type(T, TA) == T ||
                error(lazy"eltype $TA cannot be promoted to $T in KroneckerSumMap constructor")
        end
        return new{T, typeof(maps)}(maps)
    end
end

"""
    kronsum(A, B)::KroneckerSumMap
    kronsum(A, B, Cs...)::KroneckerSumMap

Construct a (lazy) representation of the Kronecker sum `A⊕B = A ⊗ Ib + Ia ⊗ B`
of two square linear maps of type `LinearMap` or `AbstractMatrix`. Here, `Ia`
and `Ib` are identity operators of the size of `A` and `B`, respectively.
Arguments of type `AbstractMatrix` are automatically promoted to `LinearMap`.

For convenience, one can also use `A ⊕ B` or `⊕(A, B, Cs...)` (typed as
`\\oplus+TAB`) to construct the `KroneckerSumMap`.

# Examples
```jldoctest; setup=(using LinearAlgebra, SparseArrays, LinearMaps)
julia> J = LinearMap(I, 2) # 2×2 identity map
2×2 LinearMaps.UniformScalingMap{Bool} with scaling factor: true

julia> E = spdiagm(-1 => trues(1)); D = LinearMap(E + E' - 2I);

julia> Δ₁ = kron(D, J) + kron(J, D); # discrete 2D-Laplace operator, Kronecker sum

julia> Δ₂ = kronsum(D, D);

julia> Δ₃ = D^⊕(2);

julia> Matrix(Δ₁) == Matrix(Δ₂) == Matrix(Δ₃)
true
```
"""
kronsum(A::MapOrMatrix, B::MapOrMatrix) =
    KroneckerSumMap{promote_type(eltype(A), eltype(B))}(convert_to_lmaps(A, B))
kronsum(A::MapOrMatrix, B::MapOrMatrix, C::MapOrMatrix, Ds::MapOrMatrix...) =
    kronsum(A, kronsum(B, C, Ds...))

@doc raw"""
    sumkronsum(A, B)::LinearCombination
    sumkronsum(A, B, Cs...)::LinearCombination

Construct a (lazy) representation of the Kronecker sum `A⊕B` of two or more square
objects of type `LinearMap` or `AbstractMatrix`. This function makes use of the following
representation of Kronecker sums[^1]:

```math
\bigoplus_{i=1}^n A_i = \sum_{i=1}^n I_1 \otimes \ldots \otimes I_{i-1} \otimes A_i \otimes I_{i+1} \otimes \ldots \otimes I_n
```

where ``I_k`` is the identity operator of the size of ``A_k``. By associativity, the
Kronecker product of the identity operators may be combined to larger identity operators
``I_{1:i-1}`` and ``I_{i+1:n}``, which yields

```math
\bigoplus_{i=1}^n A_i = \sum_{i=1}^n I_{1:i-1} \otimes A_i \otimes I_{i+1:n},
```

i.e., a `LinearCombination` where each summand is a Kronecker product consisting of three
maps: outer `UniformScalingMap`s and the respective Kronecker factor. This representation is
expected to yield significantly faster multiplication (and reduce memory allocation)
compared to [`kronsum`](@ref), especially for 3 or more Kronecker summands, but
benchmarking intended use cases is highly recommended.

# Examples
```jldoctest; setup=(using LinearAlgebra, SparseArrays, LinearMaps)
julia> J = LinearMap(I, 2) # 2×2 identity map
2×2 LinearMaps.UniformScalingMap{Bool} with scaling factor: true

julia> E = spdiagm(-1 => trues(1)); D = LinearMap(E + E' - 2I);

julia> Δ₁ = kron(D, J) + kron(J, D); # discrete 2D-Laplace operator, Kronecker sum

julia> Δ₂ = sumkronsum(D, D);

julia> Δ₃ = D^⊕(2);

julia> Matrix(Δ₁) == Matrix(Δ₂) == Matrix(Δ₃)
true
```

[^1]: Fernandes, P. and Plateau, B. and Stewart, W. J. ["Efficient Descriptor-Vector Multiplications in Stochastic Automata Networks"](https://doi.org/10.1145/278298.278303), _Journal of the ACM_, 45(3), 381–414, 1998.
"""
function sumkronsum(A::MapOrMatrix, B::MapOrMatrix)
    (_issquare(A) && _issquare(B)) || throw(ArgumentError("operators need to be square in Kronecker sums"))
    A ⊗ UniformScalingMap(true, size(B,1)) + UniformScalingMap(true, size(A,1)) ⊗ B
end
function sumkronsum(A::MapOrMatrix, B::MapOrMatrix, C::MapOrMatrix, Ds::MapOrMatrix...)
    maps = (A, B, C, Ds...)
    all(_issquare, maps) || throw(ArgumentError("operators need to be square in Kronecker sums"))
    ns = map(a -> size(a, 1), maps)
    n = length(maps)
    firstmap = first(maps) ⊗ UniformScalingMap(true, prod(ns[2:end]))
    lastmap  = UniformScalingMap(true, prod(ns[1:end-1])) ⊗ last(maps)
    middlemaps = sum(enumerate(Base.front(Base.tail(maps)))) do (i, map)
        UniformScalingMap(true, prod(ns[1:i])) ⊗ map ⊗ UniformScalingMap(true, prod(ns[i+2:end]))
    end
    return firstmap + middlemaps + lastmap
end

struct KronSumPower{p}
    function KronSumPower(p::Integer)
        p > 1 || throw(ArgumentError(lazy"the Kronecker sum power is only defined for exponents larger than 1, got $p"))
        return new{p}()
    end
end

"""
    ⊕(k::Integer)

Construct a lazy representation of the `k`-th Kronecker sum power `A^⊕(k) = A ⊕ A ⊕ ... ⊕ A`,
where `A` can be a square `AbstractMatrix` or a `LinearMap`. This calls [`sumkronsum`](@ref)
on the `k`-tuple `(A, ..., A)` for `k ≥ 3`.

# Example
```jldoctest
julia> Matrix([1 0; 0 1]^⊕(2))
4×4 Matrix{Int64}:
 2  0  0  0
 0  2  0  0
 0  0  2  0
 0  0  0  2
"""
⊕(k::Integer) = KronSumPower(k)

⊕(a, b, c...) = kronsum(a, b, c...)

Base.:(^)(A::MapOrMatrix, ::KronSumPower{2}) =
    kronsum(convert(LinearMap, A), convert(LinearMap, A))
Base.:(^)(A::MapOrMatrix, ::KronSumPower{p}) where {p} =
    sumkronsum(ntuple(_ -> convert(LinearMap, A), Val(p))...)

Base.size(A::KroneckerSumMap) = map(*, size.(A.maps)...)

LinearAlgebra.issymmetric(A::KroneckerSumMap) = all(issymmetric, A.maps)
LinearAlgebra.ishermitian(A::KroneckerSumMap) = all(ishermitian, A.maps)
LinearAlgebra.isposdef(A::KroneckerSumMap) = all(isposdef, A.maps)

LinearAlgebra.adjoint(A::KroneckerSumMap) =
    KroneckerSumMap{eltype(A)}(map(adjoint, A.maps))
LinearAlgebra.transpose(A::KroneckerSumMap) =
    KroneckerSumMap{eltype(A)}(map(transpose, A.maps))

Base.:(==)(A::KroneckerSumMap, B::KroneckerSumMap) =
    (eltype(A) == eltype(B) && _equalmaps(A.maps, B.maps))

function _unsafe_mul!(y, L::KroneckerSumMap, x::AbstractVector)
    A, B = L.maps
    a = size(A, 1)
    b = size(B, 1)
    X = reshape(x, (b, a))
    Y = reshape(y, (b, a))
    # equals Y = X * transpose(A) for commuting numbers
    if eltype(A) <: RealOrComplex && eltype(X) <: RealOrComplex
        _unsafe_mul!(Y, X, transpose(A))
    else
        _unsafe_mul!(transpose(Y), A, transpose(X))
    end
    _unsafe_mul!(Y, B, X, true, true)
    return y
end

###############
# multiplication by a matrix from the left
###############

# The generic fallback works with X' and Y', whose columns are not contiguous in memory, so
# reshaping them would prevent the use of BLAS.
function _unsafe_mul!(Y::StridedMatrix, X::StridedMatrix, L::Union{KroneckerMap,KroneckerSumMap})
    _isreshapable(Y, X, L) ||
        return invoke(_unsafe_mul!, Tuple{Any,AbstractMatrix,LinearMap}, Y, X, L)
    return _leftkronmul!(Y, X, L, true, false)
end
function _unsafe_mul!(Y::StridedMatrix, X::StridedMatrix, L::Union{KroneckerMap,KroneckerSumMap}, α, β)
    _isreshapable(Y, X, L) ||
        return invoke(_unsafe_mul!, Tuple{Any,AbstractMatrix,LinearMap,Any,Any}, Y, X, L, α, β)
    return _leftkronmul!(Y, X, L, α, β)
end
_isreshapable(Y, X, L) = vec(Y) isa StridedVector && vec(X) isa StridedVector &&
    !any(A -> A isa Union{VectorMap,AdjOrTransVectorMap}, L.maps)

function _leftkronmul!(Y, X, L::KroneckerMap, α, β)
    require_one_based_indexing(Y, X)
    length(L.maps) == 1 && return _leftmul!(Y, X, first(L.maps), α, β)
    commutative = _iscommutative(X, L) && α isa RealOrComplex
    if size(X, 1) == 1 && commutative
        _unsafe_mul!(vec(Y), transpose(L), vec(X), α, β)
        return Y
    end
    A, B = _splitkron(L)
    (ma, na), (mb, nb), k = size(A), size(B), size(X, 1)
    # X is considered as an array of size (k, mb, ma), and Y as an array of size (k, nb, na)
    if A isa UniformScalingMap && commutative
        _leftmul_blocks!(Y, X, B, ma, α * A.λ, β)
    elseif B isa UniformScalingMap && commutative
        _leftmul!(_reshape(Y, (k * nb, na)), _reshape(X, (k * mb, ma)), A, α * B.λ, β)
    # minimize intermediate memory allocation, but keep the order if numbers may not commute
    elseif mb * na <= nb * ma || !commutative
        temp = similar(Y, (k * mb, na))
        _unsafe_mul!(temp, _reshape(X, (k * mb, ma)), A)
        _leftmul_blocks!(Y, _reshape(temp, (k, mb * na)), B, na, α, β)
    else
        temp = similar(Y, (k, nb * ma))
        _leftmul_blocks!(temp, X, B, ma, true, false)
        _leftmul!(_reshape(Y, (k * nb, na)), _reshape(temp, (k * nb, ma)), A, α, β)
    end
    return Y
end

_leftmul!(Y, X, A, α, β) =
    isone(α) && iszero(β) ? _unsafe_mul!(Y, X, A) : _unsafe_mul!(Y, X, A, α, β)
# multiply p consecutive blocks of columns of X by A
function _leftmul_blocks!(Y, X, A, p, α, β)
    m, n = size(A)
    for j in 1:p
        @views _leftmul!(Y[:, (j-1)*n+1:j*n], X[:, (j-1)*m+1:j*m], A, α, β)
    end
    return Y
end

function _leftkronmul!(Y, X, L::KroneckerSumMap, α, β)
    require_one_based_indexing(Y, X)
    if size(X, 1) == 1 && _iscommutative(X, L) && α isa RealOrComplex
        _unsafe_mul!(vec(Y), transpose(L), vec(X), α, β)
        return Y
    end
    A, B = L.maps
    ma, mb, k = size(A, 1), size(B, 1), size(X, 1)
    Xr, Yr = _reshape(X, (k * mb, ma)), _reshape(Y, (k * mb, ma))
    if MulStyle(A) === FiveArg()
        _leftmul_blocks!(Y, X, B, ma, α, β)
        _leftmul!(Yr, Xr, A, α, true)
    else # A can't add to the output without storage
        _leftmul!(Yr, Xr, A, α, β)
        _leftmul_blocks!(Y, X, B, ma, α, true)
    end
    return Y
end
