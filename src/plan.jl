############################################################################################
# generic types and methods
############################################################################################

# linear map with storage for intermediate results of element type `S`, for multiplication by
# vectors (`N == 1`) or matrices with up to `ncols` columns (`N == 2`)
struct BufferedMap{T,S,N,M<:LinearMap{T},B<:NamedTuple} <: LinearMap{T}
    map::M
    buffers::B
    ncols::Int
end
BufferedMap{S,N}(A::LinearMap{T}, buffers, ncols) where {S,N,T} =
    BufferedMap{T,S,N,typeof(A),typeof(buffers)}(A, buffers, ncols)

# prototype `x` and element type `S` of the arrays that are to be allocated, and number of
# columns (`dims`), if the plan is made for matrices
struct StorageSpec{S,X,N}
    x::X
    dims::NTuple{N,Int}
end
StorageSpec{S}(x::X, dims::NTuple{N,Int}) where {S,X,N} = StorageSpec{S,X,N}(x, dims)

"""
    LinearMaps.MatrixSpec

Type of the `spec` in [`LinearMaps.allocate_buffers`](@ref) if a plan is made for matrices.
"""
const MatrixSpec{S,X} = StorageSpec{S,X,1}

"""
    LinearMaps.vector_spec(spec)

Return the `spec` for planning the multiplication by single columns.
"""
vector_spec(spec::StorageSpec{S}) where {S} = StorageSpec{S}(spec.x, ())

# matrix, of which only as many columns as needed are passed to `buffered_mul!`
struct MatrixBuffer{A<:AbstractMatrix}
    data::A
end
@inline _columns(z, x) = z
@inline _columns(z::MatrixBuffer, ::AbstractVector) = view(z.data, :, 1)
@inline _columns(z::MatrixBuffer, x::AbstractMatrix) = view(z.data, :, axes(x, 2))

"""
    LinearMaps.allocate(spec, n)

Allocate storage with `n` rows according to the `spec` that is passed to
[`LinearMaps.allocate_buffers`](@ref). [`LinearMaps.buffered_mul!`](@ref) receives it as a
vector if it is applied to a vector, and as a matrix with as many columns as `x` if it is
applied to a matrix `x`.
"""
allocate(spec::StorageSpec{S,<:Any,0}, n) where {S} = _similar(spec.x, S, n)
allocate(spec::MatrixSpec{S}, n) where {S} = MatrixBuffer(_similar(spec.x, S, n, spec.dims...))

"""
    LinearMaps.plan(A::LinearMap, x::AbstractVecOrMat)

Return a linear map that acts like `A`, but allocates the storage for intermediate results
only once, and reuses it whenever it is multiplied by arrays like `x`, i.e., of the same (or
a compatible) element type and at most as many columns. The values in `x` are not used. This
is useful if a linear map is applied repeatedly, for instance in iterative solvers,
preferably via `mul!`.

Plans are created recursively, i.e., also for the maps that `A` consists of. Linear maps that
don't require any storage are returned unchanged. The storage is of the same array type as
`similar(x)`, or an `Array` if that is not dense. See the documentation on custom maps for how
to support plans for other types of linear maps.

If `x` is a matrix, the plan can also be multiplied by vectors. If `x` is a vector, the plan
is applied to matrices column by column.

!!! warning
    The storage is shared between a plan and its `adjoint` and `transpose`. Therefore, these
    must not be used by several tasks at the same time.

# Examples
```jldoctest; setup=(using LinearAlgebra, LinearMaps)
julia> A = LinearMap(cumsum!, 3; ismutating=true) * LinearMap([1 2; 3 4; 5 6]);

julia> x = [1.0, 1.0];

julia> P = LinearMaps.plan(A, x);

julia> mul!(zeros(3), P, x)
3-element Vector{Float64}:
  3.0
 10.0
 21.0
```
"""
function plan(A::LinearMap, x::AbstractVecOrMat)
    S = promote_type(eltype(A), eltype(x))
    spec = StorageSpec{S}(x, Base.tail(size(x)))
    return _addresult(plan(A, spec), spec)
end

# plan without storage for the result, which is not needed if A is part of another map
function plan(A::LinearMap, spec::StorageSpec)
    B = plan_parts(A, spec)
    return _buffered(B, allocate_buffers(B, spec), spec)
end
plan(A::TransposeMap, spec::StorageSpec) = transpose(plan(A.lmap, spec))
plan(A::AdjointMap, spec::StorageSpec) = adjoint(plan(A.lmap, spec))

_buffered(A::LinearMap, ::NamedTuple{()}, ::StorageSpec) = A
_buffered(A::LinearMap, buffers, spec::StorageSpec{S,<:Any,N}) where {S,N} =
    BufferedMap{S,N+1}(A, buffers, prod(spec.dims))

"""
    LinearMaps.plan_parts(A::LinearMap, spec)

Return a map like `A`, in which every linear map `L` that `A` consists of is replaced by
`LinearMaps.plan(L, spec)`. By default, this returns `A` itself.
"""
plan_parts(A::LinearMap, spec) = A

"""
    LinearMaps.allocate_buffers(A::LinearMap, spec)

Return a `NamedTuple` with the storage that is needed for the multiplication by `A` and its
adjoint, typically allocated by [`LinearMaps.allocate(spec, n)`](@ref LinearMaps.allocate).
By default, this is empty. The name `result` is reserved.
"""
allocate_buffers(A::LinearMap, spec) = (;)

"""
    LinearMaps.adjoint_buffers(A::LinearMap, buffers)

Return a `NamedTuple` with the `buffers` of `A` rearranged for the multiplication by the
adjoint or transpose of `A`. By default, these are the same `buffers`.
"""
adjoint_buffers(A::LinearMap, buffers) = buffers

"""
    LinearMaps.buffered_mul!(y, A::LinearMap, buffers, x)
    LinearMaps.buffered_mul!(y, A::LinearMap, buffers, x, α, β)

Compute `A * x` or `A * x * α + y * β`, resp., store the result in `y`, and use the `buffers`
for intermediate results. The second method is used only if `LinearMaps.MulStyle(A, buffers)`
is `LinearMaps.FiveArg()`.
"""
function buffered_mul! end

# by default, plans can't add to the output without storage for the result
MulStyle(A::LinearMap, buffers::NamedTuple) = ThreeArg()
MulStyle(A::Union{TransposeMap,AdjointMap}, buffers::NamedTuple) = MulStyle(A.lmap, buffers)
MulStyle(A::ConjugateMap, buffers::NamedTuple) = ThreeArg()
# storage for the result is sufficient for adding to the output
MulStyle(A::BufferedMap) =
    haskey(A.buffers, :result) ? FiveArg() : MulStyle(A.map, A.buffers)

# storage for the result of either A or A' for adding to the output, unless this is supported
_addresult(A::LinearMap, spec) =
    MulStyle(A) === ThreeArg() ? _buffered(A, (; result = allocate(spec, maximum(size(A)))), spec) : A
function _addresult(A::BufferedMap{<:Any,S,N}, spec) where {S,N}
    MulStyle(A) === ThreeArg() || return A
    result = allocate(N == 1 ? vector_spec(spec) : spec, maximum(size(A)))
    return BufferedMap{S,N}(A.map, merge(A.buffers, (; result)), A.ncols)
end

Base.size(A::BufferedMap) = size(A.map)
Base.:(==)(A::BufferedMap, B::BufferedMap) = A.map == B.map
for f in (:issymmetric, :ishermitian, :isposdef)
    @eval LinearAlgebra.$f(A::BufferedMap) = $f(A.map)
end
for f in (:adjoint, :transpose)
    @eval LinearAlgebra.$f(A::BufferedMap{<:Any,S,N}) where {S,N} =
        BufferedMap{S,N}($f(A.map), merge(A.buffers, adjoint_buffers(A.map, A.buffers)), A.ncols)
end

function _check_plan(A::BufferedMap{<:Any,S,N}, x) where {S,N}
    promote_type(S, eltype(x)) == S ||
        throw(ArgumentError(lazy"plan for element type $S can't be applied to array with element type $(eltype(x))"))
    N == 1 || size(x, 2) <= A.ncols ||
        throw(DimensionMismatch(lazy"plan for $(A.ncols) columns can't be applied to array with $(size(x, 2)) columns"))
    return nothing
end

# part of a storage array that has the same size as y
_viewlike(z, y) = size(z) == size(y) ? z : view(z, axes(y)...)

for (Map, Arr) in ((:BufferedMap, AbstractVector), (:(BufferedMap{<:Any,<:Any,2}), AbstractMatrix))
    @eval function _unsafe_mul!(y, A::$Map, x::$Arr)
        _check_plan(A, x)
        _buffered_mul!(y, A.map, map(z -> _columns(z, x), A.buffers), x)
        return y
    end
    @eval function _unsafe_mul!(y, A::$Map, x::$Arr, α, β)
        iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
        _check_plan(A, x)
        buffers = map(z -> _columns(z, x), A.buffers)
        if !haskey(buffers, :result) && MulStyle(A) === FiveArg()
            buffered_mul!(y, A.map, buffers, x, α, β)
        elseif iszero(β)
            _buffered_mul!(y, A.map, buffers, x)
            isone(α) || rmul!(y, α)
        else
            z = haskey(buffers, :result) ? _viewlike(buffers.result, y) : similar(y)
            _buffered_mul!(z, A.map, buffers, x)
            y .= y .* β .+ z .* α
        end
        return y
    end
end
# maps without storage for intermediate results are applied like without a plan
@inline _buffered_mul!(y, A, ::NamedTuple{(:result,)}, x) = _unsafe_mul!(y, A, x)
@inline _buffered_mul!(y, A, buffers, x) = buffered_mul!(y, A, buffers, x)
# transpose(P') of maps whose adjoint is an AdjointMap
function buffered_mul!(y, Ac::ConjugateMap, buffers, x)
    buffered_mul!(y, Ac.lmap.lmap, buffers, conj(x))
    return conj!(y)
end

############################################################################################
# ScaledMap
############################################################################################

plan_parts(A::ScaledMap{T}, spec) where {T} = ScaledMap{T}(A.λ, plan(A.lmap, spec))
_addresult(A::ScaledMap{T}, spec) where {T} = ScaledMap{T}(A.λ, _addresult(A.lmap, spec))

############################################################################################
# CompositeMap
############################################################################################

plan_parts(A::CompositeMap{T}, spec) where {T} =
    CompositeMap{T}(map(L -> plan(L, spec), A.maps))
function allocate_buffers(A::CompositeMap, spec)
    nsource, ndest = _workspace_rows(A.maps)
    return (; source = allocate(spec, nsource), dest = allocate(spec, ndest))
end
buffered_mul!(y, A::CompositeMap, buffers, x) =
    __compositemul!(y, A.maps, x, buffers.source, buffers.dest)
# The intermediate results of A' have the same sizes as those of A, but in reverse order, so
# the same storage can be used, beginning with the one for the last intermediate result of A
adjoint_buffers(A::CompositeMap, buffers) = isodd(length(A.maps)) ?
    (; source = buffers.dest, dest = buffers.source) : buffers

# plan for matrix-vector multiplication, optionally with storage for the result
function _columnwise_plan(A::CompositeMap{T}, x, ::Val{add}) where {T,add}
    spec = StorageSpec{promote_type(T, eltype(x))}(x, ())
    P = _buffered(A, allocate_buffers(A, spec), spec)
    return add ? _addresult(P, spec) : P
end

############################################################################################
# KroneckerMap and KroneckerSumMap
############################################################################################

const KroneckerProducts = Union{Tuple{KroneckerMap,Vararg{KroneckerMap}},AbstractVector{<:KroneckerMap}}
plan(L::CompositeMap{<:Any,<:KroneckerProducts}, spec::StorageSpec) = _usemixedproduct(L) ?
    plan(_mixedproduct(L), spec) : invoke(plan, Tuple{LinearMap,StorageSpec}, L, spec)

# adjoints are of a different type for noncommuting numbers, and outer products of vectors
# don't need storage
_needsplan(L::KroneckerMap, ::StorageSpec{S}) where {S} = S <: RealOrComplex && length(L.maps) > 1
_needsplan(::KroneckerMap{<:Any,<:Tuple{VectorMap,Union{VectorMap,AdjOrTransVectorMap}}}, ::StorageSpec) = false

# Nested products A ⊗ B of two maps, where the second one is the remaining product. B is
# applied to p * k columns, and transpose(A) to matrices with q rows. The storage for n * k
# numbers is the smaller one of the two possible intermediate results, which is the same for
# the adjoint.
function _kronsizes(A, B)
    (ma, na), (mb, nb) = size(A), size(B)
    if A isa UniformScalingMap || B isa UniformScalingMap
        return ma, mb, 0
    elseif nb * ma == mb * na # different order for the adjoint
        return max(ma, na), max(mb, nb), nb * ma
    else
        return nb * ma < mb * na ? (ma, nb, nb * ma) : (na, mb, mb * na)
    end
end
function plan_parts(L::KroneckerMap{T}, spec::StorageSpec{S}) where {T,S}
    _needsplan(L, spec) || return L
    A, B = _splitkron(L)
    p, q, _ = _kronsizes(A, B)
    k = prod(spec.dims)
    return KroneckerMap{T}((plan(A, StorageSpec{S}(spec.x, (q,))), plan(B, StorageSpec{S}(spec.x, (p * k,)))))
end
function allocate_buffers(L::KroneckerMap, spec)
    _needsplan(L, spec) || return (;)
    n = last(_kronsizes(L.maps...))
    return (; storage = allocate(vector_spec(spec), n * prod(spec.dims)))
end
buffered_mul!(y, L::KroneckerMap, buffers, x) = _kronmul!(y, L, x, buffers.storage)

# applied to matrices column by column
plan(L::KroneckerSumMap, spec::MatrixSpec) = plan(L, vector_spec(spec))
function plan_parts(L::KroneckerSumMap{T}, spec::StorageSpec{S}) where {T,S}
    S <: RealOrComplex || return L
    A, B = L.maps
    return KroneckerSumMap{T}((plan(A, StorageSpec{S}(spec.x, (size(B, 1),))), plan(B, StorageSpec{S}(spec.x, (size(A, 1),)))))
end
function allocate_buffers(L::KroneckerSumMap, spec::StorageSpec{S}) where {S}
    S <: RealOrComplex || return (;)
    A, B = L.maps
    return (; storage = _similar(spec.x, S, MulStyle(B) === ThreeArg() ? size(B, 1) : 0, size(A, 1)))
end
function buffered_mul!(y, L::KroneckerSumMap, buffers, x)
    A, B = L.maps
    X, Y = reshape(x, (size(B, 1), size(A, 1))), reshape(y, (size(B, 1), size(A, 1)))
    _unsafe_mul!(Y, X, transpose(A))
    muladd!(MulStyle(B), Y, B, X, true, buffers.storage)
    return y
end

############################################################################################
# KhatriRaoMap and FaceSplittingMap
############################################################################################

# applied to matrices column by column
plan(K::Union{KhatriRaoMap,FaceSplittingMap}, spec::MatrixSpec) = plan(K, vector_spec(spec))
# sufficient for both K and K'
allocate_buffers(K::Union{KhatriRaoMap,FaceSplittingMap}, spec) =
    (; storage = allocate(spec, prod(size(first(K.maps)))))
MulStyle(::Union{KhatriRaoMap,FaceSplittingMap}, ::NamedTuple) = FiveArg()
buffered_mul!(y, K::Union{KhatriRaoMap,FaceSplittingMap}, buffers, x, α=true, β=false) =
    _khatrimul!(y, K, x, α, β, buffers.storage)
