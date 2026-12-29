############################################################################################
# generic types and methods
############################################################################################

# To support plans for a map type, add methods for
# - `_plan(A, spec)`: allocate storage and return a `BufferedMap`,
# - `_buffered_mul!(y, A, buffers, x)`: multiply using this storage,
# and optionally for
# - `_adjoint_buffers(A, buffers)`: rearrange the storage for the adjoint and transpose,
# - `MulStyle` of the `BufferedMap` and `_buffered_mul!(y, A, buffers, x, α, β)`.
# See the section on custom maps in the documentation for details.

# linear map with storage for intermediate results of element type `S`, which are vectors
# (`N == 1`) or matrices with `ncols` columns (`N == 2`)
struct BufferedMap{T,S,N,M<:LinearMap{T},B<:NamedTuple} <: LinearMap{T}
    map::M
    buffers::B
    ncols::Int
end
BufferedMap{S,N}(A::LinearMap{T}, buffers, ncols) where {S,N,T} =
    BufferedMap{T,S,N,typeof(A),typeof(buffers)}(A, buffers, ncols)

# element type `S`, further sizes, and a prototype `x` of the arrays that are to be allocated
struct StorageSpec{S,X,N}
    x::X
    dims::NTuple{N,Int}
end
StorageSpec{S}(x::X, dims::NTuple{N,Int}) where {S,X,N} = StorageSpec{S,X,N}(x, dims)

_allocate(spec::StorageSpec{S}, n) where {S} = _similar(spec.x, S, n, spec.dims...)
_buffered(A::LinearMap, buffers, ::StorageSpec{S,<:Any,0}) where {S} =
    BufferedMap{S,1}(A, buffers, 1)
_buffered(A::LinearMap, buffers, spec::StorageSpec{S,<:Any,1}) where {S} =
    BufferedMap{S,2}(A, buffers, first(spec.dims))

"""
    LinearMaps.plan(A::LinearMap, x::AbstractVecOrMat)

Return a linear map that acts like `A`, but allocates the storage for intermediate results
only once, and reuses it whenever it is multiplied by arrays like `x`, i.e., of the same (or
a compatible) element type and at most as many columns. The values in `x` are not used. This
is useful if a linear map is applied repeatedly, for instance in iterative solvers,
preferably via `mul!`.

Plans are created recursively, i.e., also for the maps that `A` consists of. Linear maps that
don't require any storage, or don't support this, are returned unchanged.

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
    return _addresult(_plan(A, spec), spec)
end

# plan without storage for the result, which is not needed if A is part of another map
_plan(A::LinearMap, spec) = A

# storage for the result of either A or A' for adding to the output, unless this is supported
_addresult(A::LinearMap, spec) = A
function _addresult(A::BufferedMap{<:Any,S,N}, spec) where {S,N}
    MulStyle(A) === FiveArg() && return A
    n = maximum(size(A))
    result = N == 1 ? _similar(spec.x, S, n) : _allocate(spec, n)
    return BufferedMap{S,N}(A.map, merge(A.buffers, (; result)), A.ncols)
end

MulStyle(::BufferedMap) = ThreeArg()
Base.size(A::BufferedMap) = size(A.map)
Base.:(==)(A::BufferedMap, B::BufferedMap) = A.map == B.map
for f in (:issymmetric, :ishermitian, :isposdef)
    @eval LinearAlgebra.$f(A::BufferedMap) = $f(A.map)
end
for f in (:adjoint, :transpose)
    @eval LinearAlgebra.$f(A::BufferedMap{<:Any,S,N}) where {S,N} =
        BufferedMap{S,N}($f(A.map), _adjoint_buffers(A.map, A.buffers), A.ncols)
end
_adjoint_buffers(A, buffers) = buffers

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
        return _buffered_mul!(y, A.map, A.buffers, x)
    end
    @eval function _unsafe_mul!(y, A::$Map, x::$Arr, α, β)
        iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
        _check_plan(A, x)
        return _buffered_mul!(y, A.map, A.buffers, x, α, β)
    end
end
function _buffered_mul!(y, A, buffers, x, α, β)
    if iszero(β)
        _buffered_mul!(y, A, buffers, x)
        return isone(α) ? y : rmul!(y, α)
    end
    z = haskey(buffers, :result) ? _viewlike(buffers.result, y) : similar(y)
    _buffered_mul!(z, A, buffers, x)
    y .= y .* β .+ z .* α
    return y
end
# transpose(P') of maps whose adjoint is an AdjointMap, applied like without a plan
_buffered_mul!(y, Ac::ConjugateMap, buffers, x) =
    conj!(_buffered_mul!(y, Ac.lmap.lmap, buffers, conj(x)))

############################################################################################
# ScaledMap
############################################################################################

for f in (:_plan, :_addresult)
    @eval $f(A::ScaledMap{T}, spec) where {T} = ScaledMap{T}(A.λ, $f(A.lmap, spec))
end

############################################################################################
# CompositeMap
############################################################################################

# plan for matrix-vector multiplication, optionally with storage for the result
function _columnwise_plan(A::CompositeMap{T}, x, ::Val{add}) where {T,add}
    spec = StorageSpec{promote_type(T, eltype(x))}(x, ())
    P = _buffered(A, _workspaces(A, spec), spec)
    return add ? _addresult(P, spec) : P
end

function _workspaces(A::CompositeMap, spec)
    nsource, ndest = _workspace_rows(A.maps)
    return (; source = _allocate(spec, nsource), dest = _allocate(spec, ndest))
end
function _plan(A::CompositeMap{T}, spec) where {T}
    B = CompositeMap{T}(map(L -> _plan(L, spec), A.maps))
    return _buffered(B, _workspaces(B, spec), spec)
end
_buffered_mul!(y, A::CompositeMap, buffers, x) =
    __compositemul!(y, A.maps, x, buffers.source, buffers.dest)
# The intermediate results of A' have the same sizes as those of A, but in reverse order, so
# the same storage can be used, beginning with the one for the last intermediate result of A
_adjoint_buffers(A::CompositeMap, buffers) = isodd(length(A.maps)) ?
    merge(buffers, (; source = buffers.dest, dest = buffers.source)) : buffers

############################################################################################
# KroneckerMap and KroneckerSumMap
############################################################################################

const KroneckerProducts = Union{Tuple{KroneckerMap,Vararg{KroneckerMap}},AbstractVector{<:KroneckerMap}}
function _plan(L::CompositeMap{T,<:KroneckerProducts}, spec) where {T}
    _usemixedproduct(L) && return _plan(_mixedproduct(L), spec)
    return invoke(_plan, Tuple{CompositeMap,Any}, L, spec)
end

# Nested products of two maps, where the second one is the remaining product. The storage is
# the smaller one of the two possible intermediate results, which is the same for A and A'.
function _plan(L::KroneckerMap{T}, spec::StorageSpec{S}) where {T,S}
    # adjoints are of a different type for noncommuting numbers
    S <: RealOrComplex && length(L.maps) > 1 || return L
    A, B = _splitkron(L)
    (ma, na), (mb, nb) = size(A), size(B)
    k = prod(spec.dims)
    # B is applied to p * k columns, and transpose(A) to matrices with q rows
    if A isa UniformScalingMap || B isa UniformScalingMap
        p, q, n = ma, mb, 0
    elseif nb * ma == mb * na # different order for A and A'
        p, q, n = max(ma, na), max(mb, nb), nb * ma
    else
        p, q, n = nb * ma < mb * na ? (ma, nb, nb * ma) : (na, mb, mb * na)
    end
    P = KroneckerMap{T}((_plan(A, StorageSpec{S}(spec.x, (q,))), _plan(B, StorageSpec{S}(spec.x, (p * k,)))))
    storage = _similar(spec.x, S, n * k)
    return _buffered(P, (; storage), spec)
end
_plan(L::KroneckerMap{<:Any,<:Tuple{VectorMap,Union{VectorMap,AdjOrTransVectorMap}}}, spec::StorageSpec) = L
_buffered_mul!(y, L::KroneckerMap, buffers, x) = _kronmul!(y, L, x, buffers.storage)

# applied to matrices column by column, hence planned for vectors
function _plan(L::KroneckerSumMap{T}, spec::StorageSpec{S}) where {T,S}
    S <: RealOrComplex || return L
    A, B = L.maps
    a, b = size(A, 1), size(B, 1)
    P = KroneckerSumMap{T}((_plan(A, StorageSpec{S}(spec.x, (b,))), _plan(B, StorageSpec{S}(spec.x, (a,)))))
    vecspec = StorageSpec{S}(spec.x, ())
    storage = _similar(spec.x, S, MulStyle(P.maps[2]) === ThreeArg() ? b : 0, a)
    return _buffered(P, (; storage), vecspec)
end
function _buffered_mul!(y, L::KroneckerSumMap, buffers, x)
    A, B = L.maps
    X, Y = reshape(x, (size(B, 1), size(A, 1))), reshape(y, (size(B, 1), size(A, 1)))
    _unsafe_mul!(Y, X, transpose(A))
    muladd!(MulStyle(B), Y, B, X, true, buffers.storage)
    return y
end

############################################################################################
# KhatriRaoMap and FaceSplittingMap
############################################################################################

# applied to matrices column by column, hence planned for vectors
function _plan(K::Union{KhatriRaoMap,FaceSplittingMap}, spec::StorageSpec{S}) where {S}
    vecspec = StorageSpec{S}(spec.x, ())
    # sufficient for both K and K'
    return _buffered(K, (; storage = _allocate(vecspec, prod(size(first(K.maps))))), vecspec)
end
MulStyle(::BufferedMap{<:Any,<:Any,<:Any,<:Union{KhatriRaoMap,FaceSplittingMap}}) = FiveArg()
_buffered_mul!(y, K::Union{KhatriRaoMap,FaceSplittingMap}, buffers, x, α=true, β=false) =
    _khatrimul!(y, K, x, α, β, buffers.storage)
