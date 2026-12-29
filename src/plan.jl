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
# BlockMap and BlockDiagonalMap
############################################################################################

# plan with storage for the action of one block, unless all blocks can add to the output
const BufferedBlockMap = BufferedMap{<:Any,<:Any,<:Any,<:Union{BlockMap,TransposeMap{<:Any,<:BlockMap},AdjointMap{<:Any,<:BlockMap}}}
const BufferedBlockDiagonalMap = BufferedMap{<:Any,<:Any,<:Any,<:BlockDiagonalMap}
MulStyle(::Union{BufferedBlockMap,BufferedBlockDiagonalMap}) = FiveArg()

_plan(A::BlockMap{T}, spec) where {T} =
    _plan_blocks(BlockMap{T}(map(L -> _plan(L, spec), A.maps), A.rows), spec)
_plan(A::BlockDiagonalMap{T}, spec) where {T} =
    _plan_blocks(BlockDiagonalMap{T}(map(L -> _plan(L, spec), A.maps)), spec)
_plan(A::TransposeMap{<:Any,<:BlockMap}, spec) = transpose(_plan(A.lmap, spec))
_plan(A::AdjointMap{<:Any,<:BlockMap}, spec) = adjoint(_plan(A.lmap, spec))
_plan_blocks(A, spec) = MulStyle(A) === ThreeArg() ?
    _buffered(A, (; block = _allocate(spec, maximum(size(A)))), spec) : A

_buffered_mul!(y, A::BlockMap, buffers, x, α=true, β=false) =
    __blockmul!(y, A, x, α, β, _viewlike(buffers.block, y))
_buffered_mul!(y, A::TransposeMap{<:Any,<:BlockMap}, buffers, x, α=true, β=false) =
    __transblockmul!(y, A.lmap, x, α, β, transpose, _viewlike(buffers.block, y))
_buffered_mul!(y, A::AdjointMap{<:Any,<:BlockMap}, buffers, x, α=true, β=false) =
    __transblockmul!(y, A.lmap, x, α, β, adjoint, _viewlike(buffers.block, y))
_buffered_mul!(y, A::BlockDiagonalMap, buffers, x, α=true, β=false) =
    __blockscaling!(y, A, x, α, β, _viewlike(buffers.block, y))

_unsafe_mul!(Y, A::Union{BufferedBlockMap,BufferedBlockDiagonalMap}, s::Number) =
    _unsafe_mul!(Y, A.map, s)
_unsafe_mul!(Y, A::Union{BufferedBlockMap,BufferedBlockDiagonalMap}, s::Number, α, β) =
    _unsafe_mul!(Y, A.map, s, α, β)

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
