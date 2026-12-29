struct BlockMap{T,
                As<:LinearMapTupleOrVector,
                Rs<:Tuple{Vararg{Int}}} <: LinearMap{T}
    maps::As
    rows::Rs
    rowranges::Vector{UnitRange{Int}}
    colranges::Vector{UnitRange{Int}}
    function BlockMap{T,As,Rs}(maps::As, rows::Rs) where
                {T, As<:LinearMapTupleOrVector, Rs<:Tuple{Vararg{Int}}}
        @assert length(maps) > 0 "BlockMap constructor needs at least one LinearMap"
        for TA in Base.Generator(eltype, maps)
            promote_type(T, TA) == T ||
                error("eltype $TA cannot be promoted to $T in BlockMap constructor")
        end
        rowranges, colranges = rowcolranges(maps, rows)
        return new{T, As, Rs}(maps, rows, rowranges, colranges)
    end
end

BlockMap{T}(maps::As, rows::Rs) where {T, As<:LinearMapTupleOrVector, Rs} =
    BlockMap{T, As, Rs}(maps, rows)
BlockMap(maps::As, rows::Rs) where {As<:LinearMapTupleOrVector, Rs} =
    BlockMap{promote_type(map(eltype, maps)...), As, Rs}(maps, rows)

MulStyle(A::BlockMap) = _mulstyle(A.maps)

function _getranges(maps, dim, inds=1:length(maps))
    ends = map(i -> size(maps[i], dim)::Int, inds)
    cumsum!(ends, ends)
    starts = vcat(1, 1 .+ @views ends[firstindex(ends):lastindex(ends)-1])
    return UnitRange.(starts, ends)
end

# """
#     rowcolranges(maps, rows)

# Determines the range of rows for each block row and the range of columns for each
# map in `maps`, according to its position in a virtual matrix representation of the
# block linear map obtained from `hvcat(rows, maps...)`.
# """
function rowcolranges(maps, rows)
    # find indices of the row-wise first maps
    firstmapinds = vcat(1, Base.front(rows)...)
    cumsum!(firstmapinds, firstmapinds)
    # compute rowranges from first dimension of the row-wise first maps
    rowranges = _getranges(maps, 1, firstmapinds)

    # compute ranges from second dimension as if all in one row
    temp = _getranges(maps, 2)
    # introduce "line breaks"
    colranges = map(1:length(maps)) do i
        # for each map find the index of the respective row-wise first map
        # something-trick just to assure the compiler that the index is an Int
        @inbounds firstmapind = firstmapinds[something(findlast(<=(i), firstmapinds), 1)]
        # shift ranges by the first col-index of the row-wise first map
        return @inbounds temp[i] .- first(temp[firstmapind]) .+ 1
    end
    return rowranges, colranges
end

Base.size(A::BlockMap) = (last(last(A.rowranges)), last(last(A.colranges)))

############
# hcat
############
"""
    hcat(As::Union{LinearMap,UniformScaling,AbstractVecOrMatOrQ}...)::BlockMap

Construct a (lazy) representation of the horizontal concatenation of the arguments.
All arguments are promoted to `LinearMap`s automatically.

# Examples
```jldoctest; setup=(using LinearMaps)
julia> CS = LinearMap{Int}(cumsum, 3)::LinearMaps.FunctionMap;

julia> L = [CS LinearMap(ones(Int, 3, 3))]::LinearMaps.BlockMap;

julia> L * ones(Int, 6)
3-element Vector{Int64}:
 4
 5
 6
```
"""
function Base.hcat(As::Union{LinearMap, UniformScaling, AbstractArray, AbstractQ}...)
    T = promote_type(map(eltype, As)...)
    nrows = _commonsize(As, 1)
    return BlockMap{T}(map(A -> promote_to_lmap(nrows, 1, A), As), (length(As),))
end

# size of the first non-UniformScaling
function _commonsize(As, dim)
    j = findfirst(A -> !isa(A, UniformScaling), As)
    # this should not happen, function should only be called with at least one LinearMap
    @assert !isnothing(j)
    return @inbounds size(As[j], dim)::Int
end

############
# vcat
############
"""
    vcat(As::Union{LinearMap,UniformScaling,AbstractVecOrMatOrQ}...)::BlockMap

Construct a (lazy) representation of the vertical concatenation of the arguments.
All arguments are promoted to `LinearMap`s automatically.

# Examples
```jldoctest; setup=(using LinearMaps)
julia> CS = LinearMap{Int}(cumsum, 3)::LinearMaps.FunctionMap;

julia> L = [CS; LinearMap(ones(Int, 3, 3))]::LinearMaps.BlockMap;

julia> L * ones(Int, 3)
6-element Vector{Int64}:
 1
 2
 3
 3
 3
 3
```
"""
function Base.vcat(As::Union{LinearMap, UniformScaling, AbstractArray, AbstractQ}...)
    T = promote_type(map(eltype, As)...)
    ncols = _commonsize(As, 2)
    return BlockMap{T}(map(A -> promote_to_lmap(ncols, 2, A), As), map(_ -> 1, As))
end

############
# hvcat
############
"""
    hvcat(rows::Tuple{Vararg{Int}}, As::Union{LinearMap,UniformScaling,AbstractVecOrMatOrQ}...)::BlockMap

Construct a (lazy) representation of the horizontal-vertical concatenation of the arguments.
The first argument specifies the number of arguments to concatenate in each block row.
All arguments are promoted to `LinearMap`s automatically.

# Examples
```jldoctest; setup=(using LinearMaps)
julia> CS = LinearMap{Int}(cumsum, 3)::LinearMaps.FunctionMap;

julia> L = [CS CS; CS CS]::LinearMaps.BlockMap;

julia> L.rows
(2, 2)

julia> L * ones(Int, 6)
6-element Vector{Int64}:
 2
 4
 6
 2
 4
 6
```
"""
function Base.hvcat(rows::Tuple{Vararg{Int}}, As::Union{LinearMap, UniformScaling, AbstractArray, AbstractQ}...)
    nr = length(rows)
    T = promote_type(map(eltype, As)...)
    sum(rows) == length(As) ||
        throw(ArgumentError("mismatch between row sizes and number of arguments"))
    n = fill(-1, length(As))
    j = 0
    for i in eachindex(rows) # infer UniformScaling sizes from row counts, if possible:
        ni = -1 # number of rows in this block-row, -1 indicates unknown
        for k in 1:rows[i]
            if !isa(As[j+k], UniformScaling)
                na = size(As[j+k], 1)::Int
                ni >= 0 && ni != na &&
                    throw(DimensionMismatch("mismatch in number of rows"))
                ni = na
            end
        end
        if ni >= 0
            n[j .+ (1:rows[i])] .= ni
        end
        j += rows[i]
    end
    # check for consistent total column number
    nc = -1
    j = 0
    for i in eachindex(rows)
        nci = 0
        rows[i] > 0 && n[j+1] == -1 && (j += rows[i]; continue)
        for k in 1:rows[i]
            nci += isa(As[j+k], UniformScaling) ? n[j+k] : size(As[j+k], 2)::Int
        end
        nc >= 0 && nc != nci && throw(DimensionMismatch("mismatch in number of columns"))
        nc = nci
        j += rows[i]
    end
    nc == -1 && throw(ArgumentError("sizes of UniformScalings could not be inferred"))
    j = 0
    for i in eachindex(rows)
        if rows[i] > 0 && n[j+1] == -1 # this row consists entirely of UniformScalings
            nci, r = divrem(nc, rows[i])
            r != 0 && throw(DimensionMismatch("indivisible UniformScaling sizes"))
            for k in 1:rows[i]
                n[j+k] = nci
            end
        end
        j += rows[i]
    end

    ns = ntuple(k -> n[k], Val(length(As)))
    return BlockMap{T}(map((nk, A) -> promote_to_lmap(nk, 1, A), ns, As), rows)
end

function check_dim(A, dim, n)
    n == size(A, dim) || throw(DimensionMismatch("Expected $n, got $(size(A, dim))"))
    return nothing
end

promote_to_lmap(n::Int, dim, J::UniformScaling) = UniformScalingMap(J.λ, n)
promote_to_lmap(n::Int, dim, A::MapOrVecOrMat) = (check_dim(A, dim, n); convert(LinearMap, A))

############
# basic methods
############

function isblocksquare(A::BlockMap)
    rows = A.rows
    N = length(rows)
    return all(==(N), rows)
end

# the following rules are sufficient but not necessary
LinearAlgebra.issymmetric(A::BlockMap) = _isblocksymmetric(issymmetric, transpose, A)
LinearAlgebra.ishermitian(A::BlockMap) = _isblocksymmetric(ishermitian, adjoint, A)
function _isblocksymmetric(isprop, transform, A::BlockMap)
    isblocksquare(A) || return false
    N = length(A.rows)
    block(i, j) = A.maps[(i-1)*N + j] # blocks are stored row-wise
    return all(1:N) do i
        isprop(block(i, i))::Bool &&
            all(j -> (block(i, j) == transform(block(j, i)))::Bool, i+1:N)
    end
end

############
# comparison of BlockMap objects, sufficient but not necessary
############

Base.:(==)(A::BlockMap, B::BlockMap) =
    (eltype(A) == eltype(B) && _equalmaps(A.maps, B.maps) && A.rows == B.rows)

############
# multiplication helper functions
############

function _blockmul!(y, A, x::Number, α, β)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    maps, yinds, xinds = A.maps, A.rowranges, A.colranges
    mapind = 0
    for (row, yi) in zip(A.rows, yinds), _ in 1:row
        mapind += 1
        _tilemul!(view(y, yi, xinds[mapind]), maps[mapind], x, α, β)
    end
    return y
end
function _blockmul!(y, A, x, α, β)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    # provide one global intermediate storage array if necessary
    needs_storage = MulStyle(A) === ThreeArg() && (!iszero(β) || any(>(1), A.rows))
    return needs_storage ?
        __blockmul!(y, A, x, α, β, similar(y)) :
        __blockmul!(y, A, x, α, β, nothing)
end
function __blockmul!(y, A, x, α, β, z)
    maps, yinds, xinds = A.maps, A.rowranges, A.colranges
    mapind = 0
    for (row, yi) in zip(A.rows, yinds)
        yrow = selectdim(y, 1, yi)
        zrow = isnothing(z) ? nothing : selectdim(z, 1, yi)
        for k in 1:row
            mapind += 1
            xrow = selectdim(x, 1, xinds[mapind])
            _tilemul!(yrow, maps[mapind], xrow, α, k == 1 ? β : true, zrow)
        end
    end
    return y
end
# 3-arg multiplication may need less intermediate storage
_tilemul!(y, A, x::Number, α, β) =
    iszero(β) ? _unsafe_mul!(y, A, x * α) : _unsafe_mul!(y, A, x, α, β)
function _tilemul!(y, A, x, α, β, z)
    if MulStyle(A) === ThreeArg() && !iszero(β)
        isone(β) || rmul!(y, β)
        return muladd!(ThreeArg(), y, A, x, α, z)
    else
        return _unsafe_mul!(y, A, x, α, β)
    end
end

# block rows of A are block columns of A'
function _transblockmul!(y, A, x::Number, α, β, transform)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    maps, xinds, yinds = A.maps, A.rowranges, A.colranges
    mapind = 0
    for (row, xi) in zip(A.rows, xinds), _ in 1:row
        mapind += 1
        _tilemul!(view(y, yinds[mapind], xi), transform(maps[mapind]), x, α, β)
    end
    return y
end
function _transblockmul!(y, A, x, α, β, transform)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    needs_storage = MulStyle(A) === ThreeArg() && (!iszero(β) || length(A.rows) > 1)
    return needs_storage ?
        __transblockmul!(y, A, x, α, β, transform, similar(y)) :
        __transblockmul!(y, A, x, α, β, transform, nothing)
end
function __transblockmul!(y, A, x, α, β, transform, z)
    maps, xinds, yinds = A.maps, A.rowranges, A.colranges
    mapind = 0
    for (i, row) in enumerate(A.rows)
        xrow = selectdim(x, 1, xinds[i])
        for _ in 1:row
            mapind += 1
            yrow = selectdim(y, 1, yinds[mapind])
            zrow = isnothing(z) ? nothing : selectdim(z, 1, yinds[mapind])
            # the first block row of A fills all of y, subsequent ones are added
            _tilemul!(yrow, transform(maps[mapind]), xrow, α, i == 1 ? β : true, zrow)
        end
    end
    return y
end

############
# multiplication with vectors & matrices
############

for In in (AbstractVector, AbstractMatrix, Number)
    @eval function _unsafe_mul!(y, A::BlockMap, x::$In, α=true, β=false)
        require_one_based_indexing(y, x)
        return _blockmul!(y, A, x, α, β)
    end
    for (MT, transform) in ((:TransposeMap, :transpose), (:AdjointMap, :adjoint))
        @eval function _unsafe_mul!(y, wrapA::$MT{<:Any, <:BlockMap}, x::$In, α=true, β=false)
            require_one_based_indexing(y, x)
            return _transblockmul!(y, wrapA.lmap, x, α, β, $transform)
        end
    end
end

############
# BlockDiagonalMap
############
struct BlockDiagonalMap{T, As<:LinearMapTupleOrVector} <: LinearMap{T}
    maps::As
    rowranges::Vector{UnitRange{Int}}
    colranges::Vector{UnitRange{Int}}
    function BlockDiagonalMap{T, As}(maps::As) where {T, As<:LinearMapTupleOrVector}
        @assert length(maps) > 0 "BlockDiagonalMap constructor needs at least one LinearMap"
        for TA in Base.Generator(eltype, maps)
            promote_type(T, TA) == T ||
                error("eltype $TA cannot be promoted to $T in BlockDiagonalMap constructor")
        end
        rowranges = _getranges(maps, 1)
        colranges = _getranges(maps, 2)
        return new{T, As}(maps, rowranges, colranges)
    end
end

BlockDiagonalMap{T}(maps::As) where {T, As<:LinearMapTupleOrVector} =
    BlockDiagonalMap{T,As}(maps)
BlockDiagonalMap(maps::LinearMap...) =
    BlockDiagonalMap{promote_type(map(eltype, maps)...)}(maps)

# since the below methods are more specific than the Base method,
# they would redefine Base/SparseArrays behavior
for k in 1:8 # is 8 sufficient?
    Is = ntuple(n->:($(Symbol(:A, n))::AbstractVecOrMatOrQ), Val(k-1))
    # yields (:A1, :A2, :A3, ..., :A(k-1))
    L = :($(Symbol(:A, k))::LinearMap)
    # yields :Ak
    mapargs = ntuple(n ->:($(Symbol(:A, n))), Val(k-1))
    # yields (:LinearMap(A1), :LinearMap(A2), ..., :LinearMap(A(k-1)))

    @eval function Base.cat($(Is...), $L, As::MapOrVecOrMat...; dims::Dims{2})
        if dims == (1,2)
            return BlockDiagonalMap(convert_to_lmaps($(mapargs...))...,
                                    $(Symbol(:A, k)),
                                    convert_to_lmaps(As...)...)
        else
            throw(ArgumentError("dims keyword in cat of LinearMaps must be (1,2)"))
        end
    end
end

"""
    cat(As::Union{LinearMap,AbstractVecOrMatOrQ}...; dims=(1,2))::BlockDiagonalMap

Construct a (lazy) representation of the diagonal concatenation of the arguments.
To avoid fallback to the generic `Base.cat`, there must be a `LinearMap`
object among the first 8 arguments.
"""
Base.cat

Base.size(A::BlockDiagonalMap) = (last(last(A.rowranges)), last(last(A.colranges)))

MulStyle(A::BlockDiagonalMap) = _mulstyle(A.maps)

LinearAlgebra.issymmetric(A::BlockDiagonalMap) = all(issymmetric, A.maps)
LinearAlgebra.ishermitian(A::BlockDiagonalMap) = all(ishermitian, A.maps)

LinearAlgebra.adjoint(A::BlockDiagonalMap{T}) where {T} =
    BlockDiagonalMap{T}(map(adjoint, A.maps))
LinearAlgebra.transpose(A::BlockDiagonalMap{T}) where {T} =
    BlockDiagonalMap{T}(map(transpose, A.maps))

Base.:(==)(A::BlockDiagonalMap, B::BlockDiagonalMap) =
    (eltype(A) == eltype(B) && _equalmaps(A.maps, B.maps))

for In in (AbstractVector, AbstractMatrix, Number)
    @eval function _unsafe_mul!(y, A::BlockDiagonalMap, x::$In, α=true, β=false)
        require_one_based_indexing(y, x)
        return _blockscaling!(y, A, x, α, β)
    end
end

# TODO: think about multi-threading here
function _blockscaling!(y, A, x::Number, α, β)
    LinearAlgebra._rmul_or_fill!(y, β) # includes off-diagonal blocks
    for (yind, map, xind) in zip(A.rowranges, A.maps, A.colranges)
        _unsafe_mul!(view(y, yind, xind), map, x, α, !iszero(β))
    end
    return y
end
function _blockscaling!(y, A, x, α, β)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    return MulStyle(A) === ThreeArg() && !iszero(β) ?
        __blockscaling!(y, A, x, α, β, similar(y)) :
        __blockscaling!(y, A, x, α, β, nothing)
end
function __blockscaling!(y, A, x, α, β, z)
    for (yind, map, xind) in zip(A.rowranges, A.maps, A.colranges)
        zi = isnothing(z) ? nothing : selectdim(z, 1, yind)
        _tilemul!(selectdim(y, 1, yind), map, selectdim(x, 1, xind), α, β, zi)
    end
    return y
end

############
# plans, with storage for the action of one block, unless all blocks can add to the output
############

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
