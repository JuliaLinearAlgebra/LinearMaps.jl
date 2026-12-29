struct LinearCombination{T, As<:LinearMapTupleOrVector} <: LinearMap{T}
    maps::As
    function LinearCombination{T, As}(maps::As) where {T, As<:LinearMapTupleOrVector}
        N = length(maps)
        @assert N > 0 "LinearCombination constructor needs at least one LinearMap"
        ax = axes(maps[1])
        for n in eachindex(maps)
            A = maps[n]
            axes(A) == ax || throw(DimensionMismatch("LinearCombination"))
            @assert promote_type(T, eltype(A)) == T  "eltype $(eltype(A)) cannot be promoted to $T in LinearCombination constructor"
        end
        new{T, As}(maps)
    end
end

LinearCombination{T}(maps::As) where {T, As} = LinearCombination{T, As}(maps)

# this method avoids the afoldl-mechanism even for LinearMapTuple
Base.mapreduce(::typeof(identity), ::typeof(Base.add_sum), maps::NonEmptyLinearMapTupleOrVector) =
    LinearCombination{promote_type(map(eltype, maps)...)}(maps isa Tuple ? maps : copy(maps))
# this method is required for type stability in the mixed-map-equal-eltype case
Base.mapreduce(::typeof(identity), ::typeof(Base.add_sum), maps::AbstractVector{<:LinearMap{T}}) where {T} =
    LinearCombination{T}(copy(maps))

MulStyle(A::LinearCombination) = _mulstyle(A.maps)

# basic methods
Base.size(A::LinearCombination) = size(A.maps[1])
Base.axes(A::LinearCombination) = axes(A.maps[1])
# following conditions are sufficient but not necessary
LinearAlgebra.issymmetric(A::LinearCombination) = all(issymmetric, A.maps)
LinearAlgebra.ishermitian(A::LinearCombination) = all(ishermitian, A.maps)
LinearAlgebra.isposdef(A::LinearCombination) = all(isposdef, A.maps)

# adding linear maps
"""
    +(A::LinearMap, B::LinearMap)::LinearCombination

Construct a (lazy) representation of the sum/linear combination of the two operators.
Sums of `LinearMap`/`LinearCombination` objects and
`LinearMap`/`LinearCombination` objects are reduced to a single `LinearCombination`.
In sums of `LinearMap`s and `AbstractMatrix`/`UniformScaling` objects, the latter
get promoted to `LinearMap`s automatically.

# Examples
```jldoctest; setup=(using LinearAlgebra, LinearMaps)
julia> CS = LinearMap{Int}(cumsum, 3)::LinearMaps.FunctionMap;

julia> LinearMap(ones(Int, 3, 3)) + CS + I + rand(3, 3);
```
"""
function Base.:(+)(A₁::LinearMap, A₂::LinearMap)
    size(A₁) == size(A₂) || throw(DimensionMismatch("+"))
    T = promote_type(eltype(A₁), eltype(A₂))
    return LinearCombination{T}(_combine(A₁, A₂))
end
function Base.:(+)(A₁::LinearMap, A₂::LinearCombination)
    size(A₁) == size(A₂) || throw(DimensionMismatch("+"))
    T = promote_type(eltype(A₁), eltype(A₂))
    return LinearCombination{T}(_combine(A₁, A₂.maps))
end
Base.:(+)(A₁::LinearCombination, A₂::LinearMap) = +(A₂, A₁)
function Base.:(+)(A₁::LinearCombination, A₂::LinearCombination)
    size(A₁) == size(A₂) || throw(DimensionMismatch("+"))
    T = promote_type(eltype(A₁), eltype(A₂))
    return LinearCombination{T}(_combine(A₁.maps, A₂.maps))
end
Base.:(-)(A₁::LinearMap, A₂::LinearMap) = +(A₁, -A₂)

# comparison of LinearCombination objects, sufficient but not necessary
Base.:(==)(A::LinearCombination, B::LinearCombination) =
    (eltype(A) == eltype(B) && _equalmaps(A.maps, B.maps))

# special transposition behavior
LinearAlgebra.transpose(A::LinearCombination) =
    LinearCombination{eltype(A)}(map(transpose, A.maps))
LinearAlgebra.adjoint(A::LinearCombination) =
    LinearCombination{eltype(A)}(map(adjoint, A.maps))

# multiplication with vectors & matrices
for In in (AbstractVector, AbstractMatrix)
    @eval begin
        function _unsafe_mul!(y, A::LinearCombination, x::$In)
            _unsafe_mul!(y, first(A.maps), x)
            return _addmul!(y, _tail(A.maps), x, true)
        end
        function _unsafe_mul!(y, A::LinearCombination, x::$In, α, β)
            iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
            if iszero(β)
                _unsafe_mul!(y, first(A.maps), x, α, β)
                return _addmul!(y, _tail(A.maps), x, α)
            else
                isone(β) || rmul!(y, β)
                return _addmul!(y, A.maps, x, α)
            end
        end
    end
end

function _unsafe_mul!(M, L::LinearCombination, s::Number)
    _unsafe_mul!(M, first(L.maps), s)
    return _addmul!(M, _tail(L.maps), s, true)
end
function _unsafe_mul!(M, L::LinearCombination, s::Number, α, β)
    LinearAlgebra._rmul_or_fill!(M, β)
    for map in L.maps
        _unsafe_mul!(M, map, s, α, true)
    end
    return M
end

# add the action of the sum of `maps` to `y`, sharing one intermediate array if needed
_addmul!(y, ::Tuple{}, x, α) = y
_addmul!(y, maps::LinearMapTupleOrVector, x, α) =
    __mul!(y, maps, x, α, _mulstyle(maps) === ThreeArg() ? similar(y) : nothing)

# For tuple-like storage of the maps (default), we recurse on the tail of the tuple.
__mul!(y, As::LinearMapTuple, x, α, z) =
    __mul!(__mul!(y, first(As), x, α, z), Base.tail(As), x, α, z)
__mul!(y, A::Tuple{LinearMap}, x, α, z) = __mul!(y, first(A), x, α, z)
__mul!(y, A::LinearMap, x, α, z) = muladd!(MulStyle(A), y, A, x, α, z)
# For vector-like storage of the maps, we simply loop over the maps.
function __mul!(y, As::LinearMapVector, x, α, z)
    @inbounds for i in eachindex(As)
        Ai = As[i]
        muladd!(MulStyle(Ai), y, Ai, x, α, z)
    end
    y
end

@inline muladd!(::FiveArg, y, A, x, α, _) = _unsafe_mul!(y, A, x, α, true)
@inline function muladd!(::ThreeArg, y, A, x, α, z)
    _unsafe_mul!(z, A, x)
    isone(α) ? (y .+= z) : axpy!(α, z, y)
    return y
end
# out-of-place maps are applied to matrices columnwise
@inline muladd!(::TwoArg, y, A, x::AbstractMatrix, α, _) = _unsafe_mul!(y, A, x, α, true)
@inline function muladd!(::TwoArg, y, A, x, α, _)
    z = convert(AbstractArray, A * x)
    isone(α) ? (y .+= z) : axpy!(α, z, y)
    return y
end

# plan with storage for one summand, unless all maps can add to the output
function _plan(A::LinearCombination{T}, spec) where {T}
    B = LinearCombination{T}(map(L -> _plan(L, spec), A.maps))
    _mulstyle(B.maps) === ThreeArg() || return B
    return _buffered(B, (; summand = _allocate(spec, maximum(size(B)))), spec)
end
MulStyle(::BufferedMap{<:Any,<:Any,<:Any,<:LinearCombination}) = FiveArg()

function _buffered_mul!(y, A::LinearCombination, buffers, x)
    _unsafe_mul!(y, first(A.maps), x)
    length(A.maps) == 1 && return y
    return __mul!(y, _tail(A.maps), x, true, _viewlike(buffers.summand, y))
end
function _buffered_mul!(y, A::LinearCombination, buffers, x, α, β)
    z = _viewlike(buffers.summand, y)
    if iszero(β)
        _unsafe_mul!(y, first(A.maps), x, α, β)
        return length(A.maps) == 1 ? y : __mul!(y, _tail(A.maps), x, α, z)
    else
        isone(β) || rmul!(y, β)
        return __mul!(y, A.maps, x, α, z)
    end
end
_unsafe_mul!(Y, A::BufferedMap{<:Any,<:Any,<:Any,<:LinearCombination}, s::Number) =
    _unsafe_mul!(Y, A.map, s)
_unsafe_mul!(Y, A::BufferedMap{<:Any,<:Any,<:Any,<:LinearCombination}, s::Number, α, β) =
    _unsafe_mul!(Y, A.map, s, α, β)
