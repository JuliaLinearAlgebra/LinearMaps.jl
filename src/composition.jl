struct CompositeMap{T, As<:LinearMapTupleOrVector} <: LinearMap{T}
    maps::As # stored in order of application to vector
    function CompositeMap{T, As}(maps::As) where {T, As}
        N = length(maps)
        @assert N > 0 "CompositeMap constructor needs at least one LinearMap"
        for n in 2:N
            check_dim_mul(maps[n], maps[n-1])
        end
        for TA in Base.Iterators.map(eltype, maps)
            promote_type(T, TA) == T ||
                error("eltype $TA cannot be promoted to $T in CompositeMap constructor")
        end
        new{T, As}(maps)
    end
end
CompositeMap{T}(maps::As) where {T, As<:LinearMapTupleOrVector} = CompositeMap{T, As}(maps)

Base.mapreduce(::typeof(identity), ::typeof(Base.mul_prod), maps::NonEmptyLinearMapTupleOrVector) =
    CompositeMap{promote_type(map(eltype, maps)...)}(reverse(maps))
Base.mapreduce(::typeof(identity), ::typeof(Base.mul_prod), maps::AbstractVector{<:LinearMap{T}}) where {T} =
    CompositeMap{T}(reverse(maps))

MulStyle(A::CompositeMap) = _mulstyle(A.maps) === TwoArg() ? TwoArg() : ThreeArg()

# basic methods
Base.size(A::CompositeMap) = (size(last(A.maps), 1), size(first(A.maps), 2))
Base.axes(A::CompositeMap) = (axes(last(A.maps))[1], axes(first(A.maps))[2])
Base.isreal(A::CompositeMap) = all(isreal, A.maps) # sufficient but not necessary

# the following rules are sufficient but not necessary
LinearAlgebra.issymmetric(A::CompositeMap) =
    _ispalindromic(issymmetric, (L, F) -> L == transpose(F), A.maps)
LinearAlgebra.ishermitian(A::CompositeMap) =
    _ispalindromic(ishermitian, (L, F) -> L == adjoint(F), A.maps)
# A * B * A and A * B * A' are positive definite if (sufficient condition) A & B are positive definite
LinearAlgebra.isposdef(A::CompositeMap) =
    _ispalindromic(isposdef, (L, F) -> (L == adjoint(F) || L == F) && isposdef(F), A.maps)

# check if the outermost pairs of maps satisfy `ispair`, and the middle one (if any) `ismiddle`
function _ispalindromic(ismiddle, ispair, maps)
    isempty(maps) && return true
    length(maps) == 1 && return ismiddle(first(maps))::Bool
    return ispair(last(maps), first(maps))::Bool &&
        _ispalindromic(ismiddle, ispair, _front(_tail(maps)))
end

# scalar multiplication and division (non-commutative case)
function Base.:(*)(α::Number, A::LinearMap)
    T = promote_type(typeof(α), eltype(A))
    return CompositeMap{T}(_combine(A, UniformScalingMap(α, size(A, 1))))
end
function Base.:(*)(α::Number, A::CompositeMap)
    T = promote_type(typeof(α), eltype(A))
    Alast = last(A.maps)
    if Alast isa UniformScalingMap
        return CompositeMap{T}(_combine(_front(A.maps), α * Alast))
    else
        return CompositeMap{T}(_combine(A.maps, UniformScalingMap(α, size(A, 1))))
    end
end
# needed for disambiguation
function Base.:(*)(α::RealOrComplex, A::CompositeMap{<:RealOrComplex})
    T = Base.promote_op(*, typeof(α), eltype(A))
    return ScaledMap{T}(α, A)
end
function Base.:(*)(A::LinearMap, α::Number)
    T = promote_type(typeof(α), eltype(A))
    return CompositeMap{T}(_combine(UniformScalingMap(α, size(A, 2)), A))
end
function Base.:(*)(A::CompositeMap, α::Number)
    T = promote_type(typeof(α), eltype(A))
    Afirst = first(A.maps)
    if Afirst isa UniformScalingMap
        return CompositeMap{T}(_combine(Afirst * α, _tail(A.maps)))
    else
        return CompositeMap{T}(_combine(UniformScalingMap(α, size(A, 2)), A.maps))
    end
end
# needed for disambiguation
function Base.:(*)(A::CompositeMap{<:RealOrComplex}, α::RealOrComplex)
    T = Base.promote_op(*, typeof(α), eltype(A))
    return ScaledMap{T}(α, A)
end

Base.:(\)(α::Number, A::LinearMap) = inv(α) * A
Base.:(/)(A::LinearMap, α::Number) = A * inv(α)

# composition of linear maps
"""
    *(A::LinearMap, B::LinearMap)::CompositeMap

Construct a (lazy) representation of the product of the two operators.
Products of `LinearMap`/`CompositeMap` objects and `LinearMap`/`CompositeMap`
objects are reduced to a single `CompositeMap`. In products of `LinearMap`s and
`AbstractMatrix`/`UniformScaling` objects, the latter get promoted to `LinearMap`s
automatically.

# Examples
```jldoctest; setup=(using LinearAlgebra, LinearMaps)
julia> CS = LinearMap{Int}(cumsum, 3)::LinearMaps.FunctionMap;

julia> LinearMap(ones(Int, 3, 3)) * CS * I * rand(3, 3);
```
"""
function Base.:(*)(A₁::LinearMap, A₂::LinearMap)
    T = promote_type(eltype(A₁), eltype(A₂))
    return CompositeMap{T}(_combine(A₂, A₁))
end
function Base.:(*)(A₁::LinearMap, A₂::CompositeMap)
    T = promote_type(eltype(A₁), eltype(A₂))
    return CompositeMap{T}(_combine(A₂.maps, A₁))
end
function Base.:(*)(A₁::CompositeMap, A₂::LinearMap)
    T = promote_type(eltype(A₁), eltype(A₂))
    return CompositeMap{T}(_combine(A₂, A₁.maps))
end
function Base.:(*)(A₁::CompositeMap, A₂::CompositeMap)
    T = promote_type(eltype(A₁), eltype(A₂))
    return CompositeMap{T}(_combine(A₂.maps, A₁.maps))
end
# needed for disambiguation
Base.:(*)(A₁::ScaledMap, A₂::CompositeMap) = A₁.λ * (A₁.lmap * A₂)
Base.:(*)(A₁::CompositeMap, A₂::ScaledMap) = (A₁ * A₂.lmap) * A₂.λ

# composition with scaling maps (commutative case), avoids intermediate vectors
const CommutativeScalingMap = UniformScalingMap{<:RealOrComplex}
Base.:(*)(J::CommutativeScalingMap, A::LinearMap{<:RealOrComplex}) = (check_dim_mul(J, A); J.λ * A)
Base.:(*)(A::LinearMap{<:RealOrComplex}, J::CommutativeScalingMap) = (check_dim_mul(A, J); A * J.λ)
# needed for disambiguation
for Typ in (ScaledMap, CompositeMap{<:RealOrComplex})
    @eval begin
        Base.:(*)(J::CommutativeScalingMap, A::$Typ) = (check_dim_mul(J, A); J.λ * A)
        Base.:(*)(A::$Typ, J::CommutativeScalingMap) = (check_dim_mul(A, J); A * J.λ)
    end
end
Base.:(*)(J::CommutativeScalingMap, K::CommutativeScalingMap) = (check_dim_mul(J, K); J.λ * K)

# special transposition behavior
LinearAlgebra.transpose(A::CompositeMap{T}) where {T} =
    CompositeMap{T}(map(transpose, reverse(A.maps)))
LinearAlgebra.adjoint(A::CompositeMap{T}) where {T} =
    CompositeMap{T}(map(adjoint, reverse(A.maps)))

# comparison of CompositeMap objects
Base.:(==)(A::CompositeMap, B::CompositeMap) =
    (eltype(A) == eltype(B) && _equalmaps(A.maps, B.maps))

# multiplication with vectors/matrices
function Base.:(*)(A::CompositeMap, x::AbstractVector)
    MulStyle(A) === TwoArg() ?
        foldl((y, L) -> L * y, A.maps, init=x) :
        invoke(*, Tuple{LinearMap, AbstractVector}, A, x)
end

_unsafe_mul!(y, A::CompositeMap, x::AbstractVector) = _compositemul!(y, A, x)
function _unsafe_mul!(y, A::CompositeMap, x::AbstractMatrix)
    return _usebuffers(A, x) ?
        _generic_map_mul!(y, _columnwise_plan(A, x, Val(false)), x) :
        _compositemul!(y, A, x)
end
function _unsafe_mul!(y, A::CompositeMap, x::AbstractMatrix, α, β)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    if _usebuffers(A, x)
        # function maps can't add to their output
        return iszero(β) ?
            _generic_map_mul!(y, _columnwise_plan(A, x, Val(false)), x, α, β) :
            _generic_map_mul!(y, _columnwise_plan(A, x, Val(true)), x, α, β)
    end
    z = foldl((z, L) -> _intermediate(nothing, L, z), _front(A.maps), init=x)
    return _unsafe_mul!(y, last(A.maps), z, α, β)
end

# Compute y = A * x. By default, all intermediate results are newly allocated. Arrays returned
# by maps are never written to, because these may be their argument or some internal workspace.
# Optionally, intermediate results are stored alternately in `source` and `dest`, beginning
# with `source`. These must be large enough for the respective intermediate results.
function _compositemul!(y, A::CompositeMap, x, source = nothing, dest = nothing)
    if !(isnothing(source) && isnothing(dest))
        nsource, ndest = _workspace_rows(A.maps)
        _check_workspace("source", source, (nsource, size(x)[2:end]...))
        _check_workspace("dest", dest, (ndest, size(x)[2:end]...))
    end
    return __compositemul!(y, A.maps, x, source, dest)
end

# number of rows that are required for `source` and `dest`, which swap roles after each map
_workspace_rows(::Tuple{LinearMap}) = (0, 0)
function _workspace_rows(maps::LinearMapTupleOrVector)
    length(maps) == 1 && return (0, 0)
    ndest, nsource = _workspace_rows(_tail(maps))
    return (max(size(first(maps), 1), nsource), ndest)
end

_check_workspace(name, ::Nothing, sz) = nothing
function _check_workspace(name, workspace, sz)
    ndims(workspace) == length(sz) && all(size(workspace) .>= sz) && return nothing
    throw(DimensionMismatch("array `$name` for intermediate results has size $(size(workspace)), but needs to have at least size $sz"))
end

__compositemul!(y, maps::Tuple{LinearMap}, x, source, dest) = _unsafe_mul!(y, first(maps), x)
function __compositemul!(y, maps::LinearMapTupleOrVector, x, source, dest)
    length(maps) == 1 && return _unsafe_mul!(y, first(maps), x)
    z = _intermediate(source, first(maps), x)
    return __compositemul!(y, _tail(maps), z, dest, source)
end

_intermediate(::Nothing, A, x) = convert(AbstractArray, A * x)
_intermediate(::Nothing, A::LinearMap, x::AbstractMatrix) =
    _unsafe_mul!(_similar(x, promote_type(eltype(A), eltype(x)), size(A, 1), size(x, 2)), A, x)
_intermediate(::Nothing, A::Union{WrappedMap,UniformScalingMap}, x::AbstractMatrix) =
    convert(AbstractArray, A * x)
function _intermediate(workspace, A, x)
    z = view(workspace, 1:size(A, 1), axes(x)[2:end]...)
    _unsafe_mul!(z, A, x)
    return z
end

# Products of function maps are applied to matrices column by column, and the vectors for
# intermediate results are reused. Other maps are typically faster when applied to matrices.
_iscolumnwise(::LinearMap) = false
_iscolumnwise(::FunctionMap) = true
_iscolumnwise(A::Union{TransposeMap,AdjointMap,ScaledMap}) = _iscolumnwise(A.lmap)
function _usebuffers(A::CompositeMap{T}, x) where {T}
    S = promote_type(T, eltype(x))
    # all intermediate results need to have the same eltype
    return all(L -> _iscolumnwise(L) && promote_type(eltype(L), eltype(x)) == S, A.maps)
end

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
