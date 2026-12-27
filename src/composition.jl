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
# intermediate results
_apply(A::LinearMap, x) = convert(AbstractArray, A * x)
_apply(A::Union{WrappedMap,UniformScalingMap}, x::AbstractMatrix) = convert(AbstractArray, A * x)
_apply(A::LinearMap, x::AbstractMatrix) =
    _unsafe_mul!(Matrix{promote_type(eltype(A), eltype(x))}(undef, size(A, 1), size(x, 2)), A, x)

function _unsafe_mul!(y, A::CompositeMap, x::AbstractMatrix, α, β)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    z = foldl((z, L) -> _apply(L, z), _front(A.maps), init=x)
    return _unsafe_mul!(y, last(A.maps), z, α, β)
end

function Base.:(*)(A::CompositeMap, x::AbstractVector)
    MulStyle(A) === TwoArg() ?
        foldl((y, L) -> L * y, A.maps, init=x) :
        invoke(*, Tuple{LinearMap, AbstractVector}, A, x)
end

function _unsafe_mul!(y, A::CompositeMap, x::AbstractVector)
    MulStyle(A) === TwoArg() ?
        copyto!(y, A*x) :
        _compositemul!(y, A, x)
    return y
end
_unsafe_mul!(y, A::CompositeMap, x::AbstractMatrix) = _compositemul!(y, A, x)
_unsafe_mul!(y, A::CompositeMap{<:Any,<:Tuple{LinearMap}}, x::AbstractVector) =
    _unsafe_mul!(y, A.maps[1], x)
_unsafe_mul!(y, A::CompositeMap{<:Any,<:Tuple{LinearMap}}, X::AbstractMatrix) =
    _unsafe_mul!(y, A.maps[1], X)

function _compositemul!(y, A::CompositeMap{<:Any,<:Tuple{LinearMap,LinearMap}}, x,
                        source = nothing,
                        dest = nothing)
    if isnothing(source)
        z = _apply(A.maps[1], x)
        _unsafe_mul!(y, A.maps[2], z)
        return y
    else
        _unsafe_mul!(source, A.maps[1], x)
        _unsafe_mul!(y, A.maps[2], source)
        return y
    end
end
_compositemul!(y, A::CompositeMap{<:Any,<:LinearMapTuple}, x, s = nothing, d = nothing) =
    _compositemulN!(y, A, x, s, d)
function _compositemul!(y, A::CompositeMap{<:Any,<:LinearMapVector}, x,
                        source = nothing,
                        dest = nothing)
    N = length(A.maps)
    if N == 1
        return _unsafe_mul!(y, A.maps[begin], x)
    elseif N == 2
        return _unsafe_mul!(y, A.maps[end] * A.maps[begin], x)
    else
        return _compositemulN!(y, A, x, source, dest)
    end
end

function _compositemulN!(y, A::CompositeMap, x,
                         src = nothing,
                         dst = nothing)
    N = length(A.maps) # ≥ 3
    n = n0 = firstindex(A.maps)
    source = isnothing(src) ?
        _apply(A.maps[n], x) :
        _unsafe_mul!(src, A.maps[n], x)
    n += 1
    dest = isnothing(dst) ?
        _apply(A.maps[n], source) :
        _unsafe_mul!(dst, A.maps[n], source)
    dest, source = source, dest # alternate dest and source
    for n in (n0+2):N-1
        dest = _resize(dest, (size(A.maps[n], 1), size(x)[2:end]...))
        _unsafe_mul!(dest, A.maps[n], source)
        dest, source = source, dest # alternate dest and source
    end
    _unsafe_mul!(y, last(A.maps), source)
    return y
end

function _resize(dest::AbstractVector, sz::Tuple{<:Integer})
    try
        resize!(dest, sz[1])
    catch err
        dest = similar(dest, sz)
    end
    dest
end
function _resize(dest::AbstractMatrix, sz::Tuple{<:Integer,<:Integer})
    size(dest) == sz && return dest
    similar(dest, sz)
end
