module LinearMaps

export LinearMap, FunctionMap, FillMap, InverseMap
export ⊗, squarekron, kronsum, ⊕, sumkronsum, khatrirao, facesplitting
# extensible, but not exported
if VERSION >= v"1.11"
    eval(Expr(:public, :plan, :plan_parts, :allocate, :allocate_buffers, :adjoint_buffers,
                       :buffered_mul!, :vector_spec, :MatrixSpec))
end

using LinearAlgebra
using LinearAlgebra: AbstractQ
import LinearAlgebra: mul!, tr

using Base: require_one_based_indexing

abstract type LinearMap{T} end

const AbstractVecOrMatOrQ{T} = Union{AbstractVecOrMat{T}, AbstractQ{T}}
const MapOrVecOrMat{T} = Union{LinearMap{T}, AbstractVecOrMatOrQ{T}}
const MapOrMatrix{T} = Union{LinearMap{T}, AbstractMatrix{T}, AbstractQ{T}}
const TransposeAbsVecOrMat{T} = Transpose{T,<:AbstractVecOrMat}
const RealOrComplex = Union{Real, Complex}

const LinearMapTuple = Tuple{Vararg{LinearMap}}
const LinearMapVector = AbstractVector{<:LinearMap}
const LinearMapTupleOrVector = Union{LinearMapTuple,LinearMapVector}
# The empty tuple is a subtype of `LinearMapTuple`, so methods of Base functions with
# `LinearMapTuple` arguments would intersect, e.g., `Tuple{Vararg{Int}}` and invalidate
# compiled code. Such methods use the non-empty variant below instead.
const NonEmptyLinearMapTuple = Tuple{LinearMap,Vararg{LinearMap}}
const NonEmptyLinearMapTupleOrVector = Union{NonEmptyLinearMapTuple,LinearMapVector}

Base.eltype(::Type{<:LinearMap{T}}) where {T} = T

# conversion to LinearMap
Base.convert(::Type{LinearMap}, A::LinearMap) = A
Base.convert(::Type{LinearMap}, A::AbstractVecOrMatOrQ) = LinearMap(A)

convert_to_lmaps(As...) = map(A -> convert(LinearMap, A), As)

abstract type MulStyle end

struct FiveArg <: MulStyle end # types admit in-place multiplication and addition
struct ThreeArg <: MulStyle end # types "only" admit in-place multiplication
struct TwoArg <: MulStyle end # types "only" admit out-of-place multiplication

MulStyle(::FiveArg, ::FiveArg) = FiveArg()
MulStyle(::FiveArg, ::ThreeArg) = ThreeArg()
MulStyle(::FiveArg, ::TwoArg) = TwoArg()
MulStyle(::ThreeArg, ::FiveArg) = ThreeArg()
MulStyle(::ThreeArg, ::ThreeArg) = ThreeArg()
MulStyle(::ThreeArg, ::TwoArg) = ThreeArg()
MulStyle(::TwoArg, ::FiveArg) = TwoArg()
MulStyle(::TwoArg, ::ThreeArg) = ThreeArg()
MulStyle(::TwoArg, ::TwoArg) = TwoArg()
MulStyle(::LinearMap) = ThreeArg() # default
MulStyle(::AbstractVecOrMat) = FiveArg()
MulStyle(::AbstractQ) = ThreeArg()
# mul! with triangular matrices uses BLAS only for overwriting the output
MulStyle(::LinearAlgebra.UpperOrLowerTriangular) = ThreeArg()
MulStyle(A::LinearMap, As::LinearMap...) = MulStyle(MulStyle(A), MulStyle(As...))
# combined MulStyle of a collection of maps; avoid splatting of (potentially long) vectors
_mulstyle(maps::LinearMapTuple) = MulStyle(maps...)
_mulstyle(maps::LinearMapVector) = mapreduce(MulStyle, MulStyle, maps; init=FiveArg())

Base.isreal(A::LinearMap) = eltype(A) <: Real
LinearAlgebra.issymmetric(::LinearMap) = false # default assumptions
LinearAlgebra.ishermitian(A::LinearMap{<:Real}) = issymmetric(A)
LinearAlgebra.ishermitian(::LinearMap) = false # default assumptions
LinearAlgebra.isposdef(::LinearMap) = false # default assumptions

Base.ndims(::LinearMap) = 2
Base.size(A::LinearMap, n) =
    (n == 1 || n == 2 ? size(A)[n] : error("LinearMap objects have only 2 dimensions"))
Base.axes(A::LinearMap, n::Integer) =
    (n == 1 || n == 2 ? axes(A)[n] : error("LinearMap objects have only 2 dimensions"))
Base.length(A::LinearMap) = prod(size(A))

# check dimension consistency for multiplication A*B
_iscompatible((A, B)) = size(A, 2) == size(B, 1)
function check_dim_mul(A, B)
    _iscompatible((A, B)) ||
        throw(DimensionMismatch(lazy"second dimension of left factor, $(size(A, 2)), does not match first dimension of right factor, $(size(B, 1))"))
    return nothing
end
# check dimension consistency for multiplication C = A*B
function check_dim_mul(C, A, B)
    mA, nA = size(A) # A always has two dimensions
    mB, nB = size(B, 1), size(B, 2)
    (mB == nA && size(C, 1) == mA && size(C, 2) == nB) ||
        throw(DimensionMismatch(lazy"A has size ($mA,$nA), B has size ($mB,$nB), C has size $(size(C))"))
    return nothing
end

_issquare(A) = size(A, 1) == size(A, 2)

_front(As::Tuple) = Base.front(As)
_front(As::AbstractVector) = @inbounds @views As[begin:end-1]
_tail(As::Tuple) = Base.tail(As)
_tail(As::AbstractVector) = @inbounds @views As[begin+1:end]

# elementwise comparison, independent of the storage type (tuple or vector)
_equalmaps(As, Bs) = length(As) == length(Bs) && all(((A, B),) -> A == B, zip(As, Bs))

_combine(A::LinearMap, B::LinearMap) = tuple(A, B)
_combine(A::LinearMap, Bs::LinearMapTuple) = tuple(A, Bs...)
_combine(As::LinearMapTuple, B::LinearMap) = tuple(As..., B)
_combine(As::LinearMapTuple, Bs::LinearMapTuple) = tuple(As..., Bs...)
_combine(A::LinearMap, Bs::LinearMapVector) = Base.vect(A, Bs...)
_combine(As::LinearMapVector, B::LinearMap) = Base.vect(As..., B)
_combine(As::LinearMapVector, Bs::LinearMapTuple) = Base.vect(As..., Bs...)
_combine(As::LinearMapTuple, Bs::LinearMapVector) = Base.vect(As..., Bs...)
_combine(As::LinearMapVector, Bs::LinearMapVector) = Base.vect(As..., Bs...)

# The (internal) multiplication logic is as follows:
#  - `*(A, x)` calls `mul!(y, A, x)` for appropriately-sized y
#  - `mul!` checks consistency of the sizes, and calls `_unsafe_mul!`,
#    which does not check sizes, but potentially one-based indexing if necessary
#  - by default, `_unsafe_mul!` is redirected back to `mul!`
#  - custom map types only need to implement 3-arg (vector) `mul!`, and
#    everything else (5-arg multiplication, application to matrices,
#    conversion to matrices) will just work

"""
    *(A::LinearMap, x::AbstractVector)::AbstractVector

Compute the action of the linear map `A` on the vector `x`.

## Examples
```jldoctest; setup=(using LinearAlgebra, LinearMaps)
julia> A=LinearMap([1.0 2.0; 3.0 4.0]); x=[1.0, 1.0];

julia> A*x
2-element Vector{Float64}:
 3.0
 7.0

julia> A(x)
2-element Vector{Float64}:
 3.0
 7.0
```
"""
function Base.:(*)(A::LinearMap, x::AbstractVector)
    check_dim_mul(A, x)
    T = promote_type(eltype(A), eltype(x))
    y = similar(x, T, axes(A)[1])
    return @inbounds mul!(y, A, x)
end

(L::LinearMap)(x::AbstractVector) = L*x

"""
    mul!(Y::AbstractVecOrMat, A::LinearMap, B::AbstractVector) -> Y
    mul!(Y::AbstractMatrix, A::LinearMap, B::AbstractMatrix) -> Y

Calculates the action of the linear map `A` on the vector or matrix `B` and stores the
result in `Y`, overwriting the existing value of `Y`. Note that `Y` must not be aliased
with either `A` or `B`.

## Examples
```jldoctest; setup=(using LinearAlgebra, LinearMaps)
julia> A = LinearMap([1.0 2.0; 3.0 4.0]); B = ones(2); Y = similar(B); mul!(Y, A, B)
2-element Vector{Float64}:
 3.0
 7.0

julia> A = LinearMap([1.0 2.0; 3.0 4.0]); B = ones(2,2); Y = similar(B); mul!(Y, A, B)
2×2 Matrix{Float64}:
 3.0  3.0
 7.0  7.0
```
"""
@inline function mul!(y::AbstractVecOrMat, A::LinearMap, x::AbstractVector)
    @boundscheck check_dim_mul(y, A, x)
    return _unsafe_mul!(y, A, x)
end
# the following is of interest in, e.g., subspace-iteration methods
function mul!(Y::AbstractMatrix, A::LinearMap, X::AbstractMatrix)
    check_dim_mul(Y, A, X)
    return _unsafe_mul!(Y, A, X)
end

"""
    mul!(Y::AbstractMatrix, A::LinearMap, b::Number) -> Y

Scales the matrix representation of the linear map `A` by `b` and stores the result in `Y`,
overwriting the existing value of `Y`.

## Examples
```jldoctest; setup=(using LinearAlgebra, LinearMaps)
julia> A = LinearMap{Int}(cumsum, 3); b = 2; Y = Matrix{Int}(undef, (3,3));

julia> mul!(Y, A, b)
3×3 Matrix{Int64}:
 2  0  0
 2  2  0
 2  2  2
```
"""
function mul!(y::AbstractVecOrMat, A::LinearMap, s::Number)
    size(y) == size(A) ||
        throw(
            DimensionMismatch(lazy"y has size $(size(y)), A has size $(size(A))."))
    return _unsafe_mul!(y, A, s)
end

"""
    mul!(C::AbstractVecOrMat, A::LinearMap, B::AbstractVector, α, β) -> C
    mul!(C::AbstractMatrix, A::LinearMap, B::AbstractMatrix, α, β) -> C

Combined inplace multiply-add ``A B α + C β``. The result is stored in `C` by overwriting
it. Note that `C` must not be aliased with either `A` or `B`.

## Examples
```jldoctest; setup=(using LinearAlgebra, LinearMaps)
julia> A=LinearMap([1.0 2.0; 3.0 4.0]); B=[1.0, 1.0]; C=[1.0, 3.0];

julia> mul!(C, A, B, 100.0, 10.0) === C
true

julia> C
2-element Vector{Float64}:
 310.0
 730.0

julia> A=LinearMap([1.0 2.0; 3.0 4.0]); B=[1.0 1.0; 1.0 1.0]; C=[1.0 2.0; 3.0 4.0];

julia> mul!(C, A, B, 100.0, 10.0) === C
true

julia> C
2×2 Matrix{Float64}:
 310.0  320.0
 730.0  740.0
```
"""
function mul!(y::AbstractVecOrMat, A::LinearMap, x::AbstractVector, α::Number, β::Number)
    check_dim_mul(y, A, x)
    return _unsafe_mul!(y, A, x, α, β)
end
function mul!(Y::AbstractMatrix, A::LinearMap, X::AbstractMatrix, α::Number, β::Number)
    check_dim_mul(Y, A, X)
    return _unsafe_mul!(Y, A, X, α, β)
end

"""
    mul!(Y::AbstractMatrix, A::LinearMap, b::Number, α::Number, β::Number) -> Y

Scales the matrix representation of the linear map `A` by `b*α`, adds the result to `Y*β`
and stores the final result in `Y`, overwriting the existing value of `Y`.

## Examples
```jldoctest; setup=(using LinearAlgebra, LinearMaps)
julia> A = LinearMap{Int}(cumsum, 3); b = 2; Y = ones(Int, (3,3));

julia> mul!(Y, A, b, 2, 1)
3×3 Matrix{Int64}:
 5  1  1
 5  5  1
 5  5  5
```
"""
function mul!(y::AbstractMatrix, A::LinearMap, s::Number, α::Number, β::Number)
    size(y) == size(A) ||
        throw(
            DimensionMismatch(lazy"y has size $(size(y)), A has size $(size(A))."))
    return _unsafe_mul!(y, A, s, α, β)
end

_unsafe_mul!(y, A::MapOrVecOrMat, x) = mul!(y, A, x)
# TwoArg maps may only provide out-of-place multiplication, in which case mul! ends up here
_unsafe_mul!(y, A::LinearMap, x::AbstractVector) =
    MulStyle(A) === TwoArg() ? copyto!(y, A * x) : mul!(y, A, x)
_unsafe_mul!(y, A::AbstractVecOrMat, x, α, β) = mul!(y, A, x, α, β)
_unsafe_mul!(X, Y::AbstractMatrix, A::AbstractVecOrMat) = _matmul!(X, Y, A)
_unsafe_mul!(X, Y::AbstractMatrix, A::AbstractVecOrMat, α, β) = _matmul!(X, Y, A, α, β)

# X' = A * Y is computed as X = Y' * A', because multiplication is slow for wrapped X
_matmul!(X, A, Y) = mul!(X, A, _unwrap_view(Y))
_matmul!(X, A, Y, α, β) = mul!(X, A, _unwrap_view(Y), α, β)
for (T, t) in ((:Adjoint, :adjoint), (:Transpose, :transpose))
    @eval begin
        function _matmul!(X::$T{<:RealOrComplex,<:AbstractMatrix}, A::AbstractMatrix{<:RealOrComplex},
                            Y::AbstractMatrix{<:RealOrComplex})
            mul!(parent(X), $t(_unwrap_view(Y)), $t(A))
            return X
        end
        function _matmul!(X::$T{<:RealOrComplex,<:AbstractMatrix}, A::AbstractMatrix{<:RealOrComplex},
                            Y::AbstractMatrix{<:RealOrComplex}, α::RealOrComplex, β::RealOrComplex)
            mul!(parent(X), $t(_unwrap_view(Y)), $t(A), $t(α), $t(β))
            return X
        end
        # turn views of adjoints/transposes into adjoints/transposes of views
        _unwrap_view(X::SubArray{<:Any,2,<:$T{<:Any,<:AbstractMatrix}}) =
            $t(view(parent(parent(X)), reverse(parentindices(X))...))
    end
end
const AdjOrTransView = SubArray{<:Any,2,<:LinearAlgebra.AdjOrTransAbsMat}
_matmul!(X::AdjOrTransView, A, Y) = (_matmul!(_unwrap_view(X), A, Y); X)
_matmul!(X::AdjOrTransView, A, Y, α, β) = (_matmul!(_unwrap_view(X), A, Y, α, β); X)
_unwrap_view(X) = X

# AbstractQs only provide 3-arg multiplication with vectors and matrices
function _unsafe_mul!(y, Q::AbstractQ, x::AbstractVecOrMat, α, β)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    if iszero(β)
        _unsafe_mul!(y, Q, x)
        return isone(α) ? y : rmul!(y, α)
    end
    z = Q * x
    y .= y .* β .+ z .* α
    return y
end
# multiplication from the right is performed in place: X' = Q * Y' ⇔ X = Y * Q'
_unsafe_mul!(X, Y::AbstractMatrix, Q::AbstractQ) = _rmul!(copyto!(X, Y), Q)
# row vectors are not contiguous, so compute x' = y' * Q as x = Q' * y
_unsafe_mul!(X::LinearAlgebra.AdjointAbsVec, Y::AbstractMatrix, Q::AbstractQ) =
    (_unsafe_mul!(parent(X), Q', vec(Y')); X)
_unsafe_mul!(X::Adjoint{<:Any,<:AbstractMatrix}, Q::AbstractQ, Y::AbstractMatrix) =
    (_rmul!(copyto!(parent(X), Y'), Q'); X)
# transpose(X) = Q * transpose(Y) ⇔ conj(X) = conj(Y) * Q'
_unsafe_mul!(X::Transpose{<:Any,<:AbstractMatrix}, Q::AbstractQ, Y::AbstractMatrix) =
    (conj!(_rmul!(copyto!(parent(X), Y'), Q')); X)
function _unsafe_mul!(X, Y::AbstractMatrix, Q::AbstractQ, α, β)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(X, β)
    if iszero(β)
        _unsafe_mul!(X, Y, Q)
        return isone(α) ? X : rmul!(X, α)
    end
    X .= X .* β .+ (Y * Q) .* α
    return X
end
# AbstractQs can be applied in place to arrays with contiguous columns only
_iscontiguous(X) = X isa StridedVecOrMat && stride(X, 1) == 1
_rmul!(X, Q) = _iscontiguous(X) ? rmul!(X, Q) : copyto!(X, copyto!(similar(X), X) * Q)
_unsafe_mul!(y, Q::AbstractQ, x::AbstractVecOrMat) = _iscontiguous(y) ? mul!(y, Q, x) : copyto!(y, Q * x)
_unsafe_mul!(X::AdjOrTransView, Q::AbstractQ, Y::AbstractMatrix) = (_unsafe_mul!(_unwrap_view(X), Q, Y); X)
_unsafe_mul!(Y, Q::AbstractQ, s::Number) = rmul!(copyto!(Y, Q), s)
_unsafe_mul!(Y, Q::AbstractQ, s::Number, α, β) = _generic_map_mul!(Y, WrappedMap(Q), s, α, β)
_unsafe_mul!(y, A::LinearMap, x::AbstractVector, α, β) = _generic_map_mul!(y, A, x, α, β)
_unsafe_mul!(y, A::LinearMap, x::AbstractMatrix) = _generic_map_mul!(y, A, x)
_unsafe_mul!(y, A::LinearMap, x::AbstractMatrix, α, β) = _generic_map_mul!(y, A, x, α, β)
_unsafe_mul!(Y, A::LinearMap, s::Number) = _generic_map_mul!(Y, A, s)
_unsafe_mul!(Y, A::LinearMap, s::Number, α, β) = _generic_map_mul!(Y, A, s, α, β)

function _generic_map_mul!(y, A, x::AbstractVector, α, β)
    iszero(α) && return LinearAlgebra._rmul_or_fill!(y, β)
    if iszero(β)
        # this function needs to call mul! for, e.g.,  AdjointMap{...,<:CustomMap}
        mul!(y, A, x)
        return isone(α) ? y : rmul!(y, α)
    end
    z = A * x
    y .= y .* β .+ z .* α
    return y
end
_generic_map_mul!(Y, A, X::AbstractMatrix) =
    (_columnwise_mul!(_unwrap_view(Y), A, _unwrap_view(X)); Y)
_generic_map_mul!(Y, A, X::AbstractMatrix, α, β) =
    (_columnwise_mul!(_unwrap_view(Y), A, _unwrap_view(X), α, β); Y)
function _columnwise_mul!(Y, A, X, αβ...)
    for (Xi, Yi) in zip(_eachcol(X), eachcol(Y))
        mul!(Yi, A, Xi, αβ...)
    end
    return Y
end
# multiplication is slow for columns of complex adjoints, therefore conjugate the parent of
# the destination in-place, and copy the columns of the source to a buffer
const ComplexAdjoint = Adjoint{<:Complex,<:AbstractMatrix}
function _columnwise_mul!(Y::ComplexAdjoint, A, X)
    _columnwise_mul!(transpose(parent(Y)), A, X)
    conj!(parent(Y))
    return Y
end
function _columnwise_mul!(Y::ComplexAdjoint, A, X, α, β)
    iszero(β) || conj!(parent(Y))
    _columnwise_mul!(transpose(parent(Y)), A, X, α, β)
    conj!(parent(Y))
    return Y
end
_eachcol(X) = eachcol(X)
function _eachcol(X::ComplexAdjoint)
    buffer = similar(parent(X), axes(X, 1))
    return (copyto!(buffer, Xi) for Xi in eachcol(X))
end
function _generic_map_mul!(Y, A, s::Number)
    T = promote_type(eltype(A), typeof(s))
    ax2 = axes(A)[2]
    xi = zeros(T, ax2)
    @inbounds for (i, Yi) in zip(ax2, eachcol(Y))
        xi[i] = s
        mul!(Yi, A, xi)
        fill!(xi, zero(T)) # A may have altered xi
    end
    return Y
end
function _generic_map_mul!(Y, A, s::Number, α, β)
    T = promote_type(eltype(A), typeof(s))
    ax2 = axes(A)[2]
    xi = zeros(T, ax2)
    @inbounds for (i, Yi) in zip(ax2, eachcol(Y))
        xi[i] = s
        mul!(Yi, A, xi, α, β)
        fill!(xi, zero(T)) # A may have altered xi
    end
    return Y
end

include("transpose.jl") # transposing linear maps
include("wrappedmap.jl") # wrap a matrix of linear map in a new type, thereby allowing to alter its properties
include("left.jl") # left multiplication by a matrix/transpose or adjoint vector
include("functionmap.jl") # using a function as linear map
include("uniformscalingmap.jl") # the uniform scaling map, to be able to make linear combinations of LinearMap objects and multiples of I
include("linearcombination.jl") # defining linear combinations of linear maps
include("scaledmap.jl") # multiply by a (real or complex) scalar
include("composition.jl") # composition of linear maps
include("blockmap.jl") # block linear maps
include("kronecker.jl") # Kronecker product of linear maps
include("khatrirao.jl") # Khatri-Rao and face-splitting products
include("fillmap.jl") # linear maps representing constantly filled matrices
include("embeddedmap.jl") # embedded linear maps
include("conversion.jl") # conversion of linear maps to matrices
include("inversemap.jl")
include("plan.jl") # linear maps with storage for intermediate results
include("show.jl") # show methods for LinearMap objects
include("getindex.jl") # getindex functionality
include("trace.jl")

"""
    LinearMap(A::LinearMap; kwargs...)::WrappedMap
    LinearMap(A::AbstractVecOrMatOrQ; kwargs...)::WrappedMap
    LinearMap(J::UniformScaling, M::Int, N::Int = M)::UniformScalingMap
    LinearMap{T=Float64}(f, [fc,], M::Int, N::Int = M; kwargs...)::FunctionMap
    LinearMap(A::MapOrVecOrMat, dims::Dims{2}, index::NTuple{2, AbstractVector{Int}})::EmbeddedMap
    LinearMap(A::MapOrVecOrMat, dims::Dims{2}; offset::Dims{2})::EmbeddedMap

Construct a linear map object, either

1. from an existing `LinearMap` or `AbstractVecOrMat`/`AbstractQ` `A`, with the purpose of
  redefining its properties via the keyword arguments `kwargs`, see below;
2. a `UniformScaling` object `J` with specified (square) dimension `M` (`N`, if given, must
  equal `M`);
3. from a function or callable object `f`;
4. from an existing `LinearMap` or `AbstractVecOrMat`/`AbstractQ` `A`, embedded in a larger
   zero map.

In the case of item 3, one also needs to specify the size of the equivalent matrix
representation `(M, N)`, i.e., for functions `f` acting on length `N` vectors and producing
length `M` vectors (with default value `N=M`). Preferably, also the `eltype` `T` of the
corresponding matrix representation needs to be specified, i.e., whether the action of `f`
on a vector will be similar to, e.g., multiplying by numbers of type `T`. If not specified,
the default value `T=Float64` will be assumed. Optionally, a corresponding function `fc`
can be specified that implements the adjoint (or transpose in the real case) of `f`.

The keyword arguments and their default values are:

* `issymmetric::Bool = false` : whether `A` or `f` act as a symmetric matrix
* `ishermitian::Bool = issymmetric & T<:Real` : whether `A` or `f` act as a Hermitian
  matrix
* `isposdef::Bool = false` : whether `A` or `f` act as a positive definite matrix.

For existing linear maps or matrices `A`, the default values will be taken by calling
internal functions `_issymmetric`, `_ishermitian` and `_isposdef` on the existing object `A`.
These in turn dispatch to (overloads of) `LinearAlgebra`'s `issymmetric`, `ishermitian`,
and `isposdef` methods whenever these checks are expected to be computationally cheap or even
known at compile time as for certain structured matrices, but return `false` for generic
`AbstractMatrix` types.

For the function-based constructor, there is one more keyword argument:
* `ismutating::Bool` : flags whether the function acts as a mutating matrix multiplication
  `f(y,x)` where the result vector `y` is the first argument (in case of `true`),
  or as a normal matrix multiplication that is called as `y=f(x)` (in case of `false`).
  By default, `f` is considered mutating if it has a method with two arguments, but none
  with a single argument.

For the `EmbeddedMap` constructors, `dims` specifies the total dimensions of the map. The
`index` argument specifies two collections of indices `inds1` and `inds2`, such that for
the big zero map `L` (thought of as a matrix), one has `L[inds1,inds2] == A`. In other
words, `inds1` specifies the output indices, `inds2` specifies the input indices.
Alternatively, `A` may be shifted by `offset`, such that (thinking in terms of matrices
again) `L[offset[1] .+ axes(A, 1), offset[2] .+ axes(A, 2)] == A`.
"""
LinearMap(A::MapOrVecOrMat; kwargs...) = WrappedMap(A; kwargs...)
LinearMap(J::UniformScaling, M::Int) = UniformScalingMap(J.λ, M)
LinearMap(J::UniformScaling, M::Int, N::Int) = UniformScalingMap(J.λ, M, N)
LinearMap(f, M::Int; kwargs...) = LinearMap{Float64}(f, M; kwargs...)
LinearMap(f, M::Int, N::Int; kwargs...) = LinearMap{Float64}(f, M, N; kwargs...)
LinearMap(f, fc, M::Int; kwargs...) = LinearMap{Float64}(f, fc, M; kwargs...)
LinearMap(f, fc, M::Int, N::Int; kwargs...) = LinearMap{Float64}(f, fc, M, N; kwargs...)

LinearMap(A::MapOrVecOrMat, dims::Dims{2}, index::NTuple{2, AbstractVector{Int}}) =
    EmbeddedMap(convert(LinearMap, A), dims, index[1], index[2])
LinearMap(A::MapOrVecOrMat, dims::Dims{2}; offset::Dims{2}) =
    EmbeddedMap(convert(LinearMap, A), dims; offset=offset)

LinearMap{T}(A::MapOrVecOrMat; kwargs...) where {T} = WrappedMap{T}(A; kwargs...)
LinearMap{T}(J::UniformScaling, M::Int, N::Int = M) where {T} =
    UniformScalingMap(convert(T, J.λ), M, N)
LinearMap{T}(f, args...; kwargs...) where {T} = FunctionMap{T}(f, args...; kwargs...)

end # module
