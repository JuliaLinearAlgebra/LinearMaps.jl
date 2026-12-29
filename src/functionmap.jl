struct FunctionMap{T, F1, F2, iip} <: LinearMap{T}
    f::F1
    fc::F2
    M::Int
    N::Int
    _issymmetric::Bool
    _ishermitian::Bool
    _isposdef::Bool
end

"""
    FunctionMap{T,iip}(f, [fc,], M, N = M; kwargs...)

Construct a `FunctionMap` object from a function or callable object `f` that represents a
linear map of size `(M, N)`, where `N` can be omitted for square operators of size `(M,M)`.
Furthermore, the `eltype` `T` of the corresponding matrix representation needs to be
specified, i.e., whether the action of `f` on a vector will be similar to, e.g., multiplying
by numbers of type `T`. Optionally, a second function `fc` can be specified that implements
the adjoint (or transpose in the real case) of `f`.

Accepted keyword arguments and their default values are as in the [`LinearMap`](@ref)
constructor.

# Examples
```jldoctest; setup=(using LinearMaps)
julia> F = FunctionMap{Int64,false}(cumsum, 2)
2×2 FunctionMap{Int64,false}(cumsum; issymmetric=false, ishermitian=false, isposdef=false)

julia> F * ones(Int64, 2)
2-element Vector{Int64}:
 1
 2

julia> Matrix(F)
2×2 Matrix{Int64}:
 1  0
 1  1
```
"""
function FunctionMap{T,iip}(f::F1, fc::F2, M::Int, N::Int;
    issymmetric::Bool = false,
    ishermitian::Bool = (T<:Real && issymmetric),
    isposdef::Bool    = false) where {T, F1, F2, iip}
    FunctionMap{T, F1, F2, iip}(f, fc, M, N, issymmetric, ishermitian, isposdef)
end

# additional constructors
FunctionMap{T,iip}(f, M::Int, N::Int=M; kwargs...) where {T, iip} =
    FunctionMap{T,iip}(f, nothing, M, N; kwargs...)
FunctionMap{T,iip}(f, fc, M::Int; kwargs...) where {T, iip} =
    FunctionMap{T,iip}(f, fc, M, M; kwargs...)

FunctionMap{T}(f, args...; ismutating::Bool = _ismutating(f), kwargs...) where {T} =
    FunctionMap{T, ismutating}(f, args...; kwargs...)

const OOPFunctionMap{T,F1,F2} = FunctionMap{T,F1,F2,false}
const IIPFunctionMap{T,F1,F2} = FunctionMap{T,F1,F2,true}

# properties
Base.size(A::FunctionMap) = (A.M, A.N)
LinearAlgebra.issymmetric(A::FunctionMap) = A._issymmetric
LinearAlgebra.ishermitian(A::FunctionMap) = A._ishermitian
LinearAlgebra.isposdef(A::FunctionMap)    = A._isposdef
MulStyle(::OOPFunctionMap) = TwoArg()
MulStyle(::IIPFunctionMap) = ThreeArg()
@deprecate ismutating(A::FunctionMap) (a -> (MulStyle(a) === ThreeArg()))(A) false
# f is considered mutating if it can be called with two, but not with a single argument
function _ismutating(f)
    nargs = [m.nargs - 1 for m in methods(f)] # don't count f itself
    return 2 in nargs && !(1 in nargs)
end

# multiplication with vector
const TransposeFunctionMap = TransposeMap{<:Any, <:FunctionMap}
const AdjointFunctionMap = AdjointMap{<:Any, <:FunctionMap}

# Call `apply(f, c)`, where `f` is the function that yields the action of `A`, either
# directly (`c == false`), or by `x -> conj(f(conj(x)))` (`c == true`)
_withfunction(apply, A::FunctionMap) = apply(A.f, false)
function _withfunction(apply, Ac::AdjointFunctionMap)
    A = Ac.lmap
    ishermitian(A) && return apply(A.f, false)
    A.fc !== nothing && return apply(A.fc, false)
    issymmetric(A) && return apply(A.f, true)
    error(lazy"adjoint not implemented for $A")
end
function _withfunction(apply, At::TransposeFunctionMap)
    A = At.lmap
    (issymmetric(A) || (isreal(A) && ishermitian(A))) && return apply(A.f, false)
    A.fc !== nothing && return apply(A.fc, !isreal(A))
    ishermitian(A) && return apply(A.f, true)
    error(lazy"transpose not implemented for $A")
end

# check the result of an out-of-place function
function _checklength(y, m)
    length(y) == m ||
        throw(DimensionMismatch(lazy"function returned $(length(y)) elements, expected $m"))
    return y
end

for Typ in (FunctionMap, AdjointFunctionMap, TransposeFunctionMap)
    @eval function Base.:(*)(A::$Typ, x::AbstractVector)
        M, N = size(A)
        length(x) == N ||
            throw(DimensionMismatch(lazy"second dimension of A, $N, does not match length of x, $(length(x))"))
        return _withfunction(A) do f, c
            z = c ? conj(x) : x
            if MulStyle(A) === TwoArg()
                y = _checklength(f(z), M)
                y isa Number && return [c ? conj(y) : y] # if M == 1
            else
                y = similar(x, promote_type(eltype(A), eltype(x)), M)
                f(y, z)
            end
            return c ? conj!(y) : y
        end
    end
    @eval function _unsafe_mul!(y, A::$Typ, x::AbstractVector)
        _withfunction(A) do f, c
            z = c ? conj(x) : x
            MulStyle(A) === TwoArg() ? copyto!(y, _checklength(f(z), length(y))) : f(y, z)
            c && conj!(y)
        end
        return y
    end
end
