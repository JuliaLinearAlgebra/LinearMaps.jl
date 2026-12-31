struct WrappedMap{T, A<:MapOrVecOrMat} <: LinearMap{T}
    lmap::A
    _issymmetric::Bool
    _ishermitian::Bool
    _isposdef::Bool
end
function WrappedMap{T}(lmap::MapOrVecOrMat;
                        issymmetric::Bool = _issymmetric(lmap),
                        ishermitian::Bool = (T<:Real && issymmetric) || _ishermitian(lmap),
                        isposdef::Bool = _isposdef(lmap)) where {T}
    WrappedMap{T, typeof(lmap)}(lmap, issymmetric, ishermitian, isposdef)
end
WrappedMap(lmap::MapOrVecOrMat{T}; kwargs...) where {T} = WrappedMap{T}(lmap; kwargs...)

# cheap property checks (usually by type)
for (_prop, prop) in ((:_issymmetric, :issymmetric), (:_ishermitian, :ishermitian), (:_isposdef, :isposdef))
    @eval begin
        $_prop(A::AbstractVector) = length(A) == 1 && $prop(first(A))
        $_prop(A::Union{AbstractMatrix,AbstractQ}) = false
        $_prop(A::Union{LinearMap,Diagonal}) = $prop(A)
        LinearAlgebra.$prop(A::WrappedMap) = A.$_prop
    end
end
# isposdef is not defined for other numbers, such as quaternions
_isposdef(A::Diagonal{T}) where {T<:Number} = T <: RealOrComplex && isposdef(A)
_isposdef(A::AbstractVector{T}) where {T<:Number} =
    T <: RealOrComplex && length(A) == 1 && isposdef(first(A))
_issymmetric(A::LinearAlgebra.RealHermSymComplexSym) = issymmetric(A)
_ishermitian(A::LinearAlgebra.RealHermSymComplexHerm) = ishermitian(A)
_issymmetric(A::Union{Bidiagonal,SymTridiagonal,Tridiagonal}) = issymmetric(A)
_ishermitian(A::Union{Bidiagonal,SymTridiagonal,Tridiagonal}) = ishermitian(A)

const VecOrMatMap{T} = WrappedMap{T,<:AbstractVecOrMatOrQ}

MulStyle(A::WrappedMap) = MulStyle(A.lmap)

for f in (:transpose, :adjoint)
    @eval LinearAlgebra.$f(A::VecOrMatMap{T}) where {T} =
        WrappedMap{T}($f(A.lmap); issymmetric = A._issymmetric,
                        ishermitian = A._ishermitian, isposdef = A._isposdef)
end
# transpose is not defined for complex AbstractQs, and not unwrapped for real adjoints
const ComplexQMap = WrappedMap{<:Complex,<:AbstractQ}
LinearAlgebra.transpose(A::ComplexQMap) = TransposeMap(A)
LinearAlgebra.transpose(A::WrappedMap{<:Real,<:AbstractQ}) = adjoint(A)

Base.:(==)(A::WrappedMap, B::WrappedMap) =
    (eltype(A) == eltype(B) && A.lmap == B.lmap && A._issymmetric == B._issymmetric &&
     A._ishermitian == B._ishermitian && A._isposdef == B._isposdef)

# properties
Base.size(A::WrappedMap) = size(A.lmap)
Base.size(A::WrappedMap{<:Any,<:AbstractVector}) = (Int(length(A.lmap))::Int, 1)
Base.axes(A::WrappedMap) = axes(A.lmap)
Base.axes(A::WrappedMap{<:Any,<:AbstractVector}) = (axes(A.lmap, 1), axes(A.lmap, 2))

# multiplication with vectors, matrices & numbers
_unwrap(A::WrappedMap) = A.lmap
_unwrap(At::TransposeMap) =
    (A = At.lmap; issymmetric(A) || (isreal(A) && ishermitian(A)) ? A.lmap : transpose(A.lmap))
_unwrap(Ac::AdjointMap) = (A = Ac.lmap; ishermitian(A) ? A.lmap : adjoint(A.lmap))

for In in (AbstractVector, AbstractMatrix, Number)
    for Typ in (WrappedMap, TransposeMap{<:Any,<:WrappedMap}, AdjointMap{<:Any,<:WrappedMap})
        @eval begin
            _unsafe_mul!(y, A::$Typ, x::$In) = _unsafe_mul!(y, _unwrap(A), x)
            _unsafe_mul!(y, A::$Typ, x::$In, α, β) = _unsafe_mul!(y, _unwrap(A), x, α, β)
        end
    end
    # transpose(Q) == conj(Q')
    @eval begin
        _unsafe_mul!(y, At::TransposeMap{<:Any,<:ComplexQMap}, x::$In) =
            _unsafe_mul!(y, AdjointMap(TransposeMap(adjoint(At.lmap))), x)
        _unsafe_mul!(y, At::TransposeMap{<:Any,<:ComplexQMap}, x::$In, α, β) =
            _unsafe_mul!(y, AdjointMap(TransposeMap(adjoint(At.lmap))), x, α, β)
    end
end

# scaling doesn't require storage, in contrast to adding to the output
const TriangularMap{T} = WrappedMap{T,<:LinearAlgebra.UpperOrLowerTriangular}
for In in (:AbstractVector, :AbstractMatrix)
    @eval function _unsafe_mul!(y, A::TriangularMap, x::$In, α, β)
        (iszero(β) && !iszero(α)) || return _unsafe_mul!(y, _unwrap(A), x, α, β)
        _unsafe_mul!(y, A, x)
        return isone(α) ? y : rmul!(y, α)
    end
end

# combine LinearMap and Matrix objects: linear combinations and map composition
Base.:(+)(A₁::LinearMap, A₂::Union{AbstractMatrix,AbstractQ}) = +(A₁, WrappedMap(A₂))
Base.:(+)(A₁::Union{AbstractMatrix,AbstractQ}, A₂::LinearMap) = +(WrappedMap(A₁), A₂)
Base.:(-)(A₁::LinearMap, A₂::Union{AbstractMatrix,AbstractQ}) = -(A₁, WrappedMap(A₂))
Base.:(-)(A₁::Union{AbstractMatrix,AbstractQ}, A₂::LinearMap) = -(WrappedMap(A₁), A₂)

"""
    *(A::LinearMap, X::Union{AbstractMatrix,AbstractQ})::CompositeMap

Return the `CompositeMap` `A*LinearMap(X)`, interpreting the matrix `X` as a linear
operator, rather than a collection of column vectors. To compute the action of `A` on each
column of `X`, call `Matrix(A*X)` or use the in-place multiplication `mul!(Y, A, X[, α, β])`
with an appropriately sized, preallocated matrix `Y`.

## Examples
```jldoctest; setup=(using LinearMaps)
julia> A=LinearMap([1.0 2.0; 3.0 4.0]); X=[1.0 1.0; 1.0 1.0];

julia> A*X isa LinearMaps.CompositeMap
true
```
"""
Base.:(*)(A₁::LinearMap, A₂::Union{AbstractMatrix,AbstractQ}) = *(A₁, WrappedMap(A₂))

"""
    *(X::Union{AbstractMatrix,AbstractQ}, A::LinearMap)::CompositeMap

Return the `CompositeMap` `LinearMap(X)*A`, interpreting the matrix `X` as a linear
operator. To compute the right-action of `A` on each row of `X`, call `Matrix(X*A)`
or `mul!(Y, X, A)` for the in-place version.

## Examples
```jldoctest; setup=(using LinearMaps)
julia> X=[1.0 1.0; 1.0 1.0]; A=LinearMap([1.0 2.0; 3.0 4.0]);

julia> X*A isa LinearMaps.CompositeMap
true
```
"""
Base.:(*)(A₁::Union{AbstractMatrix,AbstractQ}, A₂::LinearMap) = *(WrappedMap(A₁), A₂)
