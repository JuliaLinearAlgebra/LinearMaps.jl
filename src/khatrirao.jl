struct KhatriRaoMap{T,A<:Tuple{MapOrVecOrMat,MapOrVecOrMat}} <: LinearMap{T}
    maps::A
    function KhatriRaoMap{T,As}(maps::As) where {T,As<:Tuple{MapOrVecOrMat,MapOrVecOrMat}}
        @assert promote_type(T, map(eltype, maps)...) == T  lazy"eltype $(promote_type(map(eltype, maps)...)) cannot be promoted to $T in KhatriRaoMap constructor"
        @inbounds size(maps[1], 2) == size(maps[2], 2) || throw(ArgumentError("matrices need equal number of columns"))
        new{T,As}(maps)
    end
end
KhatriRaoMap{T}(maps::As) where {T, As} = KhatriRaoMap{T, As}(maps)

"""
    khatrirao(A::MapOrVecOrMat, B::MapOrVecOrMat) -> KhatriRaoMap

Construct a lazy representation of the Khatri-Rao (or column-wise Kronecker) product of two
maps or arrays `A` and `B`. For the application to vectors, the transpose action of `A` on
vectors needs to be defined. The element types of `A` and `B` are assumed to commute, so
quaternions, for instance, are not supported.
"""
khatrirao(A::MapOrVecOrMat, B::MapOrVecOrMat) =
    KhatriRaoMap{Base.promote_op(*, eltype(A), eltype(B))}((A, B))

struct FaceSplittingMap{T,A<:Tuple{AbstractMatrix,AbstractMatrix}} <: LinearMap{T}
    maps::A
    function FaceSplittingMap{T,As}(maps::As) where {T,As<:Tuple{AbstractMatrix,AbstractMatrix}}
        @assert promote_type(T, map(eltype, maps)...) == T  lazy"eltype $(promote_type(map(eltype, maps)...)) cannot be promoted to $T in FaceSplittingMap constructor"
        @inbounds size(maps[1], 1) == size(maps[2], 1) || throw(ArgumentError(lazy"matrices need equal number of rows, got $(size(maps[1], 1)) and $(size(maps[2], 1))"))
        new{T,As}(maps)
    end
end
FaceSplittingMap{T}(maps::As) where {T, As} = FaceSplittingMap{T, As}(maps)

"""
    facesplitting(A::AbstractMatrix, B::AbstractMatrix) -> FaceSplittingMap

Construct a lazy representation of the face-splitting (or row-wise Kronecker) product of
two matrices `A` and `B`.
"""
facesplitting(A::AbstractMatrix, B::AbstractMatrix) =
    FaceSplittingMap{Base.promote_op(*, eltype(A), eltype(B))}((A, B))

Base.size(K::KhatriRaoMap) = ((A, B) = K.maps; (size(A, 1) * size(B, 1), size(A, 2)))
Base.size(K::FaceSplittingMap) = ((A, B) = K.maps; (size(A, 1), size(A, 2) * size(B, 2)))
Base.adjoint(K::KhatriRaoMap) = facesplitting(map(adjoint, K.maps)...)
Base.adjoint(K::FaceSplittingMap) = khatrirao(map(adjoint, K.maps)...)
Base.transpose(K::KhatriRaoMap) = facesplitting(map(transpose, K.maps)...)
Base.transpose(K::FaceSplittingMap) = khatrirao(map(transpose, K.maps)...)

LinearMaps.MulStyle(::Union{KhatriRaoMap,FaceSplittingMap}) = FiveArg()

_unsafe_mul!(y, K::Union{KhatriRaoMap,FaceSplittingMap}, x::AbstractVector) =
    _unsafe_mul!(y, K, x, true, false)
function _unsafe_mul!(y, K::KhatriRaoMap, x::AbstractVector, α, β)
    A, B = K.maps
    Y = reshape(y, (size(B, 1), size(A, 1)))
    if size(B, 1) <= size(A, 1)
        mul!(Y, convert(Matrix, B * Diagonal(x)), transpose(A), α, β)
    else
        mul!(Y, B, transpose(convert(Matrix, A * transpose(Diagonal(x)))), α, β)
    end
    return y
end
function _unsafe_mul!(y, K::FaceSplittingMap, x::AbstractVector, α, β)
    A, B = K.maps
    Z = B * reshape(x, (size(B, 2), size(A, 2)))
    LinearAlgebra._rmul_or_fill!(y, β)
    @inbounds for i in axes(A, 2)
        @simd for m in eachindex(y)
            y[m] += A[m,i] * Z[m,i] * α
        end
    end
    return y
end
