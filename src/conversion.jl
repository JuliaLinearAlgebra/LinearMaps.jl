# Matrix: create matrix representation of LinearMap
function Base.Matrix{T}(A::LinearMap) where {T}
    mat = Matrix{T}(undef, size(A))
    _unsafe_mul!(mat, A, true)
end

function Base.AbstractMatrix{T}(A::LinearMap) where {T}
    mat = similar(Array{T}, axes(A))
    _unsafe_mul!(mat, A, true)
end

Base.Matrix(A::LinearMap{T}) where {T} = Matrix{T}(A)
Base.AbstractMatrix(A::LinearMap{T}) where {T} = AbstractMatrix{T}(A)

Base.Array(A::LinearMap) = Matrix(A)
Base.convert(::Type{T}, A::LinearMap) where {T<:Matrix} = T(A)
Base.convert(::Type{Array}, A::LinearMap) = convert(Matrix, A)
# Base.convert(::Type{AbstractMatrix}, A::LinearMap) = convert(Matrix, A)
Base.convert(::Type{AbstractMatrix}, A::LinearMap) = AbstractMatrix(A)
Base.convert(::Type{AbstractArray}, A::LinearMap) = convert(AbstractMatrix, A)

# special cases

# UniformScalingMap
Base.convert(::Type{AbstractMatrix}, J::UniformScalingMap) = Diagonal(fill(J.λ, J.M))

# WrappedMap
Base.Matrix{T}(A::WrappedMap) where {T} = Matrix{T}(A.lmap)
Base.convert(::Type{T}, A::WrappedMap) where {T<:Matrix} = convert(T, A.lmap)
Base.Matrix{T}(A::VectorMap) where {T} = copyto!(Matrix{eltype(T)}(undef, size(A)), A.lmap)
Base.convert(::Type{T}, A::VectorMap) where {T<:Matrix} = T(A)
Base.convert(::Type{AbstractMatrix}, A::WrappedMap) = convert(AbstractMatrix, A.lmap)
Base.convert(::Type{AbstractMatrix}, A::VectorMap) = reshape(A.lmap, size(A))
# Matrix(Q) has fewer columns than Q if the factorized matrix has more rows than columns
Base.Matrix{T}(A::WrappedMap{<:Any,<:AbstractQ}) where {T} =
    convert(Matrix{T}, copyto!(Matrix{eltype(A.lmap)}(undef, size(A)), A.lmap))
Base.convert(::Type{T}, A::WrappedMap{<:Any,<:AbstractQ}) where {T<:Matrix} = T(A)
Base.convert(::Type{AbstractMatrix}, A::WrappedMap{<:Any,<:AbstractQ}) = Matrix(A)

# TransposeMap & AdjointMap
for (T, t) in ((AdjointMap, adjoint), (TransposeMap, transpose))
    @eval Base.convert(::Type{AbstractMatrix}, A::$T) = $t(convert(AbstractMatrix, A.lmap))
end

# ScaledMap
Base.convert(::Type{AbstractMatrix}, A::ScaledMap{<:Any,<:Any,<:VecOrMatMap}) =
    A.λ * convert(AbstractMatrix, A.lmap)

# CompositeMap
function Base.Matrix{T}(AB::CompositeMap{<:Any, <:Tuple{VecOrMatMap, LinearMap}}) where {T}
    B, A = AB.maps
    require_one_based_indexing(B)
    Y = Matrix{T}(undef, size(AB))
    MB = B.lmap isa AbstractQ ? Matrix(B) : B.lmap # AbstractQs don't support eachcol
    x = similar(MB, size(B, 1)) # A may alter its input
    for (yi, bi) in zip(eachcol(Y), eachcol(MB))
        _unsafe_mul!(yi, A, copyto!(x, bi))
    end
    return Y
end
# products with row vectors may be scalars or not defined
_matrix_or_scalar(A::VecOrMatMap) =
    A.lmap isa LinearAlgebra.AdjOrTransAbsVec ? Matrix(A) : convert(AbstractMatrix, A)
_matrix_or_scalar(J::UniformScalingMap) = J.λ
function Base.convert(::Type{AbstractMatrix},
        AB::Union{CompositeMap{<:Any,<:Tuple{VecOrMatMap,VecOrMatMap}},
                  CompositeMap{<:Any,<:Tuple{VecOrMatMap,UniformScalingMap}},
                  CompositeMap{<:Any,<:Tuple{UniformScalingMap,VecOrMatMap}}})
    B, A = AB.maps
    return _matrix_or_scalar(A) * _matrix_or_scalar(B)
end
function Base.Matrix{T}(AB::CompositeMap{<:Any, <:Tuple{VecOrMatMap, VecOrMatMap}}) where {T}
    B, A = AB.maps
    return mul!(Matrix{T}(undef, size(AB)), A.lmap, B.lmap)
end
function Base.Matrix{T}(λA::CompositeMap{<:Any, <:Tuple{VecOrMatMap, UniformScalingMap}}) where {T}
    A, J = λA.maps
    return mul!(Matrix{T}(undef, size(λA)), J.λ, A.lmap)
end
function Base.Matrix{T}(Aλ::CompositeMap{<:Any, <:Tuple{UniformScalingMap, VecOrMatMap}}) where {T}
    J, A = Aλ.maps
    return mul!(Matrix{T}(undef, size(Aλ)), A.lmap, J.λ)
end

# KroneckerMap & KroneckerSumMap
Base.Matrix{T}(A::KroneckerMap) where {T} = foldl(kron, map(L -> convert(Matrix{T}, L), A.maps))
Base.convert(::Type{AbstractMatrix}, A::KroneckerMap) =
    foldl(kron, map(L -> convert(AbstractMatrix, L), A.maps))

function Base.Matrix{T}(L::KroneckerSumMap) where {T}
    A, B = L.maps
    IA = Diagonal(ones(Bool, size(A, 1)))
    IB = Diagonal(ones(Bool, size(B, 1)))
    return kron(Matrix{T}(A), IB) + kron(IA, Matrix{T}(B))
end
function Base.convert(::Type{AbstractMatrix}, L::KroneckerSumMap)
    A, B = L.maps
    IA = Diagonal(ones(Bool, size(A, 1)))
    IB = Diagonal(ones(Bool, size(B, 1)))
    return kron(convert(AbstractMatrix, A), IB) + kron(IA, convert(AbstractMatrix, B))
end

# FillMap
Base.Matrix{T}(A::FillMap) where {T} = fill(T(A.λ), size(A))
