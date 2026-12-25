module LinearMapsSparseArraysExt

import SparseArrays: sparse, blockdiag, SparseMatrixCSC
using SparseArrays: AbstractSparseMatrix

using LinearAlgebra, LinearMaps
import LinearMaps: _issymmetric, _ishermitian
using LinearMaps: WrappedMap, CompositeMap, LinearCombination, ScaledMap, UniformScalingMap,
    AdjointMap, TransposeMap, BlockMap, BlockDiagonalMap, KroneckerMap, KroneckerSumMap,
    VecOrMatMap, AbstractVecOrMatOrQ, MapOrVecOrMat
using LinearMaps: convert_to_lmaps, _tail, _unsafe_mul!

_issymmetric(A::AbstractSparseMatrix) = issymmetric(A)
_ishermitian(A::AbstractSparseMatrix) = ishermitian(A)

# blockdiagonal concatenation via extension of blockdiag

"""
    blockdiag(As::Union{LinearMap,AbstractVecOrMatOrQ}...)::BlockDiagonalMap

Construct a (lazy) representation of the diagonal concatenation of the arguments.
To avoid fallback to the generic `blockdiag`, there must be a `LinearMap`
object among the first 8 arguments.
"""
blockdiag

for k in 1:8 # is 8 sufficient?
    Is = ntuple(n->:($(Symbol(:A, n))::AbstractVecOrMatOrQ), Val(k-1))
    # yields (:A1, :A2, :A3, ..., :A(k-1))
    L = :($(Symbol(:A, k))::LinearMap)
    # yields :Ak
    mapargs = ntuple(n ->:($(Symbol(:A, n))), Val(k-1))
    # yields (:LinearMap(A1), :LinearMap(A2), ..., :LinearMap(A(k-1)))

    @eval function blockdiag($(Is...), $L, As::MapOrVecOrMat...)
        return BlockDiagonalMap(convert_to_lmaps($(mapargs...))...,
                                $(Symbol(:A, k)),
                                convert_to_lmaps(As...)...)
    end
end

# conversion to sparse arrays
# sparse: create sparse matrix representation of LinearMap
function sparse(A::LinearMap{T}) where {T}
    M, N = size(A)
    rowind = Int[]
    nzval = T[]
    colptr = Vector{Int}(undef, N+1)
    v = fill(zero(T), N)
    Av = Vector{T}(undef, M)

    @inbounds for i in eachindex(v)
        v[i] = one(T)
        _unsafe_mul!(Av, A, v)
        js = findall(!iszero, Av)
        colptr[i] = length(nzval) + 1
        if length(js) > 0
            append!(rowind, js)
            append!(nzval, Av[js])
        end
        fill!(v, zero(T)) # A may have altered v
    end
    colptr[N+1] = length(nzval) + 1

    return SparseMatrixCSC(M, N, colptr, rowind, nzval)
end
Base.convert(::Type{SparseMatrixCSC}, A::LinearMap) = sparse(A)
SparseMatrixCSC(A::LinearMap) = sparse(A)

sparse(A::VecOrMatMap) = convert(SparseMatrixCSC, convert(AbstractMatrix, A))
sparse(A::WrappedMap) = sparse(A.lmap)
sparse(J::UniformScalingMap) = sparse(Diagonal(fill(J.λ, J.M)))
sparse(A::ScaledMap) = A.λ * sparse(A.lmap)
sparse(A::AdjointMap) = copy(adjoint(sparse(A.lmap)))
sparse(A::TransposeMap) = copy(transpose(sparse(A.lmap)))
sparse(A::LinearCombination) = mapreduce(sparse, +, A.maps)
# multiply by the scaling factors of UniformScalingMaps instead of by diagonal matrices
_sparse(A::VecOrMatMap) = sparse(A)
_sparse(J::UniformScalingMap) = J.λ
function sparse(A::CompositeMap{<:Any, <:Tuple{Vararg{Union{VecOrMatMap,UniformScalingMap}}}})
    S = mapfoldl(_sparse, (B, A) -> A * B, A.maps)
    return S isa Number ? sparse(UniformScalingMap(S, size(A, 1))) : S
end
function sparse(A::BlockMap)
    return hvcat(
        A.rows,
        convert(SparseMatrixCSC, first(A.maps)),
        convert.(AbstractArray, _tail(A.maps))...
    )
end
function sparse(A::BlockDiagonalMap)
    return blockdiag(convert.(SparseMatrixCSC, A.maps)...)
end
Base.convert(::Type{AbstractMatrix}, A::BlockDiagonalMap) = sparse(A)
function sparse(A::KroneckerMap)
    return foldl(kron, map(L -> sparse(convert(AbstractMatrix, L)), A.maps))
end
function sparse(L::KroneckerSumMap)
    A, B = L.maps
    IA = sparse(Diagonal(ones(Bool, size(A, 1))))
    IB = sparse(Diagonal(ones(Bool, size(B, 1))))
    return kron(sparse(A), IB) + kron(IA, sparse(B))
end

end # module LinearMapsSparseArraysExt
