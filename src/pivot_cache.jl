_cached_tol(::Type{T}) where {T} =
    real(T) <: AbstractFloat ? 10^floor(log10(sqrt(eps(real(T))))) : 1e-8

"""
    x = pivot_cache(A, b; ...)

Solve non-negative least-squares problem by block principal pivoting method
(Algorithm 1) described in Kim & Park (2011).

Optional arguments:
* `tol` absolute tolerance for dual feasibility;
 default for `AbstractFloat` types is `10^floor(log10(eps(T)^0.5))`,
 which is `1e-8` for `Float64`, otherwise reverts to `1e-8`.
* `max_iter` maximum number of pivot passes before throwing, default `30 * size(A,2)`

References:
    J. Kim and H. Park, Fast nonnegative matrix factorization: An
    active-set-like method and comparisons, SIAM J. Sci. Comput., 33 (2011),
    pp. 3261–3281. https://doi.org/10.1137/110821172
"""
function pivot_cache(
    AtA,
    Atb::AbstractVector{T};
    tol::Real = _cached_tol(T),
    max_iter::Integer=30 * size(AtA,2),
) where {T}
    _check_pivot_options(tol, max_iter)
    return _pivot(AtA, Atb, tol, max_iter; gram=true)
end

_solve_gram(G::SparseArrays.SparseMatrixCSC, c) = qr(G) \ convert(Array, c)

# Cholesky respects differences in column scale. If the Gram block is
# singular, use pivoted QR to solve it without forming a pseudoinverse.
function _solve_gram(G, c)
    F = cholesky(Symmetric(G); check=false)
    return issuccess(F) ? F \ c : qr(G, ColumnNorm()) \ c
end

# if multiple right hand sides are provided, solve each problem separately.
function pivot_cache(
    A,
    B::AbstractMatrix{T};
    gram::Bool = false,
    use_parallel::Bool = true,
    max_iter::Integer=30*size(A,2),
    tol::Real=_cached_tol(gram ? T : promote_type(eltype(A), T)),
) where {T}
    G, C = gram ? (A, B) : (A' * A, A' * B)
    X = Matrix{T}(undef, size(G, 2), size(C, 2))
    return _pivot_columns!(X, G, C, max_iter; gram=true, use_parallel, tol)
end
