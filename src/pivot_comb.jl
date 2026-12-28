"""
    x = pivot_comb(A, b; ...)

Solves non-negative least-squares problem by block principal pivoting method
with combinatorial grouping of least-squares problems. Algorithm 2 described
in Kim & Park (2011).

Optional arguments:
* `tol`: absolute tolerance for dual feasibility; default: `1e-8`
* `max_iter`: maximum number of pivot passes before throwing; default: `30*size(A,2)`
* `P!`: initial guess of passive set; default: `falses(size(A,2), size(B,2))`
Alert: this optional argument, if provided, is mutated to become the final passive set.

References:
    J. Kim and H. Park, Fast nonnegative matrix factorization: An
    active-set-like method and comparisons, SIAM J. Sci. Comput., 33 (2011),
    pp. 3261–3281.
"""
function pivot_comb(
    A,
    B::AbstractMatrix{T};
    tol::Real=1e-8,
    max_iter::Integer=30*size(A,2),
    P!::AbstractMatrix{Bool} = falses(size(A,2), size(B,2)),
) where {T}
    _check_pivot_options(tol, max_iter)

    size(P!) == (size(A,2), size(B,2)) || throw(DimensionMismatch("invalid passive mask size"))

    AtA = A'*A
    AtB = A'*B

    # dimensions, initialize solution
    q,r = size(AtB)
    X = zeros(T, q,r) # primal variables
#   Y = -AtB       # dual variables

    # parameters for swapping
    best = fill(q + 1, r)
    stalled = zeros(Int, r)

    # Store indices for the passive set, P
    #    we want Y[P] == 0, X[P] >= 0
    #    we want X[~P]== 0, Y[~P] >= 0
#   P = zeros(Bool,q,r) # initialized above

    # Update primal and dual variables
    Y = Matrix{eltype(AtB)}(undef, q, r)
    if any(P!)
        cssls!(AtA, AtB, X, P!)
        mul!(Y, AtA, X)
        Y .-= AtB
    else
        @. Y = -AtB
    end

    # identify infeasible columns of X
    infeasible_cols = Array{Bool}(undef,size(X,2))

    V = falses(q, r)
    for j in 1:r
        nV = @views _pivot_violations!(V[:,j], P![:,j], X[:,j], Y[:,j], AtA, AtB[:,j], tol; gram=true)
        infeasible_cols[j] = nV > 0
    end

    iter = 0
    while any(infeasible_cols)
        iter >= max_iter && error("pivot_comb failed to converge within max_iter=$max_iter pivot passes")
        iter += 1

        for j in 1:r
            infeasible_cols[j] || continue
            v = view(V, :, j)
            best[j], stalled[j] = _swap_pivot!(view(P!, :, j), v, count(v),
                                               best[j], stalled[j], view(X, :, j), view(Y, :, j))
        end

        # Update primal and dual variables
        cssls!(AtA, AtB, X, P!) # overwrite X[P]
        X[(!).(P!)] .= 0.0
        for j in 1:r
            infeasible_cols[j] || continue
            y = view(Y, :, j)
            mul!(y, AtA, view(X, :, j))
            y .-= view(AtB, :, j)
            nV = @views _pivot_violations!(V[:,j], P![:,j], X[:,j], y, AtA, AtB[:,j], tol;
                                            gram=true, stalled=stalled[j])
            infeasible_cols[j] = nV > 0
        end
    end

    X[(!).(P!)] .= 0.0
    return X
end
