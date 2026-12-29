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
    tol::Real = (real(T) <: AbstractFloat) ? 10^floor(log10(eps(real(T))^0.5)) : 1e-8,
    max_iter::Integer=30 * size(AtA,2),
) where {T}
    _check_pivot_options(tol, max_iter)

    # dimensions, initialize solution
    q = size(AtA,1)

    x = zeros(T, q) # primal variables
    y = -Atb # dual variables

    # parameters for swapping
    α = 3
    β = q+1

    # Store indices for the passive set, P
    #    we want Y[P] == 0, X[P] >= 0
    #    we want X[~P]== 0, Y[~P] >= 0
    P = falses(q)

    V = falses(q)
    nV = _pivot_violations!(V, P, x, y, AtA, Atb, tol; gram=true)

    iter = 0
    while nV > 0
        iter >= max_iter && error("pivot_cache failed to converge within max_iter=$max_iter pivot passes")
        iter += 1

        if nV < β
            # infeasible variables decreased
            β = nV  # store number of infeasible variables
            α = 3   # reset α
        else
            # infeasible variables stayed the same or increased
            if α >= 1
                α = α-1 # tolerate increases for α cycles
            else
                # backup rule
                i = findlast(V)
                if i !== nothing
                    V = falses(q)
                    V[i] = true
                else
                    error("V had no true values")
                end
            end
        end

        # update passive set
        #     P & ~V removes infeasible variables from P
        #     V & ~P  moves infeasible variables in ~P to P
        @. P = (P & !V) | (V & !P)

        # update primal/dual variables
        fill!(x, zero(T))
        if any(P)
            x[P] = _solve_gram(AtA[P,P], Atb[P])
        end
        mul!(y, AtA, x)
        y .-= Atb
        nV = _pivot_violations!(V, P, x, y, AtA, Atb, tol; gram=true)
    end

    return x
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
    kwargs...
) where {T}
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))

    n = size(A,2)
    k = size(B,2)

    if gram
        # A,B are actually Gram matrices
        AtA = A
        AtB = B
    else
        # cache matrix computations
        AtA = A'*A
        AtB = A'*B
    end

    # compute result for each column
    X = Array{T}(undef,n,k)
    if use_parallel && k > 1 && Threads.nthreads() > 1
        let AtA = AtA, AtB = AtB     # julia#15276
            Threads.@threads for i = 1:k
                X[:,i] = pivot_cache(AtA, AtB[:,i]; max_iter, kwargs...)
            end
        end
    else
        for i = 1:k
            X[:,i] = pivot_cache(AtA, AtB[:,i]; max_iter, kwargs...)
        end
    end

    return X
end
