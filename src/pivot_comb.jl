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

    G, C = A' * A, A' * B
    n, k = size(C)
    X = zeros(eltype(C), n, k)
    gradient = Vector{eltype(C)}(undef, n)
    violations = falses(n)
    best = fill(n + 1, k)
    stalled = zeros(Int, k)
    pending = collect(1:k)

    # The initial mask may be a warm start. An empty mask gives X = 0.
    passes = 0
    while !isempty(pending)
        if passes > 0 || any(P!)
            cssls!(G, C, X, P!, pending)
        end

        # Compact the list in place. Finished columns keep their solution.
        remaining = 0
        for j in pending
            x = view(X, :, j)
            c = view(C, :, j)
            passive = view(P!, :, j)
            if any(passive)
                mul!(gradient, G, x)
                gradient .-= c
            else
                @. gradient = -c
            end
            count_bad = _pivot_violations!(violations, passive, x, gradient, G, c, tol;
                                            gram=true, stalled=stalled[j])
            count_bad == 0 && continue
            passes >= max_iter && error("pivot_comb failed to converge within max_iter=$max_iter pivot passes")
            best[j], stalled[j] = _swap_pivot!(passive, violations, count_bad,
                                               best[j], stalled[j], x, gradient)
            remaining += 1
            pending[remaining] = j
        end
        resize!(pending, remaining)
        passes += 1
    end

    result = convert(Matrix{T}, X)
    _check_pivot_conversion(result, X)
    return result
end
