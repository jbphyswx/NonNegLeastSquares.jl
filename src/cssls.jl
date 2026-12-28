"""
    cssls!(G, C, X, P, pending=axes(P, 2))

Solve the restricted Gram systems for the pending columns of X.
Columns with identical passive sets share one factorization.
Inactive entries of updated columns are reset to zero.

References:
	J. Kim and H. Park, Fast nonnegative matrix factorization: An
	active-set-like method and comparisons, SIAM J. Sci. Comput., 33 (2011),
	pp. 3261–3281.

	M. H. Van Benthem and M. R. Keenan, Fast algorithm for the solution of
	large-scale non-negativity-constrained least squares problems. J.
	Chemometrics 2004; 18: 441-450
"""
function cssls!(G, C, X, P, pending=axes(P, 2))
    groups = Dict{BitVector, Vector{Int}}()
    for j in pending
        fill!(view(X, :, j), zero(eltype(X)))
        # Own the key. The caller updates P in place between passes.
        mask = BitVector(view(P, :, j))
        if any(mask)
            push!(get!(Vector{Int}, groups, mask), j)
        end
    end
    for (mask, columns) in groups
        rows = findall(mask)
        X[rows, columns] = _solve_gram(G[rows, rows], C[rows, columns])
    end
    return X
end
