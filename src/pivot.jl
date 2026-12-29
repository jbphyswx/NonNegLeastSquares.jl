"""
x = pivot(A, b; ...)

Solves non-negative least-squares problem by block principal pivoting method
(Algorithm 1) described in Kim & Park (2011).

Optional arguments:
    tol: absolute tolerance for dual feasibility
    max_iter: maximum number of pivot passes before throwing

References:
    J. Kim and H. Park, Fast nonnegative matrix factorization: An
    active-set-like method and comparisons, SIAM J. Sci. Comput., 33 (2011),
    pp. 3261–3281.
"""
function pivot(A, b::AbstractVector; tol::Real=1e-8, max_iter::Integer=30*size(A, 2))
    _check_pivot_options(tol, max_iter)
    return _pivot(A, b, tol, max_iter; gram=false)
end

function _check_pivot_options(tol, max_iter)
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    isfinite(tol) && tol >= 0 || throw(ArgumentError("tol must be finite and nonnegative"))
end

# Direct and cached pivoting share the same swaps and stopping rule.
function _pivot(A, b, tol, max_iter; gram)
    T = float(promote_type(eltype(A), eltype(b)))
    x = Vector{T}(undef, size(A, 2))
    return _pivot!(x, A, b, tol, max_iter; gram)
end

function _pivot!(x::AbstractVector{T}, A, b, tol, max_iter; gram) where {T}
    m, n = size(A)
    fill!(x, zero(T))
    gradient = Vector{T}(undef, n)
    if gram
        @. gradient = -b
    else
        mul!(gradient, A', b, -one(T), zero(T))
    end
    passive = falses(n)
    violations = falses(n)
    count_bad = _pivot_violations!(violations, passive, x, gradient, A, b, tol; gram)
    count_bad == 0 && return x

    # The gradient check can reuse residual storage after the product.
    residual = gram ? nothing : Vector{T}(undef, m)
    best = n + 1
    stalled = 0
    passes = 0
    while count_bad > 0
        passes >= max_iter && error("pivot failed to converge within max_iter=$max_iter pivot passes")
        passes += 1
        best, stalled = _swap_pivot!(passive, violations, count_bad, best, stalled, x, gradient)
        fill!(x, zero(T))
        if gram
            if any(passive)
                x[passive] = _solve_gram(A[passive, passive], b[passive])
            end
            mul!(gradient, A, x)
            gradient .-= b
        else
            if any(passive)
                AP = A[:, passive]
                xp = _restricted_lsq(AP, b)
                x[passive] = xp
                mul!(residual, AP, xp)
            else
                fill!(residual, zero(T))
            end
            residual .-= b
            mul!(gradient, A', residual)
        end
        count_bad = _pivot_violations!(violations, passive, x, gradient, A, b, tol; gram, residual, stalled)
    end
    return x
end

# Sparse QR accepts strided vectors. A column of a reshaped view may
# need a dense copy, which can be shared by all passes for this RHS.
_pivot_rhs(A, b) = b
_pivot_rhs(::SparseArrays.SparseMatrixCSC, b) = b isa StridedVector ? b : collect(b)

function pivot(A, B::AbstractMatrix{T}; use_parallel=true, tol::Real=1e-8,
               max_iter::Integer=30*size(A, 2)) where {T}
    X = Matrix{T}(undef, size(A, 2), size(B, 2))
    return _pivot_columns!(X, A, B, max_iter; gram=false, use_parallel, tol)
end

function _pivot_columns!(X, A, B, max_iter; gram, use_parallel, tol)
    T = float(promote_type(eltype(A), eltype(B)))
    _check_pivot_options(tol, max_iter)

    function solve_column!(i)
        b = view(B, :, i)
        rhs = gram ? b : _pivot_rhs(A, b)
        dest = view(X, :, i)
        if eltype(X) === T
            _pivot!(dest, A, rhs, tol, max_iter; gram)
        else
            x = _pivot(A, rhs, tol, max_iter; gram)
            copyto!(dest, x)
            _check_pivot_conversion(dest, x)
        end
    end

    if use_parallel && size(B, 2) > 1 && Threads.nthreads() > 1
        Threads.@threads for i in axes(X, 2)
            solve_column!(i)
        end
    else
        for i in axes(X, 2)
            solve_column!(i)
        end
    end
    return X
end

# The kernel already checked the coefficients. Narrowing can overflow.
function _check_pivot_conversion(dest, src)
    if eltype(dest) !== eltype(src) && !all(isfinite, dest)
        error("nonfinite pivot coefficients after conversion")
    end
end

# After three unsuccessful block pivots, try up to n single swaps by
# magnitude. Switch to index order if those swaps cycle.
_use_index_order(stalled, n) = stalled > 3 + n

function _swap_pivot!(passive, violations, count_bad, best, stalled, x, gradient)
    if count_bad < best
        best = count_bad
        stalled = 0
    else
        stalled += 1
    end
    if stalled > 3
        if _use_index_order(stalled, length(x))
            i = findlast(violations)
        else
            # Restore primal feasibility before choosing a descent direction.
            i = argmin(x)
            if x[i] >= 0
                i = argmin(j -> violations[j] ? gradient[j] : Inf, eachindex(x))
            end
        end
        passive[i] = !passive[i]
        return (best, stalled)
    end
    passive .= xor.(passive, violations)
    return (best, stalled)
end

# Use sparse QR for both square and rectangular passive sets.
_restricted_lsq(A::SparseArrays.SparseMatrixCSC, b) = qr(A) \ b

# Keep the square LU solve when possible. Pivoted QR can mix unrelated
# scales in the RHS when applying the orthogonal transformations.
function _restricted_lsq(A, b)
    if A isa StridedMatrix && size(A, 1) == size(A, 2)
        F = lu(A; check=false)
        return issuccess(F) ? F \ b : qr(A, ColumnNorm()) \ b
    end
    return A \ b
end

# A restricted solve sets the passive gradient to zero in exact arithmetic.
# Only a negative coefficient can remove a passive variable. For a fixed
# coefficient, allow for cancellation in its gradient before admitting it.
function _pivot_violations!(V, P, x, gradient, A, b, tol; gram=false, residual=nothing, stalled=0)
    if !any(P)
        all(isfinite, gradient) || error("nonfinite pivot gradient")
        @. V = gradient < -tol
        return count(V)
    end

    # Leave a small margin for rounding in the restricted solve and
    # subsequent products. This is a local estimate, not an error bound.
    roundoff = 16 * eps(float(eltype(x)))
    scale = gram ? x : nothing
    for i in eachindex(x)
        isfinite(x[i]) && isfinite(gradient[i]) || error("nonfinite pivot solution or gradient")
        if P[i]
            V[i] = x[i] < 0
        elseif gradient[i] >= -tol
            V[i] = false
        else
            # Estimate the size of the terms in A'*(A*x - b) or G*x - c
            # for this coordinate. Unrelated large columns must not mask it.
            if isnothing(scale)
                scale = _row_scale!(residual, A, x, b)
            end
            if gram
                magnitude = _gram_scale(A, x, i, stalled) + abs(b[i])
            else
                magnitude = _abs_dot(A, i, scale)
            end
            isfinite(magnitude) || error("nonfinite pivot gradient scale")
            V[i] = -gradient[i] > tol + roundoff * magnitude
        end
    end
    return count(V)
end

function _gram_scale(G, x, i, stalled)
    if !_use_index_order(stalled, length(x))
        return _abs_dot(G, i, x)
    end

    # A small G[i,j] can itself be a cancellation in A[:,i]' * A[:,j].
    # On a persistent stall, bound the absolute products by the two
    # column norms (Cauchy–Schwarz). Their squares are on the diagonal.
    scale = zero(eltype(x))
    for j in eachindex(x)
        iszero(x[j]) && continue
        scale += sqrt(G[j,j]) * abs(x[j])
    end
    return sqrt(G[i,i]) * scale
end

function _row_scale!(scale, A, x, b)
    @. scale = abs(b)
    for j in eachindex(x)
        iszero(x[j]) && continue
        for (i, value) in _column_entries(A, j)
            scale[i] += abs(value) * abs(x[j])
        end
    end
    return scale
end

function _abs_dot(A, j, v)
    result = zero(promote_type(eltype(A), eltype(v)))
    for (i, value) in _column_entries(A, j)
        result += abs(value) * abs(v[i])
    end
    return result
end

_column_entries(A, j) = pairs(view(A, :, j))

function _column_entries(A::SparseArrays.SparseMatrixCSC, j)
    indices = SparseArrays.nzrange(A, j)
    rows = view(SparseArrays.rowvals(A), indices)
    values = view(SparseArrays.nonzeros(A), indices)
    return zip(rows, values)
end
