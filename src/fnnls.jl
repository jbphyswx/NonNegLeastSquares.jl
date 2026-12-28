"""
    x = fnnls(AtA, Atb; ...)

Returns `x` that solves `A*x = b` in the least-squares sense, subject to `x >=0`.
The inputs are the cross-products `AtA = A'*A` and `Atb = A'*b`.
Uses the modified active set method of Bro and De Jong (1997).

Optional arguments:
* `tol`: dual threshold for adding a variable to the passive set
* `max_iter`: maximum number of corrections before returning the feasible iterate

References:
    Bro R, De Jong S. A fast non-negativitity-constrained least squares
    algorithm. Journal of Chemometrics. 11, 393–401 (1997)
"""
function fnnls(AtA,
               Atb::AbstractVector{T};
               tol::Real=1e-8,
               max_iter::Integer=30*size(AtA,2)) where {T}

    n = size(AtA,1)
    x = zeros(T, n)
    s = zeros(T, n)

    isfinite(tol) && tol >= 0 || throw(ArgumentError("tol must be finite and nonnegative"))
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    P = falses(n)
    w = copy(Atb)
    corrections = 0
    while corrections < max_iter
        entering = 0
        best = tol
        for i in eachindex(w)
            if !P[i] && w[i] > best
                best = w[i]
                entering = i
            end
        end
        entering == 0 && break
        P[entering] = true

        while true
            fill!(s, zero(T))
            if any(P)
                s[P] = AtA[P,P] \ Atb[P]
            end
            # The dual tolerance controls entry. A step to the boundary is
            # needed only for a genuinely nonpositive trial coefficient.
            blocker = 0
            step = one(T)
            for i in eachindex(s)
                if P[i] && s[i] <= 0
                    ratio = iszero(x[i]) ? zero(T) : x[i] / (x[i] - s[i])
                    if ratio <= step
                        step = ratio
                        blocker = i
                    end
                end
            end
            blocker == 0 && break
            corrections >= max_iter && return x
            corrections += 1

            # Remove the limiting variable exactly, even when tol is zero.
            for i in eachindex(x)
                P[i] || continue
                x[i] += step * (s[i] - x[i])
                if i == blocker || x[i] <= 0
                    x[i] = zero(T)
                    P[i] = false
                end
            end
        end
        copyto!(x, s)
        mul!(w, AtA, x)
        @. w = Atb - w
    end
    return x
end

function fnnls(A,
               B::AbstractMatrix;
               gram::Bool = false,
               use_parallel::Bool = true,
               kwargs...)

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

    X = Array{eltype(B)}(undef,n,k)
    if use_parallel && k > 1 && Threads.nthreads() > 1
        let AtB = AtB, AtA = AtA    # julia#15276
            Threads.@threads for i = 1:k
                X[:,i] = fnnls(AtA, AtB[:,i]; kwargs...)
            end
        end
    else
        for i = 1:k
            X[:,i] = fnnls(AtA, AtB[:,i]; kwargs...)
        end
    end

    return X
end
