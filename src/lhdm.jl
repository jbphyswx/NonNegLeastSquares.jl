module LHDM

using LinearAlgebra: mul!, norm

export lhdm,
       lhdm!,
       LHDMWorkspace,
       load!

import ..NNLS: construct_householder!, apply_householder!,
               orthogonal_rotmat, solve_triangular_system!, _check_buffers, _load!, _dual!

"""
    LHDMWorkspace{T,TI}(m, n)
    LHDMWorkspace(A, b, TI=Int)
    LHDMWorkspace(QA, Qb, u, x, w, zz, idx, I)

Allocate reusable dense storage, optionally loading a copy of `A` and `b`.
The eight-buffer form uses the supplied writable arrays directly. For an
`m × n` matrix, `Qb`, `zz` and `I` have length `m`, and `u`, `x`, `w` and
`idx` have length `n`. Use separate one-based buffers of the same vector
type for each group of floating-point vectors of a given length.
"""
mutable struct LHDMWorkspace{T, TI<:Integer, M<:AbstractMatrix{T},
                             VM<:AbstractVector{T}, VN<:AbstractVector{T},
                             IN<:AbstractVector{TI}, IM<:AbstractVector{TI}}
    QA::M
    const Qb::VM
    const u::VN
    const x::VN
    const w::VN
    const zz::VM
    const idx::IN
    const I::IM
    rnorm::T
    mode::TI
    nsetp::TI
end

const DenseLHDMWorkspace{T,TI} =
    LHDMWorkspace{T,TI,Matrix{T},Vector{T},Vector{T},Vector{TI},Vector{TI}}

LHDMWorkspace{T,TI}(QA, Qb, u, x, w, zz, idx, I, rnorm, mode, nsetp) where {T,TI<:Integer} =
    DenseLHDMWorkspace{T,TI}(QA, Qb, u, x, w, zz, idx, I, rnorm, mode, nsetp)

function LHDMWorkspace(QA, Qb, u, x, w, zz, idx, I)
    _check_buffers(QA, (Qb, zz, I), (u, x, w, idx))
    T, TI = eltype(QA), eltype(idx)
    return LHDMWorkspace(QA, Qb, u, x, w, zz, idx, I, zero(T), zero(TI), zero(TI))
end

function LHDMWorkspace{T,TI}(m, n) where {T,TI<:Integer}
    return LHDMWorkspace(Matrix{T}(undef, m, n), Vector{T}(undef, m),
                         Vector{T}(undef, n), Vector{T}(undef, n), Vector{T}(undef, n),
                         Vector{T}(undef, m), Vector{TI}(undef, n), Vector{TI}(undef, m),
                         zero(T), zero(TI), zero(TI))
end

LHDMWorkspace{T}(m, n) where {T} = LHDMWorkspace{T,Int}(m, n)
LHDMWorkspace(m::Integer, n::Integer, ::Type{T}=Float64, ::Type{TI}=Int) where {T,TI} =
    LHDMWorkspace{T,TI}(m, n)

function LHDMWorkspace(A::AbstractMatrix{T}, b::AbstractVector{T}, ::Type{TI}=Int) where {T,TI}
    return load!(LHDMWorkspace{T,TI}(size(A)...), A, b)
end

function Base.resize!(work::DenseLHDMWorkspace{T}, m::Integer, n::Integer) where {T}
    work.QA = Matrix{T}(undef, m, n)
    resize!(work.Qb, m)
    resize!(work.u, n)
    resize!(work.x, n)
    resize!(work.w, n)
    resize!(work.zz, m)
    resize!(work.idx, n)
    resize!(work.I, m)
    return work
end

function load!(work::LHDMWorkspace{T}, A::AbstractMatrix{T}, b::AbstractVector{T}) where {T}
    return _load!(work, A, b)
end

# Use the scaled norm only when squaring the entries loses their range.
function _column_norm(A, rows, j)
    v = view(A, rows, j)
    squared = sum(abs2, v)
    return isfinite(squared) && !iszero(squared) ? sqrt(squared) : norm(v)
end

# Test the part orthogonal to the accepted columns relative to the projection.
function _dependent(A, j, nsetp, trailing_norm)
    nsetp == 0 && return iszero(trailing_norm)
    projection_norm = _column_norm(A, 1:nsetp, j)
    return trailing_norm <= nsetp * eps(eltype(A)) * projection_norm
end

"""
Algorithm LHDM: LAWSON HANSON DEVIATION MAXIMIZATION FOR NONNEGATIVE LEAST SQUARES

This code is a modified version of nnls.jl here which 
uses deviation maximization to add multiple indices
at a time. The algorithm is in the following paper:
https://doi.org/10.1002/nla.2490
"""
function lhdm!(work::LHDMWorkspace, max_iter::Integer=3 * size(work.QA, 2);
               kmax::Integer=32, kwargs...)
    _check_limits(max_iter, kmax)
    return _lhdm!(work, max_iter, kmax; kwargs...)
end

function _check_limits(max_iter, kmax)
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    kmax >= 1 || throw(ArgumentError("kmax must be positive"))
end

function _lhdm!(work::LHDMWorkspace{T, TI}, max_iter, kmax;
                thres_w::Real=0.6, thres_nrm::Real=0.15, thres_cos::Real=0.9) where {T, TI}
    A = work.QA
    b = work.Qb
    u = work.u
    x = work.x
    w = work.w
    zz = work.zz
    idx = work.idx
    I = work.I
    work.mode = 1

    m = convert(TI, size(A, 1))
    n = convert(TI, size(A, 2))
    minmn = min(m,n)

    iter = 0
    x .= 0
    idx .= 1:n

    iz2 = n
    iz1 = one(TI)
    iz = zero(TI)
    j = zero(TI)
    jj = zero(TI)
    nsetp = zero(TI)
    up = zero(T)

    terminated = false

    # ******  MAIN LOOP BEGINS HERE  ******
    while true
        # QUIT IF ALL COEFFICIENTS ARE ALREADY IN THE SOLUTION.
        # OR IF M COLS OF A HAVE BEEN TRIANGULARIZED.
        if (iz1 > iz2 || nsetp >= m)
            terminated = true
            break
        end

        # COMPUTE COMPONENTS OF THE DUAL (NEGATIVE GRADIENT) VECTOR W().
        _dual!(w, A, b, idx, iz1:iz2, nsetp+1:m)

        # Only the trailing rows lie outside the current column space.
        umax = zero(T)
        wmax = zero(T)
        izmax = iz1
        for jz in iz1:iz2
            j = idx[jz]
            u[j] = _column_norm(A, nsetp+1:m, j)
            umax = max(umax, u[j])
            # Later members of the block are checked after each reflector.
            if w[j] > wmax && !_dependent(A, j, nsetp, u[j])
                wmax = w[j]
                izmax = jz
            end
        end

        # IF WMAX .LE. 0. GO TO TERMINATION.
        # THIS INDICATES SATISFACTION OF THE KUHN-TUCKER CONDITIONS.
        if wmax <= 0
            terminated = true
            break
        end
        # FIND OTHER DEVIATION MAXIMIZATION INDS
        dm_ct = 2
        I[1] = izmax
        dual_cutoff = max(zero(T), thres_w * wmax)
        norm_cutoff = thres_nrm * umax
        for jz in iz1:iz2
            if dm_ct > min(kmax, minmn - nsetp)
                break
            end
            if jz == izmax
                continue
            end
            idxj = idx[jz]
            if w[idxj] > dual_cutoff && u[idxj] > norm_cutoff
                I[dm_ct] = jz
                dm_ct += 1
            end
        end
        I_len = dm_ct - 1
        # RESTRICT DEVIATION MAXIMIZATION INDICES BY COS MAT
        iI = 1
        while thres_cos < Inf && iI < I_len
            iI += 1
            idxiI = idx[I[iI]]
            add = true
            for jI in 1:iI-1
                idxjI = idx[I[jI]]
                theta_ij = zero(T)
                # Compute dot product
                for i in nsetp+1:m
                    theta_ij += A[i, idxiI] * A[i, idxjI]
                end
                # Divide by norms
                theta_ij = theta_ij / (u[idxiI] * u[idxjI])
                if abs(theta_ij) > thres_cos
                    add = false
                    break
                end
            end
            if !add
                for pos in iI:I_len-1
                    I[pos] = I[pos+1]
                end
                iI -= 1
                I_len -= 1
            end
        end

        # THE MULTIPLE INDICES IN I HAVE BEEN SELECTED TO BE MOVED FROM
        # SET Z TO SET P.    UPDATE B,  UPDATE INDICES,  APPLY HOUSEHOLDER
        # TRANSFORMATIONS TO COLS IN NEW SET Z,  ZERO SUBDIAGONAL ELTS IN
        # COL J,  SET W(J)=0.
        zz .= b
        
        # The first candidate already passed the rank test. Each new
        # reflector can make a later candidate dependent on the block.
        previous_nsetp = nsetp
        for iI in 1:I_len
            iz = I[iI]
            j = idx[iz]
            if iI > 1 && _dependent(A, j, nsetp, _column_norm(A, nsetp+1:m, j))
                continue
            end
            ## FORM HOUSEHOLDER
            up = construct_householder!(
                view(A, nsetp+1:m, j), up)
            ## APPLY TO Qᵀb
            apply_householder!(
                view(A, nsetp+1:m, j),
                up,
                view(zz, nsetp+1:m))
            ## SHIFT AROUND INDICES
            idx[iz] = idx[iz1]
            idx[iz1] = j
            for iJ in iI+1:I_len
                if I[iJ] == iz1
                    I[iJ] = iz
                    break
                end
            end
            iz1 += one(TI)
            nsetp += one(TI)
            ## APPLY TO A
            if iz1 <= iz2
                for jz in iz1:iz2
                    jj = idx[jz]
                    apply_householder!(
                        view(A, nsetp:m, j),
                        up,
                        view(A, nsetp:m, jj))
                end
            end
            if nsetp != m
                for l in (nsetp + 1):m
                    A[l, j] = 0
                end
            end
            w[j] = 0
        end
        
        I_len = nsetp - previous_nsetp
        b .= zz

        # SOLVE THE TRIANGULAR SYSTEM.
        # STORE THE SOLUTION TEMPORARILY IN ZZ().
        jj = solve_triangular_system!(zz, A, idx, nsetp, jj)
        
        # ******  SECONDARY LOOP BEGINS HERE ******
        #
        # ITERATION COUNTER.
        while true
            iter += 1
            if iter > max_iter
                work.mode = 3
                terminated = true
                break
            end

            all(isfinite, view(zz, 1:nsetp)) || error("nonfinite LHDM trial solution")
            # Drop the last addition if the new block is infeasible.
            any_I_neg = false
            if I_len > 1
                for i in (nsetp-I_len+1):nsetp
                    if zz[i] <= 0
                        any_I_neg = true
                    end
                end
            end
            if any_I_neg
                x[idx[nsetp]] = 0
                I_len -= one(TI)
                nsetp -= one(TI)
                iz1 -= one(TI)
                # COPY B INTO ZZ, RESOLVE SYSTEM, STORE IN ZZ
                zz .= b
                jj = solve_triangular_system!(zz, A, idx, nsetp, jj)
                continue
            end

            # SEE IF ALL NEW CONSTRAINED COEFFS ARE FEASIBLE.
            # IF NOT COMPUTE ALPHA.
            alpha = convert(T, 2)
            for ip in one(TI):nsetp
                l = idx[ip]
                if zz[ip] <= 0
                    t = iszero(x[l]) ? zero(T) : -x[l] / (zz[ip] - x[l])
                    if alpha > t
                        alpha = t
                        jj = ip
                    end
                end
            end

            # IF ALL NEW CONSTRAINED COEFFS ARE FEASIBLE THEN ALPHA WILL
            # STILL = 2.    IF SO EXIT FROM SECONDARY LOOP TO MAIN LOOP.
            if alpha == 2
                break
            end

            # OTHERWISE USE ALPHA WHICH WILL BE BETWEEN 0 AND 1 TO
            # INTERPOLATE BETWEEN THE OLD X AND THE NEW ZZ.
            for ip in one(TI):nsetp
                l = idx[ip]
                x[l] = x[l] + alpha * (zz[ip] - x[l])
            end

            # MODIFY A AND B AND THE INDEX ARRAYS TO MOVE COEFFICIENT I
            # FROM SET P TO SET Z.
            i = idx[jj]
            while true
                x[i] = 0

                if jj > nsetp - I_len
                    I_len -= 1
                end
                if jj != nsetp
                    jj += one(TI)
                    for j in jj:nsetp
                        ii = idx[j]
                        idx[j - 1] = ii
                        cc, ss, sig = orthogonal_rotmat(A[j - 1, ii], A[j, ii])
                        A[j - 1, ii] = sig
                        A[j, ii] = 0
                        for l in one(TI):n
                            if l != ii
                                # Apply procedure G2 (CC,SS,A(J-1,L),A(J,L))
                                temp = A[j - 1, l]
                                A[j - 1, l] = cc * temp + ss * A[j, l]
                                A[j, l] = -ss * temp + cc * A[j, l]
                            end
                        end

                        # Apply procedure G2 (CC,SS,B(J-1),B(J))
                        temp = b[j - 1]
                        b[j - 1] = cc * temp + ss * b[j]
                        b[j] = -ss * temp + cc * b[j]
                    end
                end

                nsetp -= one(TI)
                iz1 -= one(TI)
                idx[iz1] = i

                # SEE IF THE REMAINING COEFFS IN SET P ARE FEASIBLE.  THEY SHOULD
                # BE BECAUSE OF THE WAY ALPHA WAS DETERMINED.
                # IF ANY ARE INFEASIBLE IT IS DUE TO ROUND-OFF ERROR.  ANY
                # THAT ARE NONPOSITIVE WILL BE SET TO ZERO
                # AND MOVED FROM SET P TO SET Z.
                allfeasible = true
                for pos in one(TI):nsetp
                    i = idx[pos]
                    if x[i] <= 0
                        allfeasible = false
                        jj = pos
                        break
                    end
                end
                if allfeasible
                    break
                end
            end


            # COPY B( ) INTO ZZ( ).  THEN SOLVE AGAIN AND LOOP BACK.
            zz .= b
            jj = solve_triangular_system!(zz, A, idx, nsetp, jj)
        end
        if terminated
            break
        end
        # ******  END OF SECONDARY LOOP  ******

        for i in 1:nsetp
            x[idx[i]] = zz[i]
        end
        # ALL NEW COEFFS ARE POSITIVE.  LOOP BACK TO BEGINNING.
    end

    # ******  END OF MAIN LOOP  ******
    # COME TO HERE FOR TERMINATION.
    # COMPUTE THE NORM OF THE FINAL RESIDUAL VECTOR.

    # The factorization may include a trial column when the budget expires.
    # Its trailing residual then belongs to a different iterate.
    work.nsetp = nsetp
    if work.mode == 3
        mul!(zz, A, x)
        zz .-= b
        work.rnorm = norm(zz)
        return x
    end
    sm = zero(T)
    if nsetp < m
        for i in (nsetp + 1):m
            sm += b[i]^2
        end
    else
        w .= 0
    end
    work.rnorm = sqrt(sm)
    return work.x
end

function lhdm!(work::LHDMWorkspace{T},
               A::AbstractMatrix{T},
               b::AbstractVector{T},
               args...; kwargs...) where {T}
    load!(work, A, b)
    lhdm!(work, args...; kwargs...)
    work.x
end


"""
    x = lhdm(A, b; ...)
    x = lhdm(A, b, max_iter; ...)

Solves non-negative least-squares (NNLS) problem
by "Lawson-Hanson algorithm with deviation maximization" (LHDM)
as published by Dessole et al. in 2023:
https://doi.org/10.1002/nla.2490
Optional keyword arguments:
* `max_iter::Integer=3*size(A,2)`: nonnegative limit on inner-loop iterations per RHS.
  Calls return the last accepted iterate if this limit is exhausted. The limit
  may also be supplied as the third positional argument. To inspect termination
  status, use `lhdm!(work, max_iter; ...)`: `work.mode == 1` means convergence,
  and `work.mode == 3` means the iteration limit was reached.
* `use_parallel::Bool=true`: if `b` is a `AbstractMatrix`, parallelizes calls over columns of `b`
* `kmax=32`: maximum number of indices added at a time (k=1 for standard LH-NNLS)
* `thres_w=0.6`: minimum fraction of the largest positive dual for additional columns
* `thres_nrm=0.15`: minimum fraction of the largest column norm for additional columns
* `thres_cos=0.9`: maximum absolute cosine between candidates. Use `Inf` to skip filtering.
"""
function lhdm(A,
              b::AbstractVector{T},
              max_iter::Integer; kwargs...) where {T}
    work = LHDMWorkspace(A, b)
    return lhdm!(work, max_iter; kwargs...)
end

function lhdm(A,
              B::AbstractMatrix{T},
              max_iter::Integer;
              use_parallel::Bool = true,
              kmax::Integer=32,
              kwargs...) where {T}
    _check_limits(max_iter, kmax)

    m, n = size(A)
    k = size(B, 2)

    X = Array{T}(undef, n, k)
    if k > 1 && use_parallel && Threads.nthreads() > 1
        chunksize = ceil(Int, k / Threads.nthreads())
        colstarts = 1:chunksize:k
        tasks = Vector{Task}(undef, length(colstarts))
        for (i, colstart) in enumerate(colstarts)
            tasks[i] = Threads.@spawn begin
                colend = min(colstart + chunksize - 1, k)
                work = LHDMWorkspace{T}(m, n)
                for col in colstart:colend
                    load!(work, A, view(B, :, col))
                    X[:,col] = _lhdm!(work, max_iter, kmax; kwargs...)
                end
            end
        end
        foreach(fetch, tasks)
    else
        let work = LHDMWorkspace{T}(m, n)
            for i = 1:k
                load!(work, A, view(B, :, i))
                X[:, i] = _lhdm!(work, max_iter, kmax; kwargs...)
            end
        end
    end
    return X
end

lhdm(A, B; max_iter::Integer=3*size(A,2), kwargs...) =
    lhdm(A, B, max_iter; kwargs...)

end # module
