module NNLS

using LinearAlgebra: mul!, norm

export nnls,
       nnls!,
       NNLSWorkspace,
       load!

"""
CONSTRUCTION AND/OR APPLICATION OF A SINGLE
HOUSEHOLDER TRANSFORMATION..     Q = I + U*(U**T)/B

The original version of this code was developed by
Charles L. Lawson and Richard J. Hanson at Jet Propulsion Laboratory
1973 JUN 12, and published in the book
"SOLVING LEAST SQUARES PROBLEMS", Prentice-HalL, 1974.
Revised FEB 1995 to accompany reprinting of the book by SIAM.
"""
function construct_householder!(u::AbstractVector{T}, up::T)::T where {T}
    m = length(u)
    if m <= 1
        return up
    end

    cl = maximum(abs, u)
    iszero(cl) && return zero(T)
    clinv = 1 / cl
    sm = zero(T)
    for ui in u
        sm += (ui * clinv)^2
    end
    cl *= sqrt(sm)
    if u[1] > 0
        cl = -cl
    end
    result = u[1] - cl
    u[1] = cl

    return result
end

"""
CONSTRUCTION AND/OR APPLICATION OF A SINGLE
HOUSEHOLDER TRANSFORMATION..     Q = I + U*(U**T)/B

The original version of this code was developed by
Charles L. Lawson and Richard J. Hanson at Jet Propulsion Laboratory
1973 JUN 12, and published in the book
"SOLVING LEAST SQUARES PROBLEMS", Prentice-HalL, 1974.
Revised FEB 1995 to accompany reprinting of the book by SIAM.
"""
@inline function apply_householder!(u::AbstractVector{T}, up::T, c::AbstractVector{T}) where {T}
    m = length(u)
    if m > 1
        b = up * u[1]
        if b >= 0
            return
        end
        b = 1 / b

        @boundscheck checkbounds(u, 1:m)
        @boundscheck checkbounds(c, 1:m)
        sm = c[1] * up
        @inbounds for i in 2:m
            sm += c[i] * u[i]
        end
        if sm != 0
            sm *= b
            c[1] += sm * up
            @inbounds for i in 2:m
                c[i] += sm * u[i]
            end
        end
    end
end

"""
   COMPUTE ORTHOGONAL ROTATION MATRIX..
The original version of this code was developed by
Charles L. Lawson and Richard J. Hanson at Jet Propulsion Laboratory
1973 JUN 12, and published in the book
"SOLVING LEAST SQUARES PROBLEMS", Prentice-HalL, 1974.
Revised FEB 1995 to accompany reprinting of the book by SIAM.

   COMPUTE.. MATRIX   (C, S) SO THAT (C, S)(A) = (SQRT(A**2+B**2))
                      (-S,C)         (-S,C)(B)   (   0          )
   COMPUTE SIG = SQRT(A**2+B**2)
      SIG IS COMPUTED LAST TO ALLOW FOR THE POSSIBILITY THAT
      SIG MAY BE IN THE SAME LOCATION AS A OR B .
"""
function orthogonal_rotmat(a::T, b::T)::Tuple{T, T, T} where {T}
    if abs(a) > abs(b)
        xr = b / a
        yr = sqrt(1 + xr^2)
        c = (1 / yr) * sign(a)
        s = c * xr
        sig = abs(a) * yr
    elseif b != 0
        xr = a / b
        yr = sqrt(1 + xr^2)
        s = (1 / yr) * sign(b)
        c = s * xr
        sig = abs(b) * yr
    else
        sig = zero(T)
        c = zero(T)
        s = one(T)
    end
    return (c, s, sig)
end

"""
The original version of this code was developed by
Charles L. Lawson and Richard J. Hanson at Jet Propulsion Laboratory
1973 JUN 15, and published in the book
"SOLVING LEAST SQUARES PROBLEMS", Prentice-HalL, 1974.
Revised FEB 1995 to accompany reprinting of the book by SIAM.
"""
function solve_triangular_system!(zz, A, idx, nsetp, jj)
    for l in 1:nsetp
        ip = nsetp + 1 - l
        if (l != 1)
            # The preceding diagonal step already accessed row ip + 1.
            @inbounds for ii in 1:ip
                zz[ii] -= A[ii, jj] * zz[ip + 1]
            end
        end
        jj = idx[ip]
        zz[ip] /= A[ip, jj]
    end
    return jj
end

"""
    NNLSWorkspace{T,TI}(m, n)
    NNLSWorkspace(A, b, TI=Int)
    NNLSWorkspace(QA, Qb, x, w, zz, idx)

Allocate reusable dense storage, optionally loading a copy of `A` and `b`.
The six-buffer form uses the supplied writable arrays directly. For an
`m × n` matrix, `Qb` and `zz` have length `m`, and `x`, `w` and `idx` have
length `n`. Use separate one-based buffers of the same vector type for
each group of floating-point vectors of a given length.
"""
mutable struct NNLSWorkspace{T, TI<:Integer, M<:AbstractMatrix{T},
                             VM<:AbstractVector{T}, VN<:AbstractVector{T},
                             IN<:AbstractVector{TI}}
    QA::M
    const Qb::VM
    const x::VN
    const w::VN
    const zz::VM
    const idx::IN
    rnorm::T
    mode::TI
    nsetp::TI
end

const DenseNNLSWorkspace{T,TI} = NNLSWorkspace{T,TI,Matrix{T},Vector{T},Vector{T},Vector{TI}}

NNLSWorkspace{T,TI}(QA, Qb, x, w, zz, idx, rnorm, mode, nsetp) where {T,TI<:Integer} =
    DenseNNLSWorkspace{T,TI}(QA, Qb, x, w, zz, idx, rnorm, mode, nsetp)

function NNLSWorkspace(QA, Qb, x, w, zz, idx)
    _check_buffers(QA, (Qb, zz), (x, w, idx))
    T, TI = eltype(QA), eltype(idx)
    return NNLSWorkspace(QA, Qb, x, w, zz, idx, zero(T), zero(TI), zero(TI))
end

function _check_buffers(QA, rows, cols)
    Base.require_one_based_indexing(QA, rows..., cols...)
    m, n = size(QA)
    all(v -> length(v) == m, rows) || throw(DimensionMismatch("expected row buffers of length $m"))
    all(v -> length(v) == n, cols) || throw(DimensionMismatch("expected column buffers of length $n"))
end

function NNLSWorkspace{T,TI}(m, n) where {T,TI<:Integer}
    return NNLSWorkspace(Matrix{T}(undef, m, n), Vector{T}(undef, m),
                         Vector{T}(undef, n), Vector{T}(undef, n),
                         Vector{T}(undef, m), Vector{TI}(undef, n),
                         zero(T), zero(TI), zero(TI))
end

NNLSWorkspace{T}(m, n) where {T} = NNLSWorkspace{T,Int}(m, n)
NNLSWorkspace(m::Integer, n::Integer, ::Type{T}=Float64, ::Type{TI}=Int) where {T,TI} =
    NNLSWorkspace{T,TI}(m, n)

function NNLSWorkspace(A::AbstractMatrix{T}, b::AbstractVector{T}, ::Type{TI}=Int) where {T,TI}
    return load!(NNLSWorkspace{T,TI}(size(A)...), A, b)
end

function Base.resize!(work::DenseNNLSWorkspace{T}, m::Integer, n::Integer) where {T}
    work.QA = Matrix{T}(undef, m, n)
    resize!(work.Qb, m)
    resize!(work.x, n)
    resize!(work.w, n)
    resize!(work.zz, m)
    resize!(work.idx, n)
    return work
end

function load!(work::NNLSWorkspace{T}, A::AbstractMatrix{T}, b::AbstractVector{T}) where {T}
    return _load!(work, A, b)
end

function _load!(work, A, b)
    m, n = size(A)
    length(b) == m || throw(DimensionMismatch("expected $m entries in b, got $(length(b))"))
    if size(work.QA) != (m, n)
        applicable(resize!, work, m, n) || throw(DimensionMismatch("workspace has fixed size $(size(work.QA))"))
        resize!(work, m, n)
    end
    copyto!(work.QA, A)
    copyto!(work.Qb, b)
    return work
end

# Check the active rows once per view, outside the inner product.
function _dual!(w, A, b, idx, columns, rows)
    rhs = view(b, rows)
    for i in columns
        j = idx[i]
        column = view(A, rows, j)
        sm = zero(eltype(w))
        @inbounds for l in eachindex(column, rhs)
            sm += column[l] * rhs[l]
        end
        w[j] = sm
    end
end

function largest_positive_dual(w::AbstractVector{T}, idx::AbstractVector{TI}, range) where {T,TI}
    wmax = zero(T)
    izmax = zero(TI)
    for i in range
        j = idx[i]
        if w[j] > wmax
            wmax = w[j]
            izmax = i
        end
    end
    return (wmax, izmax)
end


"""
Algorithm NNLS: NONNEGATIVE LEAST SQUARES

The original version of this code was developed by
Charles L. Lawson and Richard J. Hanson at Jet Propulsion Laboratory
1973 JUN 15, and published in the book
"SOLVING LEAST SQUARES PROBLEMS", Prentice-HalL, 1974.
Revised FEB 1995 to accompany reprinting of the book by SIAM.

GIVEN AN M BY N MATRIX, A, AND AN M-VECTOR, B,  COMPUTE AN
N-VECTOR, X, THAT SOLVES THE LEAST SQUARES PROBLEM
                 A * X = B  SUBJECT TO X .GE. 0
"""
function nnls!(work::NNLSWorkspace{T, TI},
                      max_iter::Integer=(3 * size(work.QA, 2))) where {T, TI}
    A = work.QA
    b = work.Qb
    x = work.x
    w = work.w
    zz = work.zz
    idx = work.idx
    factor = 0.01
    work.mode = 1

    m = convert(TI, size(A, 1))
    n = convert(TI, size(A, 2))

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
        # println("jl main loop")
        # QUIT IF ALL COEFFICIENTS ARE ALREADY IN THE SOLUTION.
        # OR IF M COLS OF A HAVE BEEN TRIANGULARIZED.
        if (iz1 > iz2 || nsetp >= m)
            terminated = true
            break
        end

        # COMPUTE COMPONENTS OF THE DUAL (NEGATIVE GRADIENT) VECTOR W().
        _dual!(w, A, b, idx, iz1:iz2, nsetp+1:m)

        while true
            # FIND LARGEST POSITIVE W(J).
            wmax, izmax = largest_positive_dual(w, idx, iz1:iz2)

            # IF WMAX .LE. 0. GO TO TERMINATION.
            # THIS INDICATES SATISFACTION OF THE KUHN-TUCKER CONDITIONS.
            if wmax <= 0
                terminated = true
                break
            end

            iz = izmax
            j = idx[iz]

            # THE SIGN OF W(J) IS OK FOR J TO BE MOVED TO SET P.
            # BEGIN THE TRANSFORMATION AND CHECK NEW DIAGONAL ELEMENT TO AVOID
            # NEAR LINEAR DEPENDENCE.
            Asave = A[nsetp + 1, j]
            column = view(A, nsetp+1:m, j)
            up = construct_householder!(column, up)
            unorm::T = zero(T)
            for l in 1:nsetp
                unorm += A[l, j]^2
            end
            unorm = sqrt(unorm)

            if ((unorm + abs(A[nsetp + 1, j]) * factor) - unorm) > 0
                # COL J IS SUFFICIENTLY INDEPENDENT.  COPY B INTO ZZ, UPDATE ZZ
                # AND SOLVE FOR ZTEST ( = PROPOSED NEW VALUE FOR X(J) ).
                # println("copying b into zz")
                zz .= b
                apply_householder!(column, up, view(zz, nsetp+1:m))
                ztest = zz[nsetp + 1] / A[nsetp + 1, j]

                # SEE IF ZTEST IS POSITIVE
                if ztest > 0
                    break
                end
            end

            # REJECT J AS A CANDIDATE TO BE MOVED FROM SET Z TO SET P.
            # RESTORE A(NPP1,J), SET W(J)=0., AND LOOP BACK TO TEST DUAL
            # COEFFS AGAIN.
            A[nsetp + 1, j] = Asave
            w[j] = 0
        end
        if terminated
            break
        end

        # THE INDEX  J=INDEX(IZ)  HAS BEEN SELECTED TO BE MOVED FROM
        # SET Z TO SET P.    UPDATE B,  UPDATE INDICES,  APPLY HOUSEHOLDER
        # TRANSFORMATIONS TO COLS IN NEW SET Z,  ZERO SUBDIAGONAL ELTS IN
        # COL J,  SET W(J)=0.
        b .= zz

        idx[iz] = idx[iz1]
        idx[iz1] = j
        iz1 += one(TI)
        nsetp += one(TI)

        if iz1 <= iz2
            reflector = view(A, nsetp:m, j)
            for jz in iz1:iz2
                jj = idx[jz]
                apply_householder!(reflector, up, view(A, nsetp:m, jj))
            end
        end

        if nsetp != m
            for l in (nsetp + 1):m
                A[l, j] = 0
            end
        end

        w[j] = 0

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

            # SEE IF ALL NEW CONSTRAINED COEFFS ARE FEASIBLE.
            # IF NOT COMPUTE ALPHA.
            alpha = convert(T, 2)
            for ip in one(TI):nsetp
                l = idx[ip]
                if zz[ip] <= 0
                    t = -x[l] / (zz[ip] - x[l])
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

function nnls!(work::NNLSWorkspace{T},
                  A::AbstractMatrix{T},
                  b::AbstractVector{T},
                  max_iter=(3 * size(A, 2))) where {T}
    load!(work, A, b)
    nnls!(work, max_iter)
    work.x
end


"""
    x = nnls(A, b; ...)

Solves non-negative least-squares problem by the active set method
of Lawson & Hanson (1974).

Optional arguments:
* `max_iter`: maximum number of iterations (counts inner loop iterations)

References:
    Lawson, C.L. and R.J. Hanson, Solving Least-Squares Problems,
    Prentice-Hall, Chapter 23, p. 161, 1974.
"""
function nnls(A,
              b::AbstractVector{T};
              max_iter::Int=(3 * size(A, 2))) where {T}
    work = NNLSWorkspace(A, b)
    nnls!(work, max_iter)
    work.x
end

function nnls(A,
              B::AbstractMatrix{T};
              use_parallel = true,
              max_iter::Int=(3 * size(A, 2))) where {T}

    m, n = size(A)
    k = size(B, 2)

    X = Array{T}(undef,n, k)
    if k > 1 && use_parallel && Threads.nthreads() > 1
        chunksize = ceil(Int, k / Threads.nthreads())
        colstarts = 1:chunksize:k
        tasks = Vector{Task}(undef, length(colstarts))
        for (i, colstart) in enumerate(colstarts)
            tasks[i] = Threads.@spawn begin
                colend = min(colstart + chunksize - 1, k)
                work = NNLSWorkspace{T}(m, n)
                for col in colstart:colend
                    X[:,col] = nnls!(work, A, @view(B[:,col]), max_iter)
                end
            end
        end
        foreach(fetch, tasks)
    else
        let work = NNLSWorkspace{T}(m, n)
            for i = 1:k
                X[:, i] = nnls!(work, A, @view(B[:,i]), max_iter)
            end
        end
    end
    return X
end

end # module
