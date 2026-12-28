"""
    nonneg_lsq(A, B; alg=:pivot, variant=:none, gram=false, kwargs...)
    nonneg_lsq(A, B, algorithm; gram=false, kwargs...)

Minimize `norm(A*X - B)` subject to `X .>= 0`. Each column of B is
solved independently. A vector right-hand side gives a one-column matrix.

Use `alg=:pivot` for direct pivoting, optionally with `variant=:cache`
or `variant=:comb`. Alternatives are `:nnls` (Lawson–Hanson), `:fnnls`
(Fast NNLS) and `:lhdm` (Lawson–Hanson with deviation maximization).
An algorithm object can also be supplied positionally or as `alg`.

With `gram=true`, supply `A'A` and `A'B`. The symbol interface then maps
`:pivot` to cached pivoting and `:nnls` to Fast NNLS. An explicit algorithm
object must support the supplied problem representation.

Extra keywords are passed to the selected solver. Pivot methods accept
an absolute gradient tolerance `tol` with a local allowance for roundoff.
Coefficients must remain nonnegative even when `tol` is positive.
Pivot methods throw if a further pass is needed after `max_iter` passes.
Grouped pivoting updates its optional `P!` mask in place. Other methods
accept `use_parallel` for multiple right-hand sides.

Extend [`solve_nnls`](@ref) or [`solve_pivot`](@ref) for a new algorithm or
pivot policy.
"""
@inline function nonneg_lsq(A, B; alg=:pivot, variant=nothing, gram::Bool=false, kwargs...)
    if alg isa Symbol
        algorithm = _algorithm(alg, something(variant, :none), gram)
        return nonneg_lsq(A, B, algorithm; gram, kwargs...)
    end
    return nonneg_lsq(A, B, alg; gram, variant, kwargs...)
end

function nonneg_lsq(A, B, alg::AbstractNNLSAlgorithm; gram::Bool=false, variant=nothing, kwargs...)
    if variant !== nothing && variant !== _variant(alg)
        throw(ArgumentError("variant $variant conflicts with $alg"))
    end
    problem = gram ? NNLSGram(A, B) : NNLSData(A, B)
    return solve_nnls(problem, alg; kwargs...)
end

nonneg_lsq(A, B, alg::AbstractNNLSAlgorithm, gram::Bool; kwargs...) =
    nonneg_lsq(A, B, alg; gram, kwargs...)

_variant(::AbstractNNLSAlgorithm) = :none
_variant(::Pivot{CachedPivot}) = :cache
_variant(::Pivot{GroupedPivot}) = :comb

# Translate the historical symbols once at the API boundary.
function _algorithm(alg::Symbol, variant::Symbol, gram)
    if alg === :pivot
        if variant === :comb
            return Pivot(GroupedPivot())
        elseif variant === :cache || (gram && variant === :none)
            return Pivot(CachedPivot())
        elseif variant === :none
            return Pivot()
        end
        throw(ArgumentError("unknown pivot variant: $variant"))
    end

    variant === :none || throw(ArgumentError("variant only applies to pivoting"))
    if alg === :nnls
        return gram ? FastNNLS() : LawsonHanson()
    elseif alg === :fnnls
        return FastNNLS()
    elseif alg === :lhdm
        return DeviationMaximization()
    end
    throw(ArgumentError("unknown algorithm: $alg"))
end
