@testset "Gram input" begin
    A = [1.0 1; 0 1]
    b = [1.0, 2]
    G, c = A'A, A'b
    # Treating G and c as raw data gives 1.4 instead of 1.5.
    @test vec(nonneg_lsq(G, c; gram=true)) ≈ [0, 1.5]
    for alg in (:pivot, :nnls, :fnnls)
        @test nonneg_lsq(G, [c 2c]; alg, gram=true) ≈ [0 0; 1.5 3]
    end
    @test nonneg_lsq(G, c; variant=:cache, gram=true) ≈ nonneg_lsq(A, b; variant=:cache)
    @test_throws ArgumentError nonneg_lsq(G, c; variant=:comb, gram=true)
    @test_throws DimensionMismatch nonneg_lsq(ones(2,3), c; gram=true)
    @test_throws DimensionMismatch nonneg_lsq(G, ones(3); gram=true)
end

module CustomSolvers
import NonNegLeastSquares as N

struct CustomAlgorithm <: N.AbstractNNLSAlgorithm end
struct CustomPolicy <: N.AbstractPivotVariant end

N.solve_nnls(p::N.NNLSData, ::CustomAlgorithm; scale) = scale * reshape(p.B, :, 1)
N.solve_pivot(p::N.NNLSGram, ::CustomPolicy; scale) = scale * reshape(p.C, :, 1)
end

import NonNegLeastSquares as N

@testset "Algorithm objects" begin
    A = [1.0 1; 0 1]
    b = [1.0, 2]
    cache = N.Pivot(N.CachedPivot())
    grouped = N.Pivot(N.GroupedPivot())
    # The grouped policy must use the supplied optimal mask without a pass.
    mask = reshape([false, true], 2, 1)
    x = nonneg_lsq(A, b; alg=grouped, P! = mask, max_iter=0)
    @test vec(x) ≈ [0, 1.5]
    @test vec(nonneg_lsq(A'A, A'b, cache, true)) ≈ [0, 1.5]
    @test nonneg_lsq(A, b, cache; variant=:cache) ≈ x
    @test_throws ArgumentError nonneg_lsq(A, b, cache; variant=:comb)
    @test_throws ArgumentError nonneg_lsq(A'A, A'b, N.Pivot(); gram=true)
    @test nonneg_lsq(A, b, CustomSolvers.CustomAlgorithm(); scale=2) == reshape(2b, :, 1)
    policy = N.Pivot(CustomSolvers.CustomPolicy())
    @test nonneg_lsq(A'A, A'b; alg=policy, gram=true, scale=3) == reshape(3 * (A'b), :, 1)
end
