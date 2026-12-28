using LinearAlgebra: SymTridiagonal

@testset "comb" begin
    A, b, x = test_case2()
    x0 = pivot_comb(A, b)
    P! = falses(size(A,2),1)
    x1 = nonneg_lsq(A, b; alg=:pivot, variant=:comb, P!)
    @test x0 == x1
    @test P! != falses(size(A,2),1)
    @test all(x0[(!).(P!)] .== 0)
end

@testset "Pivot pass limit" begin
    A = [1.0 1; 0 1]
    b = [1.0, 2]
    for variant in (:none, :cache, :comb)
        # Both columns enter first. The negative coefficient leaves on pass two.
        @test_throws ErrorException nonneg_lsq(A, b; variant, max_iter=1)
        @test vec(nonneg_lsq(A, b; variant, max_iter=2)) ≈ [0, 1.5]
        @test iszero(nonneg_lsq(A, -b; variant, max_iter=0))
        @test_throws ArgumentError nonneg_lsq(A, b; variant, max_iter=-1)
    end

    mask = reshape([false, true], 2, 1)
    X = nonneg_lsq(A, b; variant=:comb, P! = mask, max_iter=0)
    @test vec(X) ≈ [0, 1.5]
end

@testset "Pivot tolerance applies only to the gradient" begin
    # Both initial correlations (3, 7) exceed tol. The unrestricted
    # solution (-1, 4) must be refit on column two, even though |-1| < tol.
    A = [1.0 1; 0 1]
    b = [3.0, 4.0]
    for variant in (:none, :cache, :comb)
        x = vec(nonneg_lsq(A, b; variant, tol=2.0))
        @test iszero(x[1])
        @test x[2] ≈ 3.5
    end
end

@testset "Scaled pivot solutions" begin
    A = Matrix(SymTridiagonal(fill(0.75, 7), fill(0.125, 6)))
    b = A[:, 5] * 1e8
    for variant in (:none, :cache, :comb)
        x = vec(nonneg_lsq(A, b; variant, max_iter=10))
        @test all(>=(0), x)
        @test A*x ≈ b
    end

    # Column three becomes eligible only after the first solve. Its
    # gradient is -0.5 regardless of the scale of the independent first row.
    A = [1.0 0 0; 0 1 -1; 0 0 1]
    b = [inv(eps()), 1.0, 0.5]
    for variant in (:none, :cache, :comb)
        x = vec(nonneg_lsq(A, b; variant))
        @test x[2:3] ≈ [1.5, 0.5]
    end
end

@testset "Rank of restricted pivot systems" begin
    A = [1.0 1; 0 0]
    for variant in (:none, :cache, :comb)
        x = vec(nonneg_lsq(A, [2.0, 1]; variant))
        @test all(>=(0), x)
        @test A*x ≈ [2, 0]
    end

    # The second column is independent, but its squared norm is
    # below the relative rank cutoff of a pseudoinverse of D'D.
    D = [1.0 0; 0 sqrt(eps()) / 2]
    for variant in (:cache, :comb)
        @test D * vec(nonneg_lsq(D, ones(2); variant, tol=0)) ≈ ones(2)
    end
end

@testset "Pivot convergence on a wide system" begin
    # There are more columns than rows. Check each fit independently
    # since several nonnegative coefficient vectors may give the same fit.
    rng = MersenneTwister(4)
    A = randn(rng, 48, 96)
    X = rand(rng, 96, 4)
    X[X .< 0.7] .= 0
    B = A * X
    for variant in (:none, :cache, :comb)
        fit = nonneg_lsq(A, B; variant)
        @test all(>=(0), fit)
        @test all(isapprox.(eachcol(A * fit), eachcol(B)))
    end
end

@testset "Cached pivot uses the precision of the cross-products" begin
    # This correlation lies between the Float64 and Float32 defaults.
    b = [eps(Float32)]
    A = ones(Float32, 1, 1)
    @test iszero(nonneg_lsq(A, b; variant=:cache))
    @test only(nonneg_lsq(A, b; variant=:cache, tol=0)) === only(b)
    @test only(nonneg_lsq(Float64.(A), b; variant=:cache)) === only(b)
end

@testset "Grouped warm starts" begin
    A = [1.0 1; 0 1]
    B = [1.0 -1 3 2; 2 -1 1 4]
    # Columns 1 and 4 need two passes. Columns 2 and 3 start optimal.
    P = Bool[false false true false; false false true false]
    X = nonneg_lsq(A, B; variant=:comb, P! = P, max_iter=2)
    @test X ≈ [0 0 2 0; 1.5 0 1 3]
    @test P == Bool[false false true false; true false true true]

    # Two passive sets that differ only beyond the first mask word.
    n = 8 * sizeof(UInt64) + 1
    B = zeros(n, 2)
    B[1, :] .= 1
    B[end, 2] = 2
    @test nonneg_lsq(Matrix{Float64}(I, n, n), B; variant=:comb) == B
end
