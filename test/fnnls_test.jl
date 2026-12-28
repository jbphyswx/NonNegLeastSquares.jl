@testset "Fast NNLS cross-products" begin
    A, b, expected = test_case2()
    @test vec(fnnls_gram(A, b)) ≈ expected atol=1e-7
end

@testset "Fast NNLS boundary steps" begin
    A = [1.0 2; 0 1]
    b = [2.0, -1]
    @test iszero(nonneg_lsq(A, b; alg=:fnnls, max_iter=0))
    x = nonneg_lsq(A, b; alg=:fnnls, tol=0, max_iter=1)
    @test vec(x) ≈ [2, 0]

    # The initial correlation is 8, but the positive solution is only 1/2.
    # A dual threshold of 1 must admit the variable and keep it.
    x = nonneg_lsq(fill(4.0, 1, 1), [2.0]; alg=:fnnls, tol=1.0, max_iter=1)
    @test only(x) == 0.5
end
