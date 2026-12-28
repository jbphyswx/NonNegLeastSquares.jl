import NonNegLeastSquares.LHDM

@testset "Float32 and BigFloat" begin
    Random.seed!(5)
    for i in 1:100
        m = rand(1:10)
        n = rand(1:10)
        A = randn(m, n)
        b = randn(m)
        x1 = @inferred LHDM.lhdm(A, b)
        x2 = @inferred LHDM.lhdm(Float32.(A), Float32.(b))
        x3 = @inferred LHDM.lhdm(BigFloat.(A), BigFloat.(b))
        @test x1 ≈ x2
        @test x1 ≈ x3
    end
end

@testset "lhdm allocations" begin
    Random.seed!(101)
    for i in 1:50
        m = rand(20:100)
        n = rand(20:100)
        A = randn(m, n)
        b = randn(m)
        work = @inferred LHDM.LHDMWorkspace(A, b)
        @test @wrappedallocs(LHDM.lhdm!(work)) == 0
    end
end

@testset "lhdm workspace reuse" begin
    Random.seed!(200)
    m = 10
    n = 20
    work = @inferred LHDM.LHDMWorkspace(m, n)
    LHDM.lhdm!(work, randn(m, n), randn(m))
    for i in 1:100
        A = randn(m, n)
        b = randn(m)
        @test @wrappedallocs(LHDM.lhdm!(work, A, b)) == 0
        @test work.x ≈ LHDM.lhdm(A, b)
    end

    m = 20
    n = 10
    for i in 1:100
        A = randn(m, n)
        b = randn(m)
        LHDM.lhdm!(work, A, b)
        @test work.x ≈ LHDM.lhdm(A, b)
    end
end

@testset "non-Int Integer workspace" begin
    m = 10
    n = 20
    A = randn(m, n)
    b = randn(m)
    work = @inferred LHDM.LHDMWorkspace(A, b, Int32)
    # Compile
    LHDM.lhdm!(work)

    A = randn(m, n)
    b = randn(m)
    work = @inferred LHDM.LHDMWorkspace(A, b, Int32)
    @test @wrappedallocs(LHDM.lhdm!(work)) == 0
end

@testset "LHDM guaranteed positive exact solution and use_parallel" begin
    Random.seed!(101)
    m = 10
    n = 20
    for _ in 1:100
        A = randn(m, n)
        x = rand(n)
        b = A * x
        x_sparse = LHDM.lhdm(A, b)
        @test A * x_sparse ≈ b
    end
    k = 5
    for _ in 1:100
        A = randn(m, n)
        x = rand(n, k)
        b = A * x
        x_sparse = @inferred LHDM.lhdm(A, b, use_parallel=true)
        @test A * x_sparse ≈ b
    end
end

@testset "Partial iterates" begin
    A = [1.0 0; 0 1]
    b = [2.0, 1]
    @test LHDM.lhdm(A, b, 1; kmax=1) == [2, 0]
    @test_throws ArgumentError nonneg_lsq(A, b; alg=:lhdm, max_iter=-1)
    for parallel in (false, true)
        X = nonneg_lsq(A, [b -b]; alg=:lhdm, kmax=1, max_iter=1, use_parallel=parallel)
        @test X == [2 0; 0 0]
    end

    # With one column per iteration, the identity gives the exact
    # intermediate solutions as well as the final optimum.
    for (limit, expected) in ((0, [0, 0]), (1, [2, 0]), (2, [2, 1]))
        lh = NNLS.NNLSWorkspace(A, b)
        dm = LHDM.LHDMWorkspace(A, b)
        NNLS.nnls!(lh, limit)
        LHDM.lhdm!(dm, limit; kmax=1)
        for work in (lh, dm)
            @test work.mode == (limit == 2 ? 1 : 3)
            @test work.x == expected
            @test work.rnorm ≈ norm(A*expected - b)
        end
    end
end

@testset "Dependent columns in an LHDM block" begin
    # Column three is the mean of the first two. All four candidates
    # pass the pairwise cosine test, but only three are independent.
    A = [1.0 1 1 0; 1 -1 0 0; 0 0 0 1; 0 0 0 0]
    b = [1.0, 0, 1, 0]
    work = LHDM.LHDMWorkspace(A, b)
    x = LHDM.lhdm!(work, 1)
    @test work.mode == 1
    @test all(>=(0), x)
    @test A*x ≈ b
end
