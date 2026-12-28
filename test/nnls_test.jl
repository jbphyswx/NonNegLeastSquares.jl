import NonNegLeastSquares.NNLS

const test_allocs = false

@testset "bigfloat" begin
    Random.seed!(5)
    for i in 1:100
        m = rand(1:10)
        n = rand(1:10)
        A = randn(m, n)
        b = randn(m)
        x1 = nnls(A, b)
        x2 = nnls(BigFloat.(A), BigFloat.(b))
        @test x1 ≈ x2
    end
end

@testset "Float32" begin
    Random.seed!(5)
    for i in 1:100
        m = rand(1:10)
        n = rand(1:10)
        A = randn(m, n)
        b = randn(m)
        x1 = nnls(A, b)
        x2 = nnls(Float32.(A), Float32.(b))
        @test x1 ≈ x2
    end
end


@testset "apply_householder!" begin
    # The reflector for (3, 4) maps it to (-5, 0). Apply it to both
    # that column and its orthogonal complement through strided views.
    data = [3.0 4; 1 1; 4 -3]
    u = data[1:2:3, 1]
    up = NNLS.construct_householder!(u, 0.0)
    for col in eachcol(data)
        NNLS.apply_householder!(u, up, view(col, 1:2:3))
    end
    @test data ≈ [-5 0; 1 1; 0 -5]

    if test_allocs
        c = [3.0, 4.0]
        @test @wrappedallocs(NNLS.construct_householder!(c, 0.0)) == 0
        @test @wrappedallocs(NNLS.apply_householder!(u, up, c)) == 0
    end
end

@testset "orthogonal_rotmat" begin
    Random.seed!(3)
    for i in 1:1000
        a = randn()
        b = randn()
        c, s, sig = NNLS.orthogonal_rotmat(a, b)
        @test [c s; -s c] * [a, b] ≈ [sig, 0]
        if test_allocs
            @test @wrappedallocs(NNLS.orthogonal_rotmat(a, b)) == 0
        end
    end
end

if test_allocs
    @testset "nnls allocations" begin
        Random.seed!(101)
        for i in 1:50
            m = rand(20:100)
            n = rand(20:100)
            A = randn(m, n)
            b = randn(m)
            work = NNLS.NNLSWorkspace(A, b)
            @test @wrappedallocs(NNLS.nnls!(work)) == 0
        end
    end
end

@testset "nnls workspace reuse" begin
    Random.seed!(200)
    m = 10
    n = 20
    work = NNLS.NNLSWorkspace(m, n)
    NNLS.nnls!(work, randn(m, n), randn(m))
    for i in 1:100
        A = randn(m, n)
        b = randn(m)
        if test_allocs
            @test @wrappedallocs(NNLS.nnls!(work, A, b)) == 0
        else
            NNLS.nnls!(work, A, b)
        end
        check_kkt(A, b, work.x)
    end

    m = 20
    n = 10
    for i in 1:100
        A = randn(m, n)
        b = randn(m)
        NNLS.nnls!(work, A, b)
        check_kkt(A, b, work.x)
    end
end

if test_allocs
    @testset "non-Int Integer workspace" begin
        m = 10
        n = 20
        A = randn(m, n)
        b = randn(m)
        work = NNLS.NNLSWorkspace(A, b, Int32)
        # Compile
        NNLS.nnls!(work)

        A = randn(m, n)
        b = randn(m)
        work = NNLS.NNLSWorkspace(A, b, Int32)
        @test @wrappedallocs(NNLS.nnls!(work)) == 0
    end
end

@testset "random optimality conditions" begin
    Random.seed!(5)
    for i in 1:5000
        m = rand(1:60)
        n = rand(1:60)
        A = randn(m, n)
        b = randn(m)
        check_kkt(A, b, nnls(A, b))
    end
end

@testset "Simultaneous boundary hits" begin
    # Adding the third column drives both previous coefficients to zero.
    A = [1.0 0 0.25; 0 1 0.25; 0 0 0.25]
    @test vec(nnls(A, ones(3))) ≈ [0, 0, 4]
end
