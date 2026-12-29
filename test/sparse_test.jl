using SparseArrays: sparse

# test simple solving
Random.seed!(1234)
sA = sprand(20, 20, 0.1) + 0.001 * I
b = rand(20)
A = collect(sA)

@test fnnls(sA, b) ≈ fnnls(A, b)
@test nnls(sA, b) ≈ nnls(A, b)
@test pivot(sA, b) ≈ pivot(A, b)
@test nonneg_lsq(sA,b;alg=:pivot, variant=:cache) ≈ nonneg_lsq(A,b;alg=:pivot, variant=:cache)

@testset "Sparse matrix with strided RHS" begin
    for T in (Float32, Float64)
        A = sparse(T[1 1; 0 1; 0 0])
        storage = T[1, 99, 2, 99, 0, 99]
        b = view(storage, 1:2:6)
        for variant in (:none, :cache, :comb)
            X = nonneg_lsq(A, b; variant)
            @test vec(X) ≈ T[0, 1.5]
            @test eltype(X) == T
        end
        @test vec(nonneg_lsq(sparse(T[1 1; 1 2]), T[2, 3])) ≈ T[1, 1]
        @test storage == T[1, 99, 2, 99, 0, 99]
    end
end
