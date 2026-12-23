using SparseArrays, LinearAlgebra, SymRCM, Plots, Printf
using MatrixDepot: matrixdepot

function picture(A, folder, name)
    n = size(A,1)
    m = min(n,900)
    mask = zeros(m,m)
    for j in 1:n, k in nzrange(A,j)
        mask[cld(rowvals(A)[k]*m,n), cld(j*m,n)] = 1
    end
    fig = heatmap(mask, c=[:white,:navy], clims=(0,1), yflip=true,
                  aspect_ratio=:equal, axis=false, colorbar=false, size=(900,900))
    savefig(fig, joinpath(folder, name * ".png"))
end

function reorder(A,b)
    p = symrcm(A)
    return p, A[p,p], b[p]
end

function report(label, steps...)
    t = sum(s.time for s in steps)
    mb = sum(s.bytes for s in steps)/2^20
    @printf("%s  %.6f с   %.3f MiB\n", label, t, mb)
end

function trial(A,b,id,rcm)
    r = rcm ? (@timed reorder(A,b)) : nothing
    p,B,c = rcm ? r.value : (id,A,b)
    f = @timed cholesky(B; perm=id)
    mul = @timed B*c
    sol = @timed f.value \ c
    back = rcm ? (@timed restore(p,mul.value,sol.value)) : nothing
    y,x = rcm ? back.value : (mul.value, sol.value)
    return (;r,f,mul,sol,back,y,x,B)
end

function restore(p,y,x)
    u,v = similar(y),similar(x)
    u[p],v[p] = y,x
    return u,v
end

function run_case(A,b,id,rcm,folder)
    GC.gc()
    s = trial(A,b,id,rcm)
    println(rcm ? "\nС RCM" : "\nБез перестановки")
    r = rcm ? (s.r,) : ()
    back = rcm ? (s.back,) : ()
    rcm && report("RCM и перестановка A, b", s.r)
    report("Холецкий", s.f)
    report("Итого до получения L", r..., s.f)
    report("Умножение", s.mul)
    report("Решение", s.sol)
    rcm && report("Возврат к исходному порядку", s.back)
    report("Итого за все вычисления", r..., s.f, s.mul, s.sol, back...)
    L = dropzeros!(sparse(s.f.value.L))
    k = nnz(L)
    println("nnz(L) = ", k)
    tag = rcm ? "rcm" : "original"
    picture(s.B,folder,tag)
    picture(L,folder,"L_"*tag)
    return k,s.y,s.x
end

function compare(A,name)
    n = size(A,1)
    density = 100.0*nnz(A)/n^2
    @printf("\n%s   %d x %d   nnz = %d   %.5f%%\n", name,n,n,nnz(A),density)
    issymmetric(A) || error("Матрица несимметрична")
    folder = mkpath(joinpath(@__DIR__,replace(name,"/"=>"_")))
    b,id = collect(1.0:n),collect(1:n)
    k,y,x = run_case(A,b,id,false,folder)
    kr,yr,xr = run_case(A,b,id,true,folder)
    println("Изменение nnz(L) = ", kr-k, "   Совпадение результатов: ", y ≈ yr, ", ", x ≈ xr)
end

function main(M,sizes...)
    A = dropzeros!(convert(SparseMatrixCSC{Float64,Int}, matrixdepot(M)))
    for n in sizes
        B = n == size(A,1) ? A : A[1:n, 1:n]
        compare(B, "$M $n")
    end
end

# Укажите id матрицы и размеры , например main("ND/nd3k", 6000)
main("ND/nd6k", 10000, 6000, 3000)
