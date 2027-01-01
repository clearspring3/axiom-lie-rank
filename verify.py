import ast,json,re,itertools as it
from pathlib import Path
import sympy as s
import numpy as np
if not __debug__: raise RuntimeError("Assertions required")
def tensor(g):
    n=7 if g else 6
    pairs=list(it.combinations(range(n),2))
    E=[]
    for i,j in pairs:
        A=s.zeros(n); A[i,j]=1; A[j,i]=-1
        E.append(A)
    if g:
        # Stabilizer of the imaginary octonion cross product in so(7).
        P=s.zeros(7,49)
        for a,b,c in [(1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),(3,4,7),(3,6,5)]:
            for i,j,k in [(a,b,c),(b,c,a),(c,a,b)]:
                P[k-1,7*(i-1)+j-1]=1
                P[k-1,7*(j-1)+i-1]=-1
        I=s.eye(n)
        def defect(A):
            return (A*P-P*(s.kronecker_product(A,I)+s.kronecker_product(I,A))).reshape(343,1)
        N=s.Matrix.hstack(*[defect(A) for A in E]).nullspace()
        assert len(N)==14
        E=[sum((x*A for x,A in zip(v,E)),s.zeros(n)) for v in N]
    B=s.Matrix.hstack(*(A.reshape(n*n,1) for A in E))
    L=(B.T*B).inv()*B.T
    T=[]
    for A,D in it.product(E,repeat=2):
        z=(A*D-D*A).reshape(n*n,1)
        v=L*z
        assert B*v==z and all(x.is_Integer for x in v)
        T.append(list(map(int,v)))
    return np.array(T).reshape((len(E),)*3)

def read(pattern): return json.loads(next(Path('.').glob(pattern)).read_text())
if __name__=='__main__':
    lean=Path('LieAlgebraRecords.lean').read_text()
    for name,n,r in [('g2',14,104),('so6',15,91)]:
        T=tensor(name=='g2')
        A=read(name+'*pure_Z.json')['terms']
        assert np.shape(A)==(r,3,n) and all(type(x)==int and abs(x)<=8 for t in A for a in t for x in a)
        assert np.array_equal(T,np.einsum('ri,rj,rk->ijk',*zip(*A)))
        terms=ast.literal_eval(re.search('def '+name+r'Terms .*? := (\[.*?\n\])',lean,re.S)[1])
        assert len(terms)==r
        for term,t in zip(terms,A):
            assert len(term)==3
            for row,v in zip(term,t):
                assert row==[(i,x) for i,x in enumerate(v) if x]
        for k in range(n):
            triples=ast.literal_eval(re.search('def '+name+'Slice'+str(k)+r' .*? := (.*)',lean)[1])
            d={(i,j):x for i,j,x in triples}
            assert len(d)==len(triples)
            assert all(d.get((i,j),0)==T[i,j,k] for i,j in it.product(range(n),repeat=2))
        print(name,r,'terms verified against matrix brackets and Lean data:',n**3,'coordinates')
