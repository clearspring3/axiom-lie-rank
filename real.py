from verify import tensor,read,np,it
from scipy.linalg import qr
from fractions import Fraction as F
import subprocess
d=read('g2*72*json')
A=np.array([d[k+'_dyadic_int'] for k in 'UVW'],dtype=object)
assert A.shape==(3,72,14) and all(type(x)==int and abs(x)<2**37 for x in A.flat)
T=tensor(True)
M=14**3
S=2**35
Q=2**24
U,V,W=A
res=[sum(U[:,i]*V[:,j]*W[:,k])-int(T[i,j,k])*S**3 for i,j,k in np.ndindex(T.shape)]
J=np.zeros((M,A.size))
for p,r,i in np.ndindex(A.shape):
    x=[a[r].astype(float)/S for a in A]
    x[p]=np.eye(14)[i]
    J[:,(p*72+r)*14+i]=np.einsum('i,j,k->ijk',*x).ravel()
idx=np.sort(qr(J,pivoting=True,mode='economic')[2][:M])
assert len(set(idx))==M
Y=np.rint(Q*np.linalg.inv(J[:,idx]))
assert np.max(abs(Y))<2**30
Y=Y.astype(np.int64)
norm=F(int(np.abs(Y).sum(axis=1).max()),Q)
alpha=F(max(abs(Y@np.array(res,dtype=object))),Q*S**3)
print('Y norm, alpha',float(norm),float(alpha),flush=True)
buf=A.astype(np.int64).tobytes()+idx.astype(np.int64).tobytes()+Y.tobytes()
defect=F(int(subprocess.check_output(['./defect'],input=buf)),Q*S*S)
rho=F(1,10**9)
k=defect+norm*432*rho*(F(max(abs(A.flat[i]) for i in range(A.size)),S)+rho)
print('defect, contraction, radius, margin',*map(float,[defect,k,rho,rho-alpha-k*rho]))
assert k<1 and alpha+k*rho<rho
print('G2 real upper bound 72 verified')
