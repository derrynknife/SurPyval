"""Theorem 1's loss against its bound in 150 digits, and the exactness of the condition for a best answer."""
import mpmath as mp,numpy as np; mp.mp.dps=150
f=lambda k:mp.log(k)-mp.psi(0,k); A=lambda k:k*k*mp.psi(1,k)-k; w=0
for e in np.linspace(-6,3,46):
    s=mp.mpf(10)**e; u=2*s
    for _ in range(12): u=u-(f(1/u)-s)/A(1/u)
    us=u
    for rel in (1e-1,1e-3,1e-8,1e-15,.9):
        u=us*(1+mp.mpf(rel)); d=f(1/u)-s
        if 2*d<u:
            L=lambda k:-(mp.loggamma(k)+k-k*mp.log(k))-k*s; w=max(w,(L(1/us)-L(1/u))/(2*d*d/(u*(u-2*d))))
print("loss over its bound, at most",mp.nstr(w,5))
# a unit running later than failures all at one age: the likelihood against more and more narrow laws, and at the same age
mp.mp.dps=40
def best(run,k):
    from scipy.optimize import minimize_scalar
    L=lambda t:float(3*(k*mp.log(k/mp.exp(t))-k/mp.exp(t)-mp.loggamma(k))+sum(mp.log(mp.gammainc(k,k*c/mp.exp(t),regularized=True)) for c in run))
    return max(-minimize_scalar(lambda t:-L(t),bounds=(-.5/np.sqrt(k)*4,2),method="bounded",options=dict(xatol=1e-9)).fun,-minimize_scalar(lambda t:-L(t),bounds=(-3/np.sqrt(k),3/np.sqrt(k)),method="bounded").fun)
for run in([1.],[.5,1.],[1.001],[2.]): print("three failures at 1, running",run,[round(best(run,10.**e),3) for e in(-2,-1,0,1,2,4,6,8)])
