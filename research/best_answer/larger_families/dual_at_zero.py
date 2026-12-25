"""The dual bound near k = 0, case 1 (cut-off at an exact failure), against the
40-digit profile. Multipliers from the cut-off law's optimum: lambda = 1 for
exact failures below the cut-off, mu_j = -t_j with t_j = F_j/S_j for running
units, and lambda_T for the failures at the cut-off from sum = 0."""
import numpy as np, mpmath as mp
mp.mp.dps = 40
ex=[0.0,0.4,0.9,1.0]; run=[0.2,0.5]
yT=max(ex); nT=ex.count(yT); Ne=len(ex)
# the cut-off law at yT: maximise over rho: Ne log rho + sum rho (y_i - yT) + sum log(1 - e^{rho (s_j - yT)})
f=lambda r: Ne*mp.log(r)+sum(r*(y-yT) for y in ex)+sum(mp.log(1-mp.exp(r*(s-yT))) for s in run)
rho=mp.findroot(lambda r: mp.diff(f,r), 2.8); B=f(rho)
t=[mp.exp(rho*(s-yT))/(1-mp.exp(rho*(s-yT))) for s in run]
lamT=-(Ne-nT-sum(t))/nT
T=sum(y for y in ex if y<yT)+nT*lamT*yT+sum(-tj*s for tj,s in zip(t,run))
print('B',mp.nstr(B,12),'rho',mp.nstr(rho,8),'t',[mp.nstr(v,5) for v in t],'lambda_T',mp.nstr(lamT,6),'-T',mp.nstr(-T,8))
print('check: Ne log(Ne/(-T)) - Ne + sum s0*(mu) =', mp.nstr(Ne*mp.log(Ne/(-T))-Ne+sum(tj*mp.log(tj)-(1+tj)*mp.log(1+tj) for tj in t),12))
def s_k_star(k, tj):
    # sup_u log S_k(u) + tj u, S_k(u) = Q(k, e^{u/k})
    g=lambda u: mp.log(mp.gammainc(k, mp.exp(u/k), mp.inf, regularized=True))+tj*u
    u0=mp.log(tj/(1+tj)); us=[u0+d for d in np.linspace(-1,0.5,301)]
    i=max(range(len(us)),key=lambda i:g(us[i])); return mp.findroot(lambda u: mp.diff(g,u), us[i]) and g(mp.findroot(lambda u: mp.diff(g,u), us[i]))
prof={0.2:-8.053e-01,0.1:-5.678e-01,0.05:-3.904e-01,0.02:-2.192e-01,0.01:-1.339e-01,0.005:-7.916e-02,0.002:-3.814e-02}
for k in (0.2,0.1,0.05,0.02,0.01,0.005,0.002):
    k=mp.mpf(k); a=1-lamT
    D=Ne*mp.log(Ne/(-T))-Ne+nT*k*a*(mp.log(k*a)-1)+sum(s_k_star(k,tj) for tj in t)-Ne*mp.loggamma(1+k)
    p=prof.get(float(k)); print('k',mp.nstr(k,3),' dual bound - B = %.4e' % float(D-B), '  profile - B =', p, '  first-order', '%.4e'%float(-(Ne-sum(t))*k*mp.log(1/k)))
