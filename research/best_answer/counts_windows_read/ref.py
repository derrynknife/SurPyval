"""Reference: the log-likelihood of windowed counts from the masses, by exact partial sums at many digits."""
import mpmath as mp, numpy as np
def loglik(rows,a,q,dps=60):
    """a,q mpf; rows (first,last,low,high,n) with inf. Uses 1-partial sums for tails."""
    top=int(max([1]+[x for r in rows for x in r[:4] if np.isfinite(x)]))+1
    while True:
        with mp.workdps(dps):
            f0=mp.exp(a/q*mp.log1p(-q)) if q>0 else mp.exp(-a)
            w=[mp.mpf(1)]
            for j in range(top): w.append(w[-1]*(a+q*j)/(j+1))
            F=[mp.mpf(0)]
            for x in w: F.append(F[-1]+x)     # F[k]=sum_{y<k} w
            tot=1/f0
            def S(s,b):
                return F[int(b)+1]-F[int(s)] if np.isfinite(b) else tot-F[int(s)]
            ok=True; out=mp.mpf(0)
            for s,b,e,d,n in rows:
                A,B=S(s,b),S(e,d)
                size=max(tot, F[-1]) 
                if A<=size*mp.mpf(10)**(-dps+25) or B<=size*mp.mpf(10)**(-dps+25): ok=False;break
                out+=n*mp.log(A/B)
            if ok: return +out
        dps*=2
        if dps>8000: return None
