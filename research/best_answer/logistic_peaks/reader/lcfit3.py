"""Fits called "verified": is any member higher by more than 1e-6?  A dense grid and
climbs, by the package's likelihood (checked in lceil2.py).  And the boxes needed."""
import sys,warnings,numpy as np,surpyval as sp; from collections import Counter; from scipy.optimize import minimize
sys.argv=[sys.argv[0],"0","0"]+sys.argv[1:]; exec(open("../wt/lceil3.py").read().split("low=Counter()")[0]); warnings.simplefilter("ignore")
C_=Counter(); hi=[]; boxes=[]; why=Counter(); o=C.prove
def spy(ages,level,b,a,**k):
    f=o(ages,level,b,a,**k); boxes.append(f.work/len(ages.y)); why[f.why]+=1; return f
C.prove=spy
for seed in range(int(sys.argv[3]),int(sys.argv[4])):
    r=np.random.default_rng([seed,141]); D=data(r,("any","any","exact","range")[seed%4]); law=(sp.LogLogistic,sp.Logistic)[seed%2]
    if law is sp.Logistic: D={k:(np.log(v) if k in("x","tl","tr") else v) for k,v in D.items()}
    try: m=law.fit(**D)
    except Exception as e: C_["refused "+type(e).__name__]+=1; continue
    C_[m.maximum]+=1
    if m.maximum!="verified": continue
    A=P.ages_of(m.dist,m.surv_data); L=-m.neg_ll(); g=np.exp(np.linspace(-6,11,240)); t=np.linspace(-1.2,1.2,161); B=np.repeat(g,161); a=B*np.tile(t,240)+np.where(np.abs(np.tile(t,240))>.6,np.sign(np.tile(t,240))*20,0); V=np.concatenate([P.likelihood(A,B[i:i+4000],a[i:i+4000]) for i in range(0,len(B),4000)]); V=np.where(np.isfinite(V),V,-inf)
    best=V.max()
    for j in np.argsort(-V)[:400:40]:
        z=minimize(lambda q:-float(np.nan_to_num(P.likelihood(A,np.exp(q[0]),q[1])[0],nan=-1e300)),[np.log(B[j]),a[j]],method="Nelder-Mead",options=dict(maxiter=600,xatol=1e-10,fatol=1e-13)); best=max(best,-z.fun)
    if best>L+1e-6+1e-13*abs(L): hi.append((seed,law.name,best-L,L))
print(dict(C_)); print("higher than a verified fit:",len(hi),hi[:5]); q=np.array(boxes); print("ends of the proof",dict(why)); print("boxes: median %.0f, 80%% %.0f, 90%% %.0f, 99%% %.0f, most %.0f"%tuple(np.quantile(q[q>0],[.5,.8,.9,.99,1])))
