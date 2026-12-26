"""prove() on random samples against a scan of my own; and prove() for a value 0.001 too low. Seed 20261231."""
import re,numpy as np
src=open('normal_bounds.py').read().split("low={'ceiling'")[0].replace('20261228','20261231'); exec(src)
yes=no=none=above=low=0
for i in range(50):
    R=sample();Q=nc.Rows(*R)
    if len(Q.n)==0: continue
    fit=Q.best_found(120)
    if fit is None: none+=1;continue
    ok,n,why=Q.prove(fit['value'],limit=3000)
    if not ok: no+=1;continue
    yes+=1; S=(Q.a,Q.e,Q.l,Q.r,Q.n)
    top=max(ridge(S,k) for k in np.geomspace(1e-5,1e6,150)); above+=top>fit['value']+1e-6+1e-9*abs(top)
    low+=Q.prove(fit['value']-1e-3,limit=600)[0]
print('proven',yes,'not',no,'no hump',none,'| own scan above a proven best',above,'| proven 0.001 too low',low)
