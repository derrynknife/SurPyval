"""Where 100 times draws the line: the range of the second parameter over the failures at the higher point and at the fit."""
import os
exec(open(__file__.replace("ratio.py","spike.py")).read().split("for a,q,s in")[0])
import surpyval.univariate.regression.distributional.fitter as F
old=F._judge_form; R=[]
def spy(bound,fun,verdict,d,held,space,judge):
    seen=[]
    def j(res,at):
        o=judge(res,at); seen.append(o); return o
    v,h=old(bound,fun,verdict,d,held,space,j)
    if h is not None: 
        z=np.asarray(d.Z)[np.asarray(d.c)==0,0]; g=lambda x: float(np.exp(np.ptp(z*np.asarray(space.to_natural(x))[-1])))
        R.append((g(verdict.res.x),g(seen[-1].res.x),h.vanishing,seen[-1].maximum,round(h.rise,3)))
    return v,h
F._judge_form=spy
warnings.simplefilter("ignore")
import sys
for part in (int(sys.argv[1]),):
    for s in range(120):
        x,Z,c=data(part,s)
        for a in Fs:
            k=len(R)
            try: Fs[a].fit(x,Z,c=c)
            except Exception: pass
            if len(R)>k: R[-1]=(a,part,s,len(x))+R[-1]
for r in sorted(R,key=lambda r:r[5]): print(r[:4],"at the fit x%.1f, at the other x%.3g"%(r[4],r[5]),r[6:])
