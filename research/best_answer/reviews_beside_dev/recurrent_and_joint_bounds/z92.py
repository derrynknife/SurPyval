"""The ends on z itself (no loss near 0 and 1), beside the climbs of true92.py, with the likelihood at the last point taken"""
import json,glob,sys,warnings,textwrap,numpy as np; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from surpyval.degradation import DegradationAnalysis as D; import surpyval.degradation._induced_lr as I
T={tuple(d['k']):d for f in glob.glob('rb/t92_*.jl') for s in open(f) for d in [json.loads(s)] if 'z' in d}
src=open("rb/run92.py").read().split('if WHAT=="deg":')[1].split("        for age in")[0].split("for j in range(P,80,Q):\n")[1]; src=textwrap.dedent(src.split("        try: m=")[0])
o=I._finished; rec=[]
def fin(fit,row,end,way,half,seen):
    v=o(fit,row,end,way,half,seen); rec.append((way,float(np.tan(end)),float(np.tan(v)))); return v
I._finished=fin; S=[];big=0
for j in range(80):
    ns=dict(np=np,j=j); exec(src,ns)
    try: m=D.fit(ns["t"],ns["y"],ns["i"],threshold=ns["th"],path=ns["path"])
    except Exception: continue
    al=(.05,.2,.01)[j%3]; bd=("two-sided","two-sided","lower","upper")[(j//4)%4]; on=("ff","sf")[j%2]
    for age in (900.,1500.,2500.):
        if (j,age) not in T: continue
        rec.clear(); m.induced_cb(age,on=on,alpha_ci=al,bound=bd)
        for way,a,b in rec: t=T[j,age]['true'][int(way>0)]; S.append((way*(t-b),way*(b-a),j,age,way,b,t))
print(len(S),'ends; largest carry',max(s[1] for s in S)); S.sort(); print('beyond mine'); [print(s) for s in S[:8]]; print('short of mine'); [print(s) for s in S[-8:]]
