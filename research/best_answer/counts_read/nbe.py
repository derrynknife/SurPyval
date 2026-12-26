import re,time,warnings,collections,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _negative_binomial_windows as W
warnings.simplefilter('ignore'); np.seterr(all='ignore'); src=open('nbw.py').read(); import textwrap
body=textwrap.dedent(src.split("while time.time()-T<55:\n")[1].split("    first,last,lo,hi,nn=S;")[0]).replace('continue','raise KeyError')
C=collections.Counter(); T=time.time(); show=0; wrong=[]
for s in list(range(0,4000)):
    if time.time()-T>60: break
    g=dict(np=np,sp=sp,W=W,C=collections.Counter(),s=s)
    try: exec(body,g)
    except KeyError: continue
    R,d=g['R'],g['d']; E={e.kind:e for e in W.edges(R)}; B=max(e.log_likelihood for e in E.values())
    lines={'poisson':(np.linspace(-30,16,6000),lambda t:(t,np.full(t.size,-200.)),R),'log-series':(-np.exp(np.linspace(-30,5,6000)),lambda t:(np.full(t.size,-200.),t),R)}
    last=R if R.all_far else R.ended
    if last is not None: lines['p = 0']=(np.linspace(-30,16,6000),lambda t:(t,np.zeros(t.size)),last)
    top={k:(lambda v:(np.nanmax(v),at[int(np.nanargmax(v))]))(of.at(*ln(at))[0]) for k,(at,ln,of) in lines.items()}
    C['tried']+=1; F=max([v for v,_ in top.values()]+[e.log_likelihood for e in E.values()])
    for k in top:
        if top[k][0]>E[k].log_likelihood+1e-7: C['short: '+k]+=1
        n_peaks=0
    if F>B+1e-7:
        C['best of the edges short']+=1; k=max(top,key=lambda q:top[q][0]); wrong.append((F-B,s,k,top[k][1],{a:round(b.log_likelihood,6) for a,b in E.items()}))
print(dict(C)); [print('  ',w) for w in sorted(wrong,key=lambda w:-w[0])[:5]]
for w in sorted(wrong,key=lambda w:-w[0])[:3]:
    g=dict(np=np,sp=sp,W=W,C=collections.Counter(),s=w[1]); exec(body,g); m=sp.NegativeBinomial.fit(g['d']); print(w[1],'x',g['x'],'c',g['c'],'n',g['n'],'tl',g['low'],'tr',g['tr'],'\n    fit',m.params,-m.neg_ll(),m.maximum,m.maximum_exists,'edges said',max(w[4].values()),'really',max(w[4].values())+w[0])
