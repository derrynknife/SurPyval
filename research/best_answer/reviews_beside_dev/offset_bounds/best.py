"""_best: is the free number found, and is its last step a small one? Slope at what is returned, over its own standard error; new against 9756d11e3's"""
import sys,warnings,json; warnings.simplefilter('ignore'); sys.path.insert(0,'ob'); import numpy as np; from run import case
import surpyval.univariate.parametric.fitters._offset_bounds as ob, surpyval.univariate.parametric.fitters._offset_floor as F
real=F._best; S=[]
def watch(data,chart,held,s,x):
    y=real(data,chart,held,s,x)
    with np.errstate(all='ignore'):
        # one Newton step from what it gave, by the function itself with a loop of one
        rows=data.rows; ahead=chart.reached(rows.d,s,s)[0]; on=held.on(chart,chart.ages(rows.d,s,s),s,s); g=np.broadcast_to(on.g[0].mid,ahead.shape); h=np.broadcast_to(on.h[0].mid,ahead.shape); n=np.where(ahead,rows.n.mid,0.); many=rows.failed if held.shape else 0.
        z=np.where(ahead,y[:,None]*g+h,0.); one,two=F._terms(rows,z); f=-np.sum(one*g*n,1)-many/y; M=np.sum(two*g*g*n,1)+many/y**2
        if data.twos is not None:
            t=data.twos; by=F._by_two(held,t,chart,s,s); G,H=(tuple(v.mid for v in p[0]) for p in by); z,D=(y[:,None]*a+b for a,b in zip(G,H)); a,b,c=F._between(F._NUMBERS[rows.name],z,D); e=G[0],G[0]+G[1]; f=f-np.sum((b*e[1]-a*e[0])*t.n.mid,1); M=M+np.sum(c(*e)*t.n.mid,1)
        S.append(np.c_[np.abs(f)/np.sqrt(M),np.abs(f/M/y),s,y,np.full(len(y),held.shape),np.full(len(y),j)])
    return y
F._best=watch
for j in range(int(sys.argv[1]),int(sys.argv[2])):
    nm,D,kw,r,u=case(j)
    try: M=D.fit(offset=True,**kw); o=ob.offset_bounds(M)
    except Exception: continue
    if o is None: continue
    x=kw['xl'][kw['xl']==kw['xr']]; w=(True,True)
    for c in(1.642,3.841,6.635):
        for p in(.01,.5): o.quantiles(np.array([p]),None,c,w)
        o.band(np.array([x.min()-.03*np.ptp(x),np.median(x)]),None,'sf',c,w)
        for q in M.param_map: o.parameter(q,c,w)
A=np.concatenate(S); v=A[:,0]; print(len(v),'cells; not a number',np.isnan(v).sum(),'; slope over its error: over 1e-6',(v>1e-6).sum(),'over 1e-3',(v>1e-3).sum(),'over .05',(v>.05).sum(),'over 1',(v>1).sum()); i=np.argsort(-np.nan_to_num(v,nan=1e99))[:12]; print(A[i])
b=np.isnan(v)|(v>1); import collections; print(collections.Counter((int(a),int(q)) for a,q in A[b][:,[5,4]])); k=v>1; print(A[k][::25]); np.save('ob/best.npy',A[b])
