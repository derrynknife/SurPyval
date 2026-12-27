import sys,json,warnings,signal,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from pan0 import visits
def _l(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,_l); np.seterr(all="ignore"); out=open(sys.argv[3],"w")
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    t,st,i,A=visits(s); Z=np.array([[float(j%2)] for j in i])
    for nm,f in (("panel",lambda:sp.PanelMultiState.fit(t,st,i,transitions=A)),("reg",lambda:sp.PanelMultiStateRegression.fit(t,st,i,Z=Z,transitions=A) if 0 else sp.PanelMultiStateRegression.fit(x=t,s=st,i=i,Z=Z,transitions=A))):
        signal.alarm(90)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=f(); o=[m.maximum,m.maximum_gap is not None,round(float(m.neg_ll()),4)]
            except Exception as e: o=[type(e).__name__,str(e)[:200],0]
        signal.alarm(0); out.write(json.dumps([s,nm,o,[str(q.message)[:200] for q in w]])+"\n"); out.flush()
