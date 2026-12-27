"""Panel fits of two and three states, and Turnbull curves with windows, on
one tree: seeds 0..79 fixed before any run."""
import sys
src=open(__file__.replace("panels.py","three.py")).read().split("part=int")[0]; exec(src)
def panel(s,back,visits):
    r=np.random.default_rng(7000+s); n=int(r.integers(8,40)); xs=[];st=[];ii=[]
    for u in range(n):
        t=0.;state=1; ages=np.cumsum(r.integers(2,6,visits)).astype(float)
        jumps=[]; 
        while t<40:
            stay=8*r.weibull(1.4); t+=stay
            if state==1: state=2 if r.random()<.7 else 3
            elif state==2: state=1 if back and r.random()<.5 else 3
            jumps.append((t,state))
            if state==3: break
        xs.append(0.);st.append(1);ii.append(u)
        for a in ages:
            q=[z for (w,z) in jumps if w<=a]; now=q[-1] if q else 1
            xs.append(a);st.append(now);ii.append(u)
            if now==3: break
    return xs,st,ii
T0=[(1,2),(1,3),(2,3)]
part=int(sys.argv[1])
for s in range(80):
    if s%4!=part: continue
    v=[1,2,4][s%3]
    x,st,i=panel(s,False,v)
    show(f"P {s} {v}",lambda:sp.PanelMultiState.fit(x,st,i,transitions=T0))
    if s<32:
        for d in ("W","LN"):
            show(f"PP {s} {v} {d}",lambda:sp.multistate.ParametricPanelMultiState.fit(x,st,i,transitions=T0,dist=D[d]))
    r=np.random.default_rng(9000+s); m=int(r.integers(5,40)); a=np.round(10*r.weibull(1.5,m),int(r.integers(0,3)))+.5
    lo=np.maximum(a-r.integers(0,4,m),0.); hi=a+r.integers(0,4,m); X=np.column_stack([lo,hi]); c=np.where(lo==hi,0,2)
    kw={}
    if s%2: kw["tl"]=np.where(r.random(m)<.6,np.maximum(lo-r.integers(1,4,m),0),0.)
    if s%4==3: kw["tr"]=np.where(r.random(m)<.6,hi+r.integers(1,5,m),np.inf)
    try:
        q=sp.Turnbull.fit(X,c=c,turnbull_estimator="Kaplan-Meier",**kw); w=q.maximum_check()
        print(json.dumps([f"T {s}",str(getattr(q,"maximum",None))+"/"+str(getattr(q,"maximum_exists",None))[:80]+"/"+str(w.status),None,[float(z) for z in q.R],0]),flush=True)
    except Exception as E: print(json.dumps([f"T {s}",type(E).__name__,None,str(E)[:160],0]),flush=True)
