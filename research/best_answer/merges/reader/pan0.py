import sys,warnings,numpy as np,surpyval as sp
def visits(s):
    r=np.random.default_rng([s,2600]); n=int(r.choice([5,8,20,50])); x=np.round(r.weibull(1.5,n)*10,1)+.1; e=[None if r.random()<.3 else str(r.choice(["a","b"])) for _ in range(n)]; c=np.array([1 if v is None else 0 for v in e]); 
    if s%3==0: r.uniform(0,.9,n)
    q=(c==0)&(r.random(n)<.4); st=[];t=[];i=[]
    for j in range(int(r.choice([4,10,25]))):
        z=0;u=0.
        for _ in range(int(r.integers(2,5))):
            i.append(j);t.append(round(u,2));st.append(z);u+=r.exponential(2)+.1;z=min(2,z+int(r.random()<.45)) if s%2 else (2 if r.random()<.2 else int(r.integers(0,2)) if z!=2 else 2)
            if st[-1]==2: break
    return t,st,i,[(0,1),(1,2)] if s%2 else [(0,1),(1,0),(0,2),(1,2)]
if __name__=="__main__":
    t,st,i,A=visits(0); print(list(zip(i,t,st)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=sp.PanelMultiState.fit(t,st,i,transitions=A); print(m.maximum,m.maximum_gap,m.neg_ll()); print([a for a in dir(m) if "param" in a or "intens" in a][:12]); print(getattr(m,"params",None),"\n",[str(q.message) for q in w])
        try: print(m.maximum_check())
        except Exception as e: print(e)
