import numpy as np, surpyval as sp, warnings, time, sys
import surpyval.univariate.regression._fit_skeleton as sk
warnings.simplefilter("ignore")
M={"PO":sp.PO(sp.LogLogistic),"LPO":sp.LogisticPO,"AFT":sp.AFT(sp.LogLogistic)}
own=sk._without_a_search
def sample(seed,rows,n,p,logged):
    r=np.random.default_rng(seed); Z=r.normal(size=(n,p)); u=r.logistic(size=n)
    y=(u-Z@np.full(p,.5))/2.5
    x=10*np.exp(y) if logged else y
    end=(10*np.exp(r.normal(0.3,.6,n)) if logged else r.normal(.3,.6,n))
    c=np.zeros(n,int)
    if rows=="status":
        return end,Z,np.where(x>end,1,-1),r.integers(1,4,n)
    if rows!="fail": c,x=(x>end).astype(int),np.minimum(x,end)
    x=np.column_stack([x,x]).astype(float)
    if rows in("looks","mixed"):
        l=(c==0)&(r.random(n)<(.5 if rows=="mixed" else 2)); f=r.random(n)<.3
        if logged: x[l&~f]*=[.8,1.3]; x[l&f]*=1.4
        else: x[l&~f]+=[-.2,.3]; x[l&f]+=.4
        c[l&~f]=2; c[l&f]=-1
    return x,Z,c,r.integers(1,4,n)
def fit(m,a):
    x,Z,c,n=a; t=time.perf_counter()
    try: f=m.fit(x,Z,c=c,n=n)
    except Exception as e: f=e
    return f,time.perf_counter()-t
if __name__=="__main__":
  for k,m in M.items():
    for rows in("fail","run","looks","mixed","status"):
      for n in(12,30,200):
        w=[0]*6;notes=[];T=[0,0]
        for s in range(12):
            a=sample(s,rows,n,2,k!="LPO")
            sk._without_a_search=own; g,tg=fit(m,a)
            sk._without_a_search=lambda*_:None; h,th=fit(m,a)
            T[0]+=tg;T[1]+=th
            if isinstance(g,Exception) or isinstance(h,Exception):
                if type(g)!=type(h) or str(g)!=str(h): notes.append((s,"err",str(g)[:150],str(h)[:150]))
                else: notes.append((s,"both",type(g).__name__))
                continue
            d=g.optimizer=="direct"; w[0]+=d
            if not d: notes.append((s,g.optimizer,g.maximum,h.maximum)); continue
            w[1]=max(w[1],g.neg_ll()-h.neg_ll()); w[2]=max(w[2],h.neg_ll()-g.neg_ll())
            sg,sh=g.standard_errors(),h.standard_errors()
            w[3]=max(w[3],np.max(np.abs(g.params-h.params)/sg)); w[4]=max(w[4],np.max(np.abs(sg/sh-1)))
            if g.maximum!=h.maximum: notes.append((s,g.maximum,h.maximum))
            w[5]=max(w[5],g.maximum_gap)
        print(k,rows,n,"direct",w[0],"below %.1e above %.1e par %.1e se %.1e gap %.1e"%tuple(w[1:]),"ms %.0f %.0f"%(T[0]/12e-3,T[1]/12e-3),notes,flush=True)
