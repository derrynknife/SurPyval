exec(open("t5.py").read().split("for alg in")[0].replace("for k in(0,300):","for k in():"))
# where windows make the estimate move: same likelihood? same ages?
def ll(m,x,c,n,tl,tr):
    F=lambda t:1-np.where(np.isneginf(t),1.,np.where(np.isposinf(t),0.,m.sf(np.where(np.isfinite(t),t,1.))))
    return None
big=0
for s in range(60):
    x,c,n,tl,tr=rnd(s,1); K=dict(turnbull_estimator="Kaplan-Meier")
    a=sp.Turnbull.fit(x=x,c=c,n=n,tl=tl,tr=tr,**K); out=[]
    for q in(([0.,0.],1,4,-inf,inf),([2.,6.],2,3,2.,6.),([5.,5.],-1,2,1.,5.)):
        b=sp.Turnbull.fit(x=np.vstack([x,q[0]]),c=np.r_[c,q[1]],n=np.r_[n,q[2]],tl=np.r_[tl,q[3]],tr=np.r_[tr,q[4]],**K)
        G=np.arange(.5,13,.5); D=np.abs(a.sf(G)-b.sf(G)); out.append((float(np.nanmax(D)),b.log_likelihood-a.log_likelihood if hasattr(a,"log_likelihood") and not callable(a.log_likelihood) else None,sorted(set(b.x)-set(a.x))))
    if max(o[0] for o in out)>1e-4: print(s,[(round(o[0],4),o[1],o[2]) for o in out])
