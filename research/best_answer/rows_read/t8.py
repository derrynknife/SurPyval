import re
src=open("t5.py").read(); exec(src[:src.index("# (c) the page")]); exec(src[src.index("def rnd"):src.index("for alg in")])
import warnings
def L(m,x,c,n,tl,tr):
    b=m.x; R=lambda t:np.where(np.isneginf(t),1.,np.where(np.isposinf(t),0.,m.sf(np.where(np.isfinite(t),t,1.))))
    return None
for s,q in((46,([0.,0.],1,4,-inf,inf)),(40,([0.,0.],1,4,-inf,inf)),(14,([5.,5.],-1,2,1.,5.)),(56,([2.,6.],2,3,2.,6.)),(33,([2.,6.],2,3,2.,6.))):
    x,c,n,tl,tr=rnd(s,1); 
    for t,D in(("without",dict(x=x,c=c,n=n,tl=tl,tr=tr)),("with",dict(x=np.vstack([x,q[0]]),c=np.r_[c,q[1]],n=np.r_[n,q[2]],tl=np.r_[tl,q[3]],tr=np.r_[tr,q[4]]))):
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always"); m=sp.Turnbull.fit(**D,turnbull_estimator="Kaplan-Meier",max_iter=200000) if s!=0 else 0
        print(s,t,"npmle",m.npmle if hasattr(m,"npmle") else None,"converged",getattr(m,"converged",None),dict(zip(m.x.tolist(),np.round(m.R,4).tolist())),[str(w.message)[:150] for w in W])
