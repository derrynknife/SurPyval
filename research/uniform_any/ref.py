"""independent: rows as sets S in windows W; L(a,b)=sum w [log|S&I| - log|W&I|] (|S&I| -> 1 for a known age in I)"""
import numpy as np
inf=np.inf
def ln(s,e,a,b): return np.minimum(e,b)-np.maximum(s,a)
def L(R,a,b):
    """R: s,e,tl,tr,w,exact arrays; a,b broadcast scalars"""
    s,e,tl,tr,w,x=R
    if not a<b: return -inf
    S=np.where(x,np.where((s>=a)&(s<=b),1.,0.),ln(s,e,a,b)); W=ln(tl,tr,a,b)
    if np.any(S<=0) or np.any(W<=0): return -inf
    return float(np.sum(w*(np.log(S)-np.log(W))))
def rows(r,kind,n):
    """random rows; kind bits: 1 run 2 left 4 range 8 exact 16 tl 32 tr"""
    out=[]
    while len(out)<n:
        t=round(r.uniform(1,9),1); k=[q for q,b in(("r",1),("l",2),("i",4),("x",8)) if kind&b]; q=k[r.integers(len(k))]
        tl=round(t-r.uniform(.2,5),1) if kind&16 and r.random()<.7 else -inf; tr=round(t+r.uniform(.2,5),1) if kind&32 and r.random()<.7 else inf
        g1,g2=round(r.uniform(.1,2),1),round(r.uniform(.1,2),1)
        s,e={"r":(t,tr),"l":(tl,t),"i":(max(t-g1,tl),min(t+g2,tr)),"x":(t,t)}[q]
        if q!="x" and not s<e: continue
        out.append((s,e,tl,tr,float(r.integers(1,4)),q=="x"))
    R=[np.array(v) for v in zip(*out)]; R[5]=R[5].astype(bool); return R
