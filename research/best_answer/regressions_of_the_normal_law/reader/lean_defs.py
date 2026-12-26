"""NormalRegression.lean written over into Python, line by line, beside the
package's log-likelihood of real fits.  40 digits for the Lean side."""
import warnings,sys,numpy as np,mpmath as mp,surpyval as sp
from surpyval import AcceleratedLife,life_models as lm
warnings.simplefilter("ignore"); mp.mp.dps=40; M=mp.mpf; BOT,TOP=M("-inf"),M("inf")
bell=lambda x: mp.exp(-x**2/2)
allArea=mp.quad(bell,[-mp.inf,0,mp.inf])
def area(x): return mp.sqrt(mp.pi/2)*mp.erfc(-x/mp.sqrt(2))      # int_{-inf}^x bell
assert abs(area(M(1))-mp.quad(bell,[-mp.inf,0,1]))<1e-25
def areaE(e): return M(0) if e==BOT else allArea if e==TOP else area(e)
def std(m,s,e): return e if e in(BOT,TOP) else (e-m)/s
def normalChance(m,s,a,b): return (areaE(std(m,s,b))-areaE(std(m,s,a)))/allArea
def normalDens(m,s,y): return bell((y-m)/s)/(s*allArea)
def logEnd(x): return BOT if x<=0 else TOP if x==TOP else mp.log(x)
class Row:  # seen: ("at",y) | ("within",a,b)
    def __init__(s,seen,l,r,n): s.seen,s.l,s.r,s.n=seen,l,r,n
    def legal(s): return s.n>0 and ((s.l<s.seen[1]<=s.r) if s.seen[0]=="at" else (s.l<=s.seen[1]<s.seen[2]<=s.r))
    def says(s): return s.seen[0]=="at" or s.l<s.seen[1] or s.seen[2]<s.r
    def logLik(s,m,sig):
        k=mp.log(normalDens(m,sig,s.seen[1])) if s.seen[0]=="at" else mp.log(normalChance(m,sig,*s.seen[1:]))
        return s.n*(k-mp.log(normalChance(m,sig,s.l,s.r)))
def lineLik(rows,Z,sig,k): return mp.fsum(r.logLik(M(k[0])+mp.fsum(M(float(a))*M(float(b)) for a,b in zip(k[1],z)),sig) for r,z in zip(rows,Z))
def onLog(x,c,l,r,n):   # Row.onLog and logAge, ages
    la=M(0); l0,r0=logEnd(l),logEnd(r)
    seen={0:lambda:("at",mp.log(x[0])),1:lambda:("within",logEnd(x[0]),r0),-1:lambda:("within",l0,logEnd(x[0])),2:lambda:("within",logEnd(x[0]),logEnd(x[1]))}[c]()
    if c==0: la=n*mp.log(x[0])
    return Row(seen,l0,r0,n),la
def online(x,c,l,r,n):
    seen={0:lambda:("at",x[0]),1:lambda:("within",x[0],r),-1:lambda:("within",l,x[0]),2:lambda:("within",x[0],x[1])}[c]()
    return Row(seen,l,r,n),M(0)
worst={};tried={};refused={}
def data(r,normal,N,p,windows):
    Z=np.round(r.normal(size=(N,p)),1)+2.0*(p>0); y=5+.6*(Z.sum(1) if p else 0)+r.normal(size=N)*.7
    x=np.round(y if normal else np.exp(y/3),3); x=np.where(x<=.05,.5,x) if not normal else x
    c=r.choice([0,0,0,1,-1,2],N); hi=x+np.round(r.uniform(.1,1,N),3); lo=x-np.round(r.uniform(.1,2,N),3); lo=lo if normal else np.maximum(lo,.01)
    tl=np.where((r.random(N)<.5)&(windows!="right"),lo,-np.inf if normal else 0.); tr=np.where((r.random(N)<.4)&(windows!="late"),hi+.5,np.inf)
    n=r.integers(1,5,N); return Z,x,hi,c,tl,tr,n
def run(name,seed,fit,normal,design,win,unpack):
    r=np.random.default_rng([seed,100]); p=design; Z,x,hi,c,tl,tr,n=data(r,normal,25,p,win)
    xx=[[a,b] if q==2 else a for a,b,q in zip(x,hi,c)]
    try: m=fit(xx,Z,c,n,tl,tr)
    except Exception as e: refused.setdefault(name,[]).append(str(e)[:70]); return
    sig,k,feat=unpack(m,Z); f=online if normal else onLog; R=[f((M(float(a)),M(float(b))),int(q),M(float(l)),M(float(h)),M(int(w))) for a,b,q,l,h,w in zip(x,hi,c,tl,tr,n)]
    assert all(q[0].legal() for q in R),"not legal"
    lean=lineLik([q[0] for q in R],feat,M(float(sig)),k)-mp.fsum(q[1] for q in R)
    e=abs(float(lean)+float(m.neg_ll()))/max(1,abs(float(lean))); worst[name]=max(worst.get(name,0),e); tried[name]=tried.get(name,0)+1
    if e>1e-8: print(name,seed,"Lean",float(lean),"package",-float(m.neg_ll()),m.params)
P=lambda m:dict(zip(m.parameter_names,m.params))
def lin(m,Z): return P(m)["a"],np.asarray(m.params[3:])
def llin(m,Z): return float(np.log(P(m)["c"])),np.asarray(m.params[3:])
if __name__=="__main__":
    kw=lambda x,Z,c,n,tl,tr:dict(x=x,Z=Z,c=c,n=n,tl=tl,tr=tr)
    for seed in range(25):
      for win in ("late","right","both"):
        run("LogNormalAFT "+win,seed,lambda *a:sp.LogNormalAFT.fit(**kw(*a)),False,1+seed%2,win,lambda m,Z:(m.params[1],(m.params[0],-np.asarray(m.params[2:])),Z))
        run("Normal GeneralLinear "+win,seed,lambda *a:AcceleratedLife(sp.Normal,lm.GeneralLinear).fit(**kw(*a)),True,1+seed%2,win,lambda m,Z:(P(m)["sigma"],lin(m,Z),Z))
        run("LogNormal GeneralLogLinear "+win,seed,lambda *a:AcceleratedLife(sp.LogNormal,lm.GeneralLogLinear).fit(**kw(*a)),False,1+seed%2,win,lambda m,Z:(P(m)["sigma"],llin(m,Z),Z))
    print("worst share off",worst); print("tried",tried); print("refused",{k:(len(v),set(v)) for k,v in refused.items()})
