import warnings,itertools,numpy as np,mpmath as mp
warnings.simplefilter("ignore")
import surpyval;print(surpyval.__file__)
from surpyval.recurrent import JointFrailty
mp.mp.dps=25
# six units: entry, end, died, events, covariate
U=[(0,9.,1,[2.,5.],0),(3.,8.,1,[4.,4.5,7.],1),(5.,12.,0,[],0),(1.,2.5,1,[],1),(6.,15.,0,[8.,14.],0),(2.,20.,1,[3.,6.,9.,15.],1)]
x=[];i=[];c=[];z=[];tl=[]
for k,(e,X,d,t,Z) in enumerate(U):
    x+=[*t,X];i+=[k]*(len(t)+1);c+=[0]*len(t)+[1];z+=[[Z]]*(len(t)+1);tl+=[e]*(len(t)+1)
term={k:u[2] for k,u in enumerate(U)}
def own(p,fam,divide=True):
    rs,rk,ts,tk,th,al,b,g=map(mp.mpf,map(float,p)); tot=mp.mpf(0)
    for e,X,d,t,Z in U:
        A=((X/rs)**rk-(e/rs)**rk)*mp.exp(b*Z);B=(X/ts)**tk*mp.exp(g*Z);C=(mp.mpf(e)/ts)**tk*mp.exp(g*Z)
        lr=sum(mp.log(rk/rs)+(rk-1)*mp.log(s/rs)+b*Z for s in t)+(d*(mp.log(tk/ts)+(tk-1)*mp.log(X/ts)+g*Z))
        k=1/th
        dens=(lambda w:k*w-k*mp.exp(w)+k*mp.log(k)-mp.loggamma(k)) if fam=="gamma" else (lambda w:-w*w/2/th-mp.log(2*mp.pi*th)/2)
        P=[-80,-40,-20,-10,-6,-4,-3,-2,-1,-.5,0,.5,1,2,3,4,6,10,20]
        num=mp.quad(lambda w:mp.exp(dens(w)+(len(t)+al*d)*w-A*mp.exp(w)-B*mp.exp(al*w)),P)
        den=mp.quad(lambda w:mp.exp(dens(w)-C*mp.exp(al*w)),P) if divide and e>0 else mp.mpf(1)
        tot+=lr+mp.log(num)-mp.log(den)
    return tot
w=0
for fam in("gamma","lognormal"):
    m=JointFrailty.fit(x,z,i,c,terminal=term,tl=tl,family=fam); print(fam,m.parameter_names,np.round(m.params,3).tolist(),m.maximum)
    q=np.array([4.,1.3,14.,1.8,1.5,1.,.3,-.4]); print("   how much the division is: with %.4f without %.4f"%(own(q,fam),own(q,fam,False)))
    for th,al in itertools.product((.2,1.5),(-1.5,0.,.5,1.,2.5)):
        p=np.array([4.,1.3,14.,1.8,th,al,.3,-.4]); a=-m._neg_ll(p); o=float(own(p,fam)); w=max(w,abs(a-o)); print("   theta %.1f alpha %4.1f package %.9f own %.9f diff %.0e"%(th,al,a,o,a-o))
print("largest difference",w)
