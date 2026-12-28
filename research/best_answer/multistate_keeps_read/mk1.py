# memory that kept refits hold as the covariates asked for change; order of queries; threads. seeds first
import tracemalloc,warnings,threading,sys,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.multistate import MultiStateProportionalHazards as C,ParametricMultiState as P,ParametricMultiStateRegression as R
def spells(n,seed):
    r=np.random.default_rng(seed); rows=[]
    for i in range(n):
        z=r.normal(); a,b,e=10*r.weibull(1.5)*np.exp(-.3*z),14*r.weibull(1.2),r.uniform(5,20); f=min(a,b,e); to="ill" if f==a else "dead" if f==b else None; rows.append((0.,f,"well",to,i,z))
        if to=="ill": l=f+6*r.weibull(1.1); rows.append((f,min(l,e+f),"ill","dead" if l<e+f else None,i,z))
    tl,x,s,ev,u,z=zip(*rows); return dict(x=x,e=list(ev),state=list(s),tl=tl,i=u),np.array(z)[:,None]
k,Z=spells(200,1); m=C.fit(Z=Z,**k); n_boot=20
tracemalloc.start(); s0=tracemalloc.get_traced_memory()[0]
for j in range(9):
    m.cb([2.,7.],[float(j)/3],"ill",method="bootstrap",n_boot=n_boot,random_state=1)
    if j in(0,1,2,4,8): print("Cox, 200 units,",j+1,"covariate rows: held %.2f MB a refit"%((tracemalloc.get_traced_memory()[0]-s0)/n_boot/1e6),flush=True)
tracemalloc.stop()
for clock in("forward","reset"):
    k2,Z2=spells(60,2); f=R.fit(Z=Z2,**k2,clock=clock); g=R.fit(Z=Z2,**k2,clock=clock)
    a=f.cb([2.,7.],[1.],"ill"); f.cb([2.,60.],[1.],"ill"); f.cb([.1],[1.],"dead"); b=f.cb([2.,7.],[1.],"dead"); g.cb([2.,60.],[1.],"ill"); c=g.cb([2.,7.],[1.],"dead"); print(clock,"order of queries: greatest difference",np.abs(b-c).max())
sys.setswitchinterval(1e-6); E=[]; T0=P.fit(**spells(40,3)[0])
def go(t):
    for q in range(60):
        try: T0.occupancy_se(float(1+(q*t+t)%13),"ill")
        except BaseException as e: E.append(repr(e)[:90])
T=[threading.Thread(target=go,args=(t,)) for t in range(1,9)]; [t.start() for t in T]; [t.join() for t in T]; print("threads, Wald: errors",len(E),set(E))
