"""AcceleratedLife's laws through log_window: against 400 digits by the law's own H, values and slopes."""
import sys; sys.path.append(sys.argv[1])
import mpmath as mp,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); mp.mp.dps=200; from autograd import grad
from surpyval.univariate.regression import _likelihood as L
E=mp.exp; nH=lambda z:-mp.log(mp.erfc(z/mp.sqrt(2))/2)
law={"Weibull":lambda x,a,b:(x/a)**b,"Normal":lambda x,a,b:nH((x-a)/b),"Gumbel":lambda x,a,b:E((x-a)/b),"LogNormal":lambda x,a,b:nH((mp.log(x)-a)/b),"Logistic":lambda x,a,b:mp.log1p(E((x-a)/b))}
r=np.random.default_rng(20461421); W={}; n=0
while n<500:
    k=list(law)[int(r.integers(5))]; b=float(10**r.uniform(-1.5,.8)); mu=float(r.uniform(-1,1)); be=float(r.uniform(-1.5,1.5)); z=float(r.uniform(.5,3)); lo=float(10**r.uniform(-1,2)); hi=lo*(1+10**float(r.uniform(-9,1.5)))
    F=sp.AcceleratedLife(getattr(sp,k),sp.life_models.Power)
    # by the model's own H at 200 digits: life = a z^n; the law's parameter from it
    A=float(10**mu); names=getattr(F,"param_map",None); 
    if n==0: print("parameters",names)
    vec=np.array([1.,b,A,be]); f=lambda u:L.model_log_window(F,np.array([lo]),np.array([hi]),np.array([[z]]),*[u[i] for i in range(4)])[0]
    got=float(f(vec)); s=np.asarray(grad(f)(vec)); a_i,n_i,s_i=2,3,[1]
    def ex(*u):
        life=u[0]*mp.mpf(z)**u[1]; loc=mp.log(life) if k=="LogNormal" else life
        h1,h2=(law[k](mp.mpf(t),loc,u[2]) for t in (lo,hi)); return -h1+mp.log(-mp.expm1(h1-h2))
    U=[mp.mpf(vec[a_i]),mp.mpf(vec[n_i]),mp.mpf(vec[s_i[-1]])]; e=ex(*U)
    if not e>-650: continue
    se=[float(mp.diff(lambda t,j=j:ex(*[t if q==j else U[q] for q in range(3)]),U[j],h=mp.mpf(10)**-60)) for j in range(3)]; gs=s[[a_i,n_i,s_i[-1]]]
    W.setdefault(k,[]).append((abs(got-float(e)),max(abs(gs[j]-se[j])/(abs(se[j])+1e-6*(1+abs(float(e)))) for j in range(3)))); n+=1
for k,v in W.items(): print(k,len(v),np.max(np.array(v),axis=0) if not k.startswith("raised") else v)
