import sys,pickle,warnings,numpy as np,autograd.numpy as anp,time; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from autograd import grad,hessian,jacobian,make_jvp,elementwise_grad
from surpyval.utils import autograd_gamma_compat as ag
import surpyval as s
r=np.random.default_rng(11); out={}
def put(k,f):
    try: v=f(); v=(np.shape(v),np.asarray(v,float).tobytes(),type(v).__name__)
    except Exception as e: v=("ERR",type(e).__name__,str(e)[:60])
    out[k]=v
SP=[0.,np.nan,np.inf,-1.,10.,9.999999999999998,10.000000000000002,1e300]
for i in range(400):
    n=int(r.integers(1,9)); sy=[(),(n,),(2,n)][i%3]; sa=[(),(n,)][(i//3)%2]
    y=10**r.uniform([-3,1,-3,1][i%4],[.99,9,6,3][i%4],sy); a=10**r.uniform(-9,9,sa)
    if i%5==0 and np.size(y)>1: y.flat[0]=SP[(i//5)%8]
    if i%7==0 and np.ndim(a): a.flat[0]=SP[(i//7)%8]
    if i%11==0: y=np.asarray(np.nan_to_num(y,posinf=50)).astype(int)
    F=ag.log_gamma_ratio
    put(("v",i),lambda:F(y,a)); w=r.normal(size=np.broadcast_shapes(sy,sa))
    f=lambda v:anp.sum(w*F(y+v[0],a*v[1])); g=lambda v:anp.sum(w*F(y*1.,a+v[0])); h=lambda v:anp.sum(w*F(y+v[0],a))
    z2=np.array([0.,1.]); z1=np.array([0.])
    for nm,q,z in(("b",f,z2),("a",g,z1),("y",h,z1)):
        put(("g"+nm,i),lambda:grad(q)(z)); put(("H"+nm,i),lambda:hessian(q)(z))
        if i%10==0: put(("3"+nm,i),lambda:jacobian(hessian(q))(z))
        if i%4==0:
            put(("j"+nm,i),lambda:make_jvp(q)(z)(np.ones(z.size))[1])
            put(("rf"+nm,i),lambda:make_jvp(grad(q))(z)(np.ones(z.size))[1])
    put(("bl",i),lambda:ag.betaln_accurate(np.abs(y)+.1,np.abs(a)+.1)); put(("gbl",i),lambda:elementwise_grad(lambda t:ag.betaln_accurate(t,np.abs(a)+.1))(y*1.))
    al,be=10**r.uniform(-1,5),10**r.uniform(-1,6); k=np.floor(10**r.uniform(0,3,6)); xx=r.uniform(.01,.99,6)
    for D,pp,X in((s.BetaGeometric,(al,be),k),(s.Beta,(al,be),xx),(s.NegativeBinomial,(al,.3),k),(s.GeneralizedF,(0.,1.,r.normal(),10**r.uniform(-6,1)),xx*4)):
        for nm in("log_sf","log_df","log_ff"):
            q=lambda v:anp.sum(getattr(D,nm)(X,*v)); p=np.array(pp)
            put((D.name+nm,i),lambda:getattr(D,nm)(X,*pp)); put(("g"+D.name+nm,i),lambda:grad(q)(p))
            if i%8==0: put(("H"+D.name+nm,i),lambda:hessian(q)(p))
t=[]
for n in(1,5,50,5000):
  for lo in(.5,20.):
    y=lo+r.uniform(size=n); f=lambda v:anp.sum(ag.log_gamma_ratio(y+v[0],v[1])); v=np.array([0.,2.])
    g=grad(f); g(v); a0=time.perf_counter(); [g(v) for _ in range(40)]; a1=time.perf_counter(); [f(v) for _ in range(200)]; t.append((n,lo,round((a1-a0)/40*1e6),round((time.perf_counter()-a1)/200*1e6)))
print("n, y from, grad us, value us:",t)
pickle.dump(out,open(sys.argv[1],"wb")); print(len(out),sum(v[0]=="ERR" for v in out.values()))
