"""induced_cb, edges: very small and very large units of x and y, many ages at once, two units, no noise, far ages, levels; dev beside"""
import warnings,time,numpy as np; from scipy.stats import norm; from surpyval.degradation import DegradationAnalysis as D
def data(seed,u=8,k=6,no=3.): r=np.random.default_rng(seed); x=np.tile(np.linspace(100,1000,k),u); i=np.repeat(np.arange(u),k); a=np.repeat(r.normal(10,3,u),k); b=np.repeat(np.maximum(r.normal(.3,.05,u),.05),k); return x,a+b*x+r.normal(0,no,x.size),i
def say(n,f):
    t=time.process_time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: v=[float('%.10g'%q) for q in np.ravel(f())]
        except Exception as e: v=repr(e)[:110]
    print(n,v,'%.1f s'%(time.process_time()-t),[str(w.message)[:90] for w in W],flush=True)
for sx,sy in ((1,1),(1e-6,1),(1e6,1),(1,1e-6),(1,1e6),(1e6,1e-6)):
    x,y,i=data(1); say(('units',sx,sy),lambda:norm.ppf(D.fit(x*sx,y*sy,i,threshold=450*sy).induced_cb(1200.*sx)))
for u in (2,3): x,y,i=data(2,u); say(('few units',u),lambda:D.fit(x,y,i,threshold=450).induced_cb(1200.))
for no in (1e-6,1e-9): x,y,i=data(3,8,6,no); say(('noise',no),lambda:norm.ppf(D.fit(x,y,i,threshold=450).induced_cb(1200.)))
x,y,i=data(4); m=D.fit(x,y,i,threshold=450)
for age in (1.,100.,1e4,1e6): say(('age',age),lambda:m.induced_cb(age))
for al in (.5,.1,1e-4,1e-8): say(('level',al),lambda:m.induced_cb(1500.,alpha_ci=al))
say('many ages',lambda:m.induced_cb(np.linspace(900,2000,6)))
for on in ('sf','ff'):
    for b in ('lower','upper'): say((on,b),lambda:m.induced_cb(1500.,on=on,bound=b,alpha_ci=.025))
say('decreasing',lambda:D.fit(x,1000-y,i,threshold=550).induced_cb(1500.))
x,y,i=data(5); say('one unit read once',lambda:D.fit(np.r_[x,500.],np.r_[y,160.],np.r_[i,8],threshold=450).induced_cb(1500.))
