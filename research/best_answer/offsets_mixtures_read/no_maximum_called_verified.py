import warnings,sys,numpy as np,surpyval as sp
def run(name,x,c,f=sp.Exponential,m=2):
    with warnings.catch_warnings(record=True) as r:
        warnings.simplefilter('always')
        try: z=sp.MixtureModel.fit(x,c=c,dist=f,m=m); print(name,f.name,z.maximum,getattr(z,'maximum_gap','-'),z.w,z.params.ravel(),z.neg_ll(),[str(q.message)[:110] for q in r])
        except Exception as e: print(name,type(e).__name__,str(e)[:200])
x=[1,2,3,4,5,6]; 
for f in(sp.Exponential,sp.Rayleigh): run('never-failing part',x+[100]*10,[0]*6+[1]*10,f); run('one long',x+[30]*4,[0]*6+[1]*4,f)
run('geom',x+[100]*10,[0]*6+[1]*10,sp.Geometric)
run('pois0',[0]*10+[5,6,7,8,9,4],None,sp.Poisson)
run('found by',[1,1,1,1,20,30,40,50],[-1]*4+[0]*4)
run('found by+cens',[1,1,1,1,20,30,40,50,60,60,60],[-1]*4+[0]*4+[1]*3)
run('geom1',[1]*10+[20,30,40,25,11,60],None,sp.Geometric)
if hasattr(sp.MixtureModel,'_is_proven'):
    from surpyval.univariate.parametric._mixture_peak import better_than_one_law
    rng=np.random.default_rng(9); n=0;T=0
    for i in range(60):
        f=[sp.Weibull,sp.Normal,sp.LogNormal,sp.Logistic][i%4]; y=rng.weibull(2,25)*9+1; one=f.fit(y)
        if one.maximum!='verified': continue
        z=sp.MixtureModel(f,2); z.data=sp.SurpyvalData(y); z._truncated=False
        p=np.asarray(one.params,float); L=float(z.neg_ll_of(np.array([.3,.7]),np.array([p,p]))); T+=1; q=better_than_one_law(f,z.data,L); n+=q is True
    print('two equal parts said better than one law:',n,'of',T)
