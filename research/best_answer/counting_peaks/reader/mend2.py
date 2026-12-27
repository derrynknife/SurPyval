exec(open("sol_one.py").read().split('show("KM"')[0])
def rt(m,**k): return type(m).from_dict(json.loads(json.dumps(m.to_dict(**k))))
Z=[0,1,0,1,0,1,1,0]; x=[4,7,9,12,15,19,22,30]
for nm in ("WeibullPH","CoxPH"):
    m=getattr(sp,nm).fit(x,Z); show(nm,lambda:m); show(nm+" saved",lambda:rt(m))
m=sp.Weibull.fit(X); m.params=np.array([30.,1.]); print(m.to_dict().get("optima"))
for wd in (False,True):
    b=rt(m,with_data=wd); show(f"changed saved {wd}",lambda:b); show("twice",lambda:rt(b,with_data=wd)); 
m=sp.WeibullPH.fit(x,Z); m.params=np.array([30.,1.,0.]); show("PH changed saved",lambda:rt(m))
for h in ("MPS","MSE","MOM","MPP"):
    m=sp.Weibull.fit(X,how=h); m.params=np.array([30.,1.]); show(h+" changed",lambda:m); show(h+" changed saved",lambda:rt(m))
show("fixed",lambda:sp.Weibull.fit(X,fixed={"beta":2.}))
show("scaled",lambda:sp.Weibull.fit(X).rescale_time(24.))
