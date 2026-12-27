src=open("em.py").read(); exec(src[:src.index("T=[5.,8.]")]); import inspect
f=sp.sf_diff; print(list(inspect.signature(f).parameters))
def d(k):
    a=sp.Turnbull.fit(**add(k)[0]); b=sp.Turnbull.fit(x=X+1,c=c); r=f(a,b,6.); return str(r)[:260] if not isinstance(r,dict) else {q:np.round(np.asarray(v,float),4).tolist() for q,v in r.items()}
go("survival_difference of two Turnbull fits",d)
