import copy
exec(open(__file__.replace("centred.py","spike.py")).read().split("for a,q,s in")[0])
def nll(m,p,x,Z,c):
    k=copy.deepcopy(m); k.params=np.asarray(p,float); t=0.
    for a,z,e in zip(x,Z,c):
        F=float(np.ravel(k.ff(a,z[None]))[0]); S=float(np.ravel(k.sf(a,z[None]))[0]); f=float(np.ravel(k.df(a,z[None]))[0]); t-=np.log(f if e==0 else S if e==1 else F)
    return t
for a,q,s in (("Weibull",1,68),("Gumbel",2,86),("Normal",2,77)):
    x,Z,c=data(q,s)
    for ce in (False,True):
        m=Fs[a].fit(x,Z,c=c,center=ce); t=m.maximum_check(); print(a,ce,"by",t.by,"fit",nll(m,m.params,x,Z,c)-m.neg_ll(),"really",nll(m,m.params,x,Z,c)-nll(m,t.params,x,Z,c))
print()
for a,q,s in (("Weibull",1,68),("Normal",2,77)):
    x,Z,c=data(q,s); m0,m1=(Fs[a].fit(x,Z,c=c,center=v) for v in (False,True)); t0,t1=m0.maximum_check(),m1.maximum_check()
    print(a,"center",m1.center,"given raw",t0.params,"given centred",t1.params,"fit raw",m0.params,"fit centred",m1.params,"| centred's parameters read as raw: better by",nll(m0,m0.params,x,Z,c)-nll(m0,t1.params,x,Z,c))
