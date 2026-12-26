exec(open("ra_defs.py").read())
import mpmath as mp; mp.mp.dps=60
def llx(p,x,c,z,q):
    a,b,g=[mp.mpf(float(v)) for v in p]; o=mp.mpf(0)
    for xi,ci,zi in zip(x,c,z):
        xi=mp.mpf(float(xi)); e=g*mp.mpf(float(zi)); u=b*mp.log(xi/a) if q=="LogLogistic" else (xi-a)/b
        H=mp.log1p(mp.exp(u)); 
        if ci==0: o+=e+(mp.log(b/xi) if q=="LogLogistic" else -mp.log(b))+u-H
        o-=mp.exp(e)*H
    return float(o)
for q,s in (("LogLogistic",3),("LogLogistic",42),("LogLogistic",93),("LogLogistic",1),("Logistic",19),("Logistic",43),("Logistic",80)):
    x,c,z=dat(s); m=sp.PH(D(q)).fit(x,Z=z[:,None],c=c); mc=None
    try: mc=sp.PH(D(q)).fit(x,Z=z[:,None],c=c,center=True); mc=(mc.maximum,np.round(-mc.neg_ll(),3))
    except Exception as e: mc=type(e).__name__
    zc=(z-np.round(z.mean()))[:,None]; m0=sp.PH(D(q)).fit(x,Z=zc,c=c)
    print(q,s,"mean Z %.0f"%z.mean(),m.maximum,m.params,"says",round(-m.neg_ll(),4),"exact",round(llx(m.params,x,c,z,q),4),"| center",mc,"| Z moved to 0:",m0.maximum,np.round(m0.params,3),round(-m0.neg_ll(),3))
