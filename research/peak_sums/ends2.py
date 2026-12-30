from ovals import *; from hold import _first
def rate(d,v):  # d log|g| / dv
    g,dg,_=d.GG(np.array([v])); return dg[0]/g[0]
def f(r):
    np.seterr(all="ignore"); warnings.simplefilter("ignore"); d=D3(r[1]); x=np.r_[np.linspace(-14,-3.6,40),np.linspace(-3.5,12,60),np.linspace(12.5,300,300)]; g=d.GG(x)[0]; live=np.flatnonzero(np.isfinite(g)&(np.abs(g)>1e-9*d.tot)); a,b=x[live[0]],x[live[-1]]
    ra=(rate(d,a),rate(d,a+1.)); rb=(rate(d,b),rate(d,b-3.)); steady=abs(ra[0]-ra[1])<.05 and (abs(rb[0]-rb[1])<.05*max(1,abs(rb[0])) )
    o=Ovals(d); z=np.array(sorted(o.solve(a,b))); s=np.sign(g[live]); fine=x[live][np.flatnonzero(np.diff(s))]; top=len(z[(0 if s[0]>0 else 1)::2]); return r[0],r[3][1],top,len(z),len(fine),steady,np.round(ra,2),np.round(rb,3),o.why,round(a,1),round(b,1)
if __name__=="__main__":
    A=[r for p in ("sets_0.pkl","many_0.pkl") for r in pickle.load(open(p,"rb")) if r[3][0]=="at least"]
    with Pool(2) as P: R=P.map(f,A,chunksize=1)
    print(len(R),"both ends steady",sum(r[5] for r in R),"sums = the peaks SurPyval found",sum(r[1]==r[2] for r in R),"sums' level points = signs on a line",sum(r[3]==r[4] for r in R),"refused",sum(bool(r[8]) for r in R))
    for r in R:
        if not r[5] or r[1]!=r[2] or r[3]!=r[4] or r[8]: print(r)
