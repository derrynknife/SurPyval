import sys; sys.path.append(sys.argv[1]); import mpmath as mp,numpy as np,json; from win import truth,Law; from scipy.special import log_ndtr; mp.mp.dps=40
R=sum((json.load(open(f"w_bl_{k}.json")) for k in (1,2)),[]); r=[r for r in R if abs(r[4]-r[5])>1][0]; print(r[0],r[1],r[3],"log F of the cause alone",log_ndtr((r[3]-r[1][0][0])/r[1][0][1]),"mine",r[4],"now",r[5])
def exact(r):
    L=list(zip(r[0],r[1])); S={"Weibull":lambda x,a,b:mp.exp(-(x/a)**b),"LogLogistic":lambda x,a,b:1/(1+(x/a)**b),"LogNormal":lambda x,a,b:mp.erfc((mp.log(x)-a)/b/mp.sqrt(2))/2,"Normal":lambda x,a,b:mp.erfc((x-a)/b/mp.sqrt(2))/2,"Gumbel":lambda x,a,b:mp.exp(-mp.exp((x-a)/b))}
    a,b=map(mp.mpf,r[1][0]); f=(lambda x:mp.npdf((x-a)/b)/b) if r[0][0]=="Normal" else (lambda x:mp.exp((x-a)/b-mp.exp((x-a)/b))/b); top=mp.mpf(r[3]); lo=mp.mpf(r[2]) if np.isfinite(r[2]) else top-60*b
    g=lambda x:f(x)*mp.fprod((S[k](x,*map(mp.mpf,p)) if (x>0 or k in("Normal","Gumbel")) else 1) for k,p in L[1:])
    pts=[lo]+[top-b*k for k in (30,20,10,6,4,3,2,1,.5,.2,.1,.05,.02,.01) if top-b*k>lo]+[mp.mpf(10)**-k for k in (40,20,10,6,4,3,2,1) if lo<mp.mpf(10)**-k<top]+([mp.mpf(0)] if lo<0<top else [])+[top]; return float(mp.log(mp.quad(g,sorted(pts))))
print("40 digits",exact(r)); 
for q in sorted(R,key=lambda r:-abs(r[4]-r[5]))[1:4]: print(q[0],"mine",q[4],"40 digits",exact(q),"now",q[5])
