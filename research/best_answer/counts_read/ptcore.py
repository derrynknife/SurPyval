def F0(P,x):
    if F=='Weibull': a,b=P; z=(x/a)**b; return np.log(b/a)+(b-1)*np.log(x/a)-z,-np.expm1(-z)
    if F=='Gamma': a,b=P; return a*np.log(b)+(a-1)*np.log(x)-b*x-sc.gammaln(a),sc.gammainc(a,b*x)
    if F=='LogNormal': m,s=P; z=(np.log(x)-m)/s; return -np.log(x*s)-.5*np.log(2*np.pi)-z*z/2,sc.ndtr(z)
    if F=='Rayleigh': s,=P; z=x*x/(2*s*s); return np.log(x)-2*np.log(s)-z,-np.expm1(-z)
    if F=='InverseGaussian':
        m,l=P; q=np.sqrt(l/x); c=sc.ndtr(q*(x/m-1))+np.exp(2*l/m+sc.log_ndtr(-q*(x/m+1))); return .5*np.log(l/(2*np.pi*x**3))-l*(x-m)**2/(2*m*m*x),c
k=1 if F=='Rayleigh' else 2
def prof(v,x,c,n,tl):  # theta at its best given F0
    P=[v[0] if (F=='LogNormal' and i==0) else np.exp(v[i]) for i in range(k)]
    lf,cf=F0(P,x); ct=np.where(tl>0,F0(P,np.where(tl>0,tl,1.))[1],0)
    r=np.sum(n[c==0]); A=np.sum(n*(cf-ct)); th=r/A; q=np.sum((n*lf)[c==0])+r*np.log(th)-r
    return (q if np.isfinite(q) and A>0 else -1e300),P+[th]
