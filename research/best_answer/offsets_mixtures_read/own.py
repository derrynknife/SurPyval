"""Own likelihood of rows known as ranges, seen through windows, for families
with a cumulative hazard; vectorised over parameter points."""
import numpy as np
def H(fam, z, p):
    z=np.maximum(z,0.0)
    if fam=='Exponential': return p[0]*z
    if fam=='Rayleigh': return 0.5*(z/p[0])**2
    if fam=='Gompertz':
        a,b=p; return np.where(np.abs(a*z)<1e-12, b*z, b*np.expm1(a*z)/np.where(a==0,1,a))
def logh(fam,z,p):
    if fam=='Exponential': return np.log(p[0])+0*z
    if fam=='Rayleigh': return np.log(z)-2*np.log(p[0])
    if fam=='Gompertz': return np.log(p[1])+p[0]*z
def ll(fam,lo,hi,e,r,n,g,*p,hr=1.0):
    """arrays g,p broadcast (points,), rows last"""
    g=np.asarray(g,float)[...,None]; p=[np.asarray(q,float)[...,None] for q in p]
    with np.errstate(all='ignore'):
        h=lambda t: np.where(np.isneginf(t),0.0,np.where(np.isposinf(t),np.inf,hr*H(fam,np.where(np.isfinite(t),t,0)-g,p)))
        def between(a,b):
            ha,hb=h(a),h(b)
            return np.where(np.isposinf(hb),-ha,-ha+np.log(-np.expm1(-(np.where(np.isposinf(hb),0,hb)-ha))))
        ex=lo==hi
        xl=np.where(ex,lo,0.)
        d=np.where(xl-g>=0,np.log(hr)+logh(fam,np.maximum(xl-g,0),p)-h(xl),-np.inf)
        a=np.maximum(lo,e); b=np.minimum(hi,r)
        t=np.where(ex,d,between(np.where(ex,-np.inf,a),np.where(ex,np.inf,b)))
        t=t-between(e,r)
        out=np.sum(t*n,axis=-1)
    return np.where(np.isnan(out),-np.inf,out)
