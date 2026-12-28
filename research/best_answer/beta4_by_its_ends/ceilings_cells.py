"""Cells of the two ends: is the log-likelihood, with one shape held at A and the other the best, below a level all over a box?
P(a,b)/n = max_beta (A-1)s+(beta-1)t-log B(A,beta)-log w, in u=log(x1-a), v=log(b-xm), ages in units of the range from the first.
Second-order ceilings: exact value and slopes at the middle, second slopes bounded over the cell from terms that are monotone."""
import numpy as np
from scipy.special import digamma, betaln
from surpyval.univariate.parametric._beta4_region import _trigamma as tri
def root(A,t):
    """beta with psi(beta)-psi(A+beta)=t (t<0), rising in t."""
    lo=np.full(t.shape,1e-8);  # in log beta: Newton on log(-f)
    y=np.log(np.maximum(A/np.maximum(np.expm1(-t),1e-300),1e-6))
    for _ in range(60):
        b=np.exp(y); f=digamma(b)-digamma(A+b); d=(tri(b)-tri(A+b))*b
        st=(np.log(-f)-np.log(-t))/(d/f); y=y-np.clip(st,-2,2)
        if np.max(np.abs(st))<1e-13: break
    return np.exp(y)
class Cells:
    def __init__(s,x,n): s.x=x; s.q=n/n.sum(); s.N=n.sum()
    def mean(s,f): return f@s.q
    def ceil(s,A,cu,cv,hu,hv):
        x=s.x; X=x[None,:]; O=1-x[None,:]
        p=np.exp(cu)[:,None]; r=np.exp(cv)[:,None]; w=1+p+r
        S=s.mean(np.log((p+X)/w)); T=s.mean(np.log((r+O)/w)); W=w[:,0]
        be=root(A,T); val=(A-1)*S+(be-1)*T-betaln(A,be)-np.log(W)
        m1=s.mean(p/(p+X)); R=s.mean((p+X)/(r+O))
        # slopes in u and v
        gu=(A-1)*m1-(A+be-1)*p[:,0]/W
        gv=((be-1)*R-A)*r[:,0]/W
        gu=-gu*-1.0
        # (a=-p: dP/dp=-(P_a); P_a=-(A-1)m1'+(..)/w -> dP/du= (A-1)mean(p/(p+x)) -(A+be-1)p/w )
        # bounds over the cell
        p0,p1=np.exp(cu-hu)[:,None],np.exp(cu+hu)[:,None]; r0,r1=np.exp(cv-hv)[:,None],np.exp(cv+hv)[:,None]
        def T_(p,r): return s.mean(np.log((r+O)/(1+p+r)))
        b0,b1=root(A,T_(p1,r0)),root(A,T_(p0,r1))      # t rises with b and with a: falls with p
        D0,D1=tri(b1)-tri(A+b1),tri(b0)-tri(A+b0)        # falls with beta
        f0,f1=[(p_/(1+p_+r_))[:,0] for p_,r_ in((p0,r1),(p1,r0))]   # p/w
        k0,k1=[(r_/(1+p_+r_))[:,0] for p_,r_ in((p1,r0),(p0,r1))]   # r/w
        def mm(lo,hi,c): return (np.where(c>=0,lo*c,hi*c),np.where(c>=0,hi*c,lo*c))
        # P_uu = d/du[(A-1)M1-(A+be-1)f] = (A-1)M1' -(A+be-1) f(1-f) - f dbe/du ; be_u=t_u/D ; t_u=-f  -> +f^2/D
        M=lambda p_,q_: s.mean(np.minimum(p_*X/(p_+X)**2,1))
        a_,b_=p0*X/(p0+X)**2,p1*X/(p1+X)**2; inside=(p0<X)&(p1>X)
        ml,mh=s.mean(np.minimum(a_,b_)),s.mean(np.where(inside,.25,np.maximum(a_,b_)))
        g=lambda f:f*(1-f)
        gl=np.minimum(g(f0),g(f1)); gh=np.where((f0<.5)&(f1>.5),.25,np.maximum(g(f0),g(f1)))
        c=A-1
        lo_,hi_=mm(ml,mh,np.full(ml.shape,c))
        ab0,ab1=np.maximum(A+b0-1,0),np.maximum(A+b1-1,0)
        uu=(lo_-ab1*gh+f0**2/D1, hi_-ab0*gl+f1**2/D0)
        # t_v = k*R', R=mean((p+x)/(r+o)); be_v=k R/D ; P_v=k((be-1)R-A)
        Rl,Rh=s.mean((p0+X)/(r1+O)),s.mean((p1+X)/(r0+O))
        # P_uv = d/dv of P_u = (A+be-1) f k - f k R/D   (df/dv=-f k)
        fk0,fk1=f0*k0,f1*k1
        i0,i1=ab0-Rh/D0,ab1-Rl/D1
        uv=(np.minimum(fk0*i0,fk1*i0),np.maximum(fk0*i1,fk1*i1))
        # P_vv: k'=k(1-k) ; R_v=-mean((p+x) r/(r+o)^2)
        rl,rh=s.mean((p0+X)*r0/(r1+O)**2),s.mean((p1+X)*r1/(r0+O)**2)
        # kR(1-k)-k r_ = k mean((p+x)/(r+o) * (o/(r+o) - k)) , with 1-k=(1+p)/w : (1-k)-r/(r+o) = o/(r+o)-k
        E_=lambda pa,ra,oa: 0
        zl=(O/(r1+O))-k1[:,None]; zh=(O/(r0+O))-k0[:,None]
        qa,qb=(p0+X)/(r1+O),(p1+X)/(r0+O)
        Zl=s.mean(np.where(zl>=0,qa*zl,qb*zl)); Zh=s.mean(np.where(zh>=0,qb*zh,qa*zh))
        be0,be1=b0-1,b1-1
        cand=[z*e for z in(Zl,Zh) for e in(be0,be1)]; e0,e1=np.min(cand,0),np.max(cand,0)
        kg0=np.minimum(g(k0),g(k1)); kg1=np.where((k0<.5)&(k1>.5),.25,np.maximum(g(k0),g(k1)))
        vv0=np.minimum(k0*e0,k1*e0)-A*kg1+(k0*Rl)**2/D1; vv1=np.maximum(k0*e1,k1*e1)-A*kg0+(k1*Rh)**2/D0
        uvm=np.maximum(np.abs(uv[0]),np.abs(uv[1]))
        s.hess=(uu,uv,(vv0,vv1)); s.g=(gu,gv); s.be=be
        # ceilings: (1) box; (2) where all second slopes are negative definite
        au,av=np.abs(gu)*hu,np.abs(gv)*hv
        q=lambda g_,m,h: np.where((m<0)&(g_<-m*h),g_*g_/np.where(m<0,-2*m,1),g_*h+.5*m*h*h)
        top=q(np.abs(gu),uu[1],hu)+q(np.abs(gv),vv1,hv)+uvm*hu*hv
        # sign-free weights: 2|uv||du dv|<= c du^2+ uv^2/c dv^2
        for cc in (np.sqrt(np.maximum(-uu[1],1e-300)*uvm**2/np.maximum(-vv1,1e-300)),uvm*hv/np.maximum(hu,1e-300)):
            cc=np.maximum(cc,1e-300)
            top=np.minimum(top,q(np.abs(gu),uu[1]+cc,hu)+q(np.abs(gv),vv1+uvm**2/cc,hv))
        return val*s.N,(val+top)*s.N
    def run(s,A,box,level,start=32,most=400000,deep=40):
        """(shown, cells, highest value found, deepest)"""
        (u0,u1),(v0,v1)=box; k=start
        hu=np.full(k*k,(u1-u0)/2/k); hv=np.full(k*k,(v1-v0)/2/k)
        gu=u0+(np.arange(k)+.5)*(u1-u0)/k; gv=v0+(np.arange(k)+.5)*(v1-v0)/k
        cu,cv=[z.ravel() for z in np.meshgrid(gu,gv)]
        done=0;hist=[]
        for d in range(deep):
            val,top=s.ceil(A,cu,cv,hu,hv); done+=cu.size; hist.append(cu.size)
            if np.max(val)>=level: return "above",done,(cu[np.argmax(val)],cv[np.argmax(val)]),hist
            open_=~(top<level)
            if not open_.any(): return "shown",done,None,hist
            cu,cv,hu,hv=[z[open_] for z in(cu,cv,hu,hv)]
            if 4*cu.size>most: return "too many",done,(cu.min(),cu.max(),cv.min(),cv.max()),hist
            hu,hv=hu/2,hv/2
            cu=np.concatenate([cu-hu,cu-hu,cu+hu,cu+hu]);cv=np.concatenate([cv-hv,cv+hv,cv-hv,cv+hv]);hu=np.tile(hu,4);hv=np.tile(hv,4)
        return "deep",done,(cu.min(),cu.max(),cv.min(),cv.max()),hist
if __name__=="__main__":
    r=np.random.default_rng(1); x=np.sort(r.beta(2,3,30)); x=(x-x[0])/(x[-1]-x[0]); C=Cells(x,np.ones(30)); A=2.3
    val=lambda u,v:C.ceil(A,np.array([u]),np.array([v]),np.zeros(1),np.zeros(1))[0][0]/30
    for u,v in((-1.,.3),(-3.,4.),(2.,-2.),(0.,6.)):
        C.ceil(A,np.array([u]),np.array([v]),np.zeros(1),np.zeros(1)); h=1e-4
        gu,gv=C.g; H=C.hess
        print("slopes",gu[0],(val(u+h,v)-val(u-h,v))/2/h,gv[0],(val(u,v+h)-val(u,v-h))/2/h)
        h=1e-3
        print("second",H[0][0][0],H[0][1][0],(val(u+h,v)+val(u-h,v)-2*val(u,v))/h/h,"|",H[1][0][0],H[1][1][0],(val(u+h,v+h)+val(u-h,v-h)-val(u-h,v+h)-val(u+h,v-h))/4/h/h,"|",H[2][0][0],H[2][1][0],(val(u,v+h)+val(u,v-h)-2*val(u,v))/h/h)
    bad=0  # ceilings against random places
    for _ in range(3000):
        u,v=r.uniform(-6,6,2);hu,hv=10**r.uniform(-3,0,2);top=C.ceil(A,*[np.array([z]) for z in(u,v,hu,hv)])[1][0]
        bad+=val(u+hu*r.uniform(-1,1),v+hv*r.uniform(-1,1))*30>top+1e-9
    print("above its ceiling",bad)
