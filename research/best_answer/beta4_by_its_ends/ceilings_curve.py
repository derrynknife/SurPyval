"""Cells of three numbers u=log(x1-a), v=log(b-xm), y=log alpha, the second shape set by F(t)=share: is the log-likelihood below a level
all over a box? Ceilings of the second order: value and slopes at the middle, the second slopes enclosed over the cell.
F(t)=I_z(alpha,beta), z=(t-a)/(b-a). Given U<z, s=U/z has the density s^(alpha-1)(1-zs)^(beta-1): it rises with alpha, falls with beta and with z
(beta>1), and E=-log s, D=log((1-zs)/(1-z)) are >=0 and fall with s, so the means of E,D,EE,ED,DD all have their ends at the same two corners."""
import numpy as np
from scipy.special import betaln,betainc,btdtrib,psi
from surpyval.univariate.parametric._beta4_region import _trigamma as tri
g_,w_=np.polynomial.legendre.leggauss(24)
def moments(z,al,be,zf=None):
    """means of E,D,EE,ED,DD, and the reversed hazard f(z)/F(z) times z."""
    # s=exp(-e), e from 0 to where the density is nothing: density in e: exp(-al e)(1-z exp(-e))^(be-1)
    k=np.maximum(al-0*be,1e-9)  # the integrand falls at least as fast as exp(-al e) beyond its peak
    rate=al-(be-1)*z/(1-z)       # its log-slope at 0 is -rate
    peak=np.where(rate<0,np.log(np.maximum(z*(al+be-1)/al,1.)),0.)
    curv=np.where(rate<0,al*(al+be-1)/np.maximum(be-1,1e-9),al*al*0)
    sd=np.where(rate<0,1/np.sqrt(np.maximum(curv,1e-300)),1/np.maximum(np.abs(rate),1e-9))
    top=peak+np.minimum(40/k,12*sd+0*k) if False else peak+40/k
    lo=np.maximum(0,peak-9*sd)*0
    # three panels, close to where it is large
    cut=[np.zeros(z.shape),None,None,None]
    wid=np.where(rate<0,np.minimum(6*sd,40/k),np.minimum(8*sd,40/k)); c1=np.maximum(peak-wid,0);c2=np.minimum(peak+wid,top)
    c3=np.minimum(peak+4*wid,top)
    tot=0;out=[0]*5
    def lg(e): return -al[:,None]*e+(be[:,None]-1)*np.log1p(z[:,None]*-np.expm1(-e)/(1-z[:,None]))
    ref=lg(peak[:,None])
    zf=z if zf is None else zf
    q=np.maximum(top/np.maximum(c3,1e-300),1)**.25; pan=[(c1,np.maximum(peak,c1)),(np.maximum(peak,c1),c2),(c2,c3)]+[(c3*q**j,c3*q**(j+1)) for j in range(4)]
    for a,b in pan:
        e=a[:,None]+(b-a)[:,None]*(g_+1)/2; d=np.exp(lg(e)-ref)*w_*((b-a)/2)[:,None]
        D=np.log1p(zf[:,None]*-np.expm1(-e)/(1-zf[:,None]))
        tot=tot+d.sum(1)
        for i,f in enumerate((e,D,e*e,e*D,D*D)): out[i]=out[i]+(d*f).sum(1)
    return [o/tot for o in out]+[1/(tot*np.exp(ref[:,0]))]
# intervals: pairs (lo,hi)
def add(*p): return sum(q[0] for q in p),sum(q[1] for q in p)
def neg(a): return -a[1],-a[0]
def mul(a,b):
    c=np.stack([a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]]);return c.min(0),c.max(0)
def sq(a): 
    m=np.maximum(np.abs(a[0]),np.abs(a[1]))**2; l=np.where((a[0]<=0)&(a[1]>=0),0,np.minimum(a[0]**2,a[1]**2)); return l,m
def inv(a): return 1/a[1],1/a[0]
def meet(a,b): return np.maximum(a[0],b[0]),np.minimum(a[1],b[1])
class Curve:
    def __init__(s,x,n,at,F): s.x=x;s.q=n/n.sum();s.N=n.sum();s.at=at;s.F=F
    def parts(s,P,R,Z,Al,Be,Mo,x3):
        """enclosures (or values, with ends alike) of gradient and Hessian in (u,v,y)."""
        X,O=s.x[None,:],1-s.x[None,:]; m=lambda f:f@s.q
        p0,p1=P;r0,r1=R;W=lambda p,r:1+p+r
        f=(p0/W(p0,r1),p1/W(p1,r0)); k=(r0/W(p1,r0),r1/W(p0,r1))
        P0,P1,R0,R1=[c[:,None] for c in(p0,p1,r0,r1)]
        M1=(m(P0/(P0+X)),m(P1/(P1+X)))
        a_,b_=P0*X/(P0+X)**2,P1*X/(P1+X)**2
        M2=(m(np.minimum(a_,b_)),m(np.where((P0<X)&(P1>X),.25,np.maximum(a_,b_))))
        Rr=(m((P0+X)/(R1+O)),m((P1+X)/(R0+O)))
        zl,zh=O/(R1+O)-k[1][:,None],O/(R0+O)-k[0][:,None]; qa,qb=(P0+X)/(R1+O),(P1+X)/(R0+O)
        Zz=(m(np.where(zl>=0,qa*zl,qb*zl)),m(np.where(zh>=0,qb*zh,qa*zh)))
        h1=lambda c:(np.minimum(c[0]*(1-c[0]),c[1]*(1-c[1])),np.where((c[0]<.5)&(c[1]>.5),.25,np.maximum(c[0]*(1-c[0]),c[1]*(1-c[1]))))
        T=(m(np.log((R0+O)/(1+P1+R0))),m(np.log((R1+O)/(1+P0+R1)))); Sx=(m(np.log((P0+X)/(1+P0+R1))),m(np.log((P1+X)/(1+P1+R0))))
        a0,a1=Al;b0,b1=Be; am=(a0-1,a1-1);bm=(b0-1,b1-1);abm=(a0+b0-1,a1+b1-1)
        # l and its slopes, shapes free
        l_a=add(Sx,(psi(a0+b0)-psi(a0),psi(a1+b1)-psi(a1)))
        l_a=(Sx[0]+psi(a1+b0)-psi(a1),Sx[1]+psi(a0+b1)-psi(a0))
        l_b=(T[0]+psi(a0+b1)-psi(b1),T[1]+psi(a1+b0)-psi(b0))
        l_u=add(mul(am,M1),neg(mul(abm,f))); l_v=mul(k,add(mul(bm,Rr),neg(Al)))
        l_uu=add(mul(am,M2),neg(mul(abm,h1(f)))); l_uv=mul(abm,mul(f,k)); l_vv=add(mul(k,mul(bm,Zz)),neg(mul(Al,h1(k))))
        l_ua=add(M1,neg(f)); l_ub=neg(f); l_va=neg(k); l_vb=mul(k,Rr)
        t=lambda q:(tri(q[1]),tri(q[0])); tab=t((a0+b0,a1+b1))
        l_aa=(tri(a0+b0)-tri(a0),tri(a1+b1)-tri(a1)); 
        l_aa=(-(tri(a0)-tri(a0+b1)),-(tri(a1)-tri(a1+b0))); l_bb=(-(tri(b0)-tri(a1+b0)),-(tri(b1)-tri(a0+b1))); l_ab=tab
        # log F
        z0,z1=Z; E,D,EE,ED,DD,rho=Mo                     # rho = z f/F
        lz=(np.log(z0),np.log(z1)); l1z=(np.log1p(-z1),np.log1p(-z0))
        Fa=(lz[0]-E[1]-(psi(a1)-psi(a1+b0)),lz[1]-E[0]-(psi(a0)-psi(a0+b1)))
        Fb=(l1z[0]+D[0]-(psi(b1)-psi(a0+b1)),l1z[1]+D[1]-(psi(b0)-psi(a1+b0)))
        Va,Vb=add(EE,neg(sq(E))),add(DD,neg(sq(D))); Cab=add(ED,neg(mul(E,D)))        # E goes with T1 as -, D with T2 as +
        Va=(np.maximum(Va[0],0),Va[1]);Vb=(np.maximum(Vb[0],0),Vb[1]);Cab=(np.maximum(Cab[0],0),Cab[1])
        Faa=add(Va,l_aa);Fbb=add(Vb,l_bb);Fab=add(neg(Cab),l_ab)
        # c=log z: F_c=rho, F_ca=rho E, F_cb=-rho D, F_cc=rho(alpha-(beta-1)z/(1-z)-rho)
        od=(z0/(1-z0),z1/(1-z1))
        Fc=rho;Fca=mul(rho,E);Fcb=neg(mul(rho,D));Fcc=mul(rho,add(Al,neg(mul(bm,od)),neg(rho)))
        # c as a function of u,v: log(t+p)-log(1+p+r)
        tt=s.at; e=(p0/(tt+p0),p1/(tt+p1)); 
        c_u=(p0*(1+r0-tt)/((tt+p0)*W(p0,r0)),)   # e-f = p(1-t+r)/((t+p)w)
        al=[p_*(1-tt+r_)/((tt+p_)*W(p_,r_)) for p_ in(p0,p1) for r_ in(r0,r1)]
        # in p: single-peaked (peak at p^2=t(1+r)); rises with r
        pk=[np.clip(np.sqrt(tt*(1+r_)),p0,p1) for r_ in(r0,r1)]
        c_u=(np.min(al,0),(lambda p_,r_:p_*(1-tt+r_)/((tt+p_)*W(p_,r_)))(pk[1],r1))
        c_v=neg(k); ee=h1(e); c_uu=add(ee,neg(h1(f))); c_uv=mul(f,k); c_vv=neg(h1(k))
        ci=[c_u,c_v]; cij={(0,0):c_uu,(0,1):c_uv,(1,1):c_vv}
        # in eta=log beta and y=log alpha
        iF=neg(inv(neg(tuple(Fb)))) if False else inv(Fb)
        G=[mul(Fc,c_u),mul(Fc,c_v),mul(Al,Fa)]           # slopes of log F in u,v,y at beta held
        d=[neg(mul(g,iF)) for g in G]                     # d beta / d(u,v,y)
        G2={(0,0):add(mul(Fcc,sq(c_u)),mul(Fc,c_uu)),(0,1):add(mul(Fcc,mul(c_u,c_v)),mul(Fc,c_uv)),(1,1):add(mul(Fcc,sq(c_v)),mul(Fc,c_vv)),
            (0,2):mul(Al,mul(Fca,c_u)),(1,2):mul(Al,mul(Fca,c_v)),(2,2):add(mul(sq(Al),Faa),mul(Al,Fa))}
        Gb=[mul(Fcb,c_u),mul(Fcb,c_v),mul(Al,Fab)]
        l1=[l_u,l_v,mul(Al,l_a)];lb=[l_ub,l_vb,mul(Al,l_ab)]
        l2={(0,0):l_uu,(0,1):l_uv,(1,1):l_vv,(0,2):mul(Al,l_ua),(1,2):mul(Al,l_va),(2,2):add(mul(sq(Al),l_aa),mul(Al,l_a))}
        grad=[add(l1[i],mul(l_b,d[i])) for i in range(3)]; mult=neg(mul(l_b,iF))       # l_b beta_ij = mult*(G2+...)
        H={}
        for i,j in l2:
            dd=sq(d[i]) if i==j else mul(d[i],d[j])
            bij=add(G2[i,j],mul(Gb[i],d[j]),mul(Gb[j],d[i]),mul(Fbb,dd))
            H[i,j]=add(l2[i,j],mul(lb[i],d[j]),mul(lb[j],d[i]),mul(l_bb,dd),mul(mult,bij))
        return grad,H,Fb
    def beta(s,al,z): return btdtrib(al,s.F,z)
    def value(s,u,v,y):
        p,r=np.exp(u),np.exp(v);w=1+p+r;al=np.exp(y);z=(s.at+p)/w;be=s.beta(al,z)
        S=np.log(p[:,None]+s.x)@s.q-np.log(w);T=np.log(r[:,None]+1-s.x)@s.q-np.log(w)
        return ((al-1)*S+(be-1)*T-betaln(al,be)-np.log(w)),p,r,z,al,be
    def ceil(s,c,h):
        val,p,r,z,al,be=s.value(*c); one=lambda q:(q,q)
        g,_,_=s.parts(one(p),one(r),one(z),one(al),one(be),[one(q) for q in moments(z,al,be)],None); g=[q[0] for q in g]
        P,R,A=[(np.exp(c[i]-h[i]),np.exp(c[i]+h[i])) for i in range(3)]
        Z=((s.at+P[0])/(1+P[0]+R[1]),(s.at+P[1])/(1+P[1]+R[0])); B=(s.beta(A[0],Z[1]),s.beta(A[1],Z[0]))
        # law of s lowest at (al0,be1), at the larger z for be1>1 and at the smaller for be1<1; the function D rises with z
        hi=moments(np.where(B[1]>1,Z[1],Z[0]),A[0],B[1],Z[1]); lo=moments(np.where(B[0]>1,Z[0],Z[1]),A[1],B[0],Z[0])
        Mo=[(a,b) for a,b in zip(lo[:5],hi[:5])]+[(hi[5],lo[5])]
        _,H,Fb=s.parts(P,R,Z,A,B,Mo,None); s.H=H;s.g=g
        ab={k:np.maximum(np.abs(q[0]),np.abs(q[1])) for k,q in H.items()}
        top=val.copy();part=[]
        for i in range(3):
            off=sum(ab[min(i,j),max(i,j)]*np.where(h[i]>0,h[j]/np.where(h[i]>0,h[i],1),0) for j in range(3) if j!=i)
            mm=H[i,i][1]+off; G=np.abs(g[i])
            pt=np.where((mm<0)&(G<-mm*h[i]),G*G/np.where(mm<0,-2*mm,1),G*h[i]+.5*mm*h[i]**2);top=top+pt;part.append(np.where(h[i]>0,pt,-1))
        bad=~(np.isfinite(top)&(Fb[0]>0)); top=np.where(bad,np.inf,top)
        return val*s.N,top*s.N,np.stack(part)
    def run(s,box,level,start=8,most=60000,deep=90):
        free=[d for d in range(3) if box[d][1]>box[d][0]]
        ax=[box[d][0]+(np.arange(start)+.5)*(box[d][1]-box[d][0])/start if d in free else np.array([box[d][0]]) for d in range(3)]
        c=np.stack([q.ravel() for q in np.meshgrid(*ax)]); h=np.stack([np.full(c.shape[1],(box[d][1]-box[d][0])/2/start) for d in range(3)])
        done=0;hist=[];s.wide=np.array([max(b[1]-b[0],1e-9) for b in box])
        for _ in range(deep):
            v,t,pa=[np.concatenate(q,-1) for q in zip(*[s.ceil(c[:,i:i+4000],h[:,i:i+4000]) for i in range(0,c.shape[1],4000)])]
            done+=c.shape[1];hist.append(c.shape[1])
            if np.nanmax(v)>=level: return "above",done,hist,c[:,np.nanargmax(v)]
            o=~(t<level); c,h=c[:,o],h[:,o]
            if not c.shape[1]: return "shown",done,hist,None
            if c.shape[1]*2>most: return "too many",done,hist,(c.min(1),c.max(1))
            pa=pa[:,o]; bad=~np.isfinite(pa).all(0); pa[:,bad]=(h[:,bad]/s.wide[:,None]); pa[[d for d in range(3) if d not in free]]=-1
            d=np.argmax(pa,0); j=np.arange(d.size); h=h.copy(); h[d,j]/=2; e=np.zeros(c.shape); e[d,j]=h[d,j]
            c=np.concatenate([c-e,c+e],1); h=np.concatenate([h,h],1)
        return "deep",done,hist,(c.min(1),c.max(1))
if __name__=="__main__":
    np.seterr(all="ignore")
    import mpmath as mp
    r=np.random.default_rng(1);x=np.sort(r.beta(2,3,30));x=(x-x[0])/(x[-1]-x[0])
    for zz,A,Bb in((.3,2.,3.),(.01,1.5,200.),(.9,8.,2.),(.5,60.,20.),(1e-3,30.,2e4),(.97,1.01,9.),(.9999,2.,.3),(.99,.6,.4),(.999999,30.,.7),(.5,12.,.2)):
        got=moments(*[np.array([q]) for q in(zz,A,Bb)]); 
        w=lambda f:mp.quad(lambda q:mp.mpf(q)**(A-1)*(1-zz*q)**(Bb-1)*f(q),[0,.2,.4,.6,.8,.9,.95,.99,.999,.9999,.99999,1])
        t=w(lambda q:1);print([float(abs(a[0]/(w(f)/t)-1)) for a,f in zip(got,(lambda q:-mp.log(q),lambda q:mp.log((1-zz*q)/(1-zz)),lambda q:mp.log(q)**2))],abs(float(got[5][0]/((1-zz)**(Bb-1)/t))-1))
    for at,F in((.3,.35),(.6,.5)):
        C=Curve(x,np.ones(30),at,F);f=lambda c:C.value(*[np.array([q]) for q in c])[0][0]
        for c in((-1.,.3,.5),(-3.,2.,1.5),(1.,-1.,2.)):
            c=np.array(c);C.ceil(c[:,None],np.zeros((3,1)));I=np.eye(3)*1e-3
            print("slopes",np.round([C.g[i][0]-(f(c+I[i])-f(c-I[i]))/2e-3 for i in range(3)],6),"second",[ (round(C.H[i,j][0][0],5),round((f(c+I[i]+I[j])+f(c-I[i]-I[j])-f(c+I[i]-I[j])-f(c-I[i]+I[j]))/4e-6,5)) for i,j in C.H])
        bad=k=0
        for _ in range(3000):
            c=np.array([r.uniform(-5,4),r.uniform(-5,4),r.uniform(-1,3)]);h=10**r.uniform(-3,-.3,3);t=C.ceil(c[:,None],h[:,None])[1][0];q=f(c+h*r.uniform(-1,1,3))*30
            k+=np.isfinite(t);bad+=q>t+1e-8
            H1=C.H;c2=c+h*r.uniform(-1,1,3);C.ceil(c2[:,None],np.zeros((3,1)))
            if np.isfinite(t): bad+=any(C.H[z][0][0]<H1[z][0][0]-1e-7*(1+abs(H1[z][0][0])) or C.H[z][1][0]>H1[z][1][0]+1e-7*(1+abs(H1[z][1][0])) for z in H1)
        print("outside",bad,"of",k)
