"""The samples, each with the likelihood written out by scipy: phi is the offset, the family's own, lfp_p, f0."""
import numpy as np, scipy.stats as st, warnings
from scipy.special import logsumexp
INF=np.inf
def fam(name,a,b):
    return dict(Weibull=lambda:st.weibull_min(b,scale=a),LogNormal=lambda:st.norm(a,b),Gamma=lambda:st.gamma(a,scale=1/b),LogLogistic=lambda:st.fisk(b,scale=a),Gumbel=None)[name]()
def logs(name,w,a,b):
    """log density, log sf, log cdf at ages w (0 and below: not failed)"""
    ok=w>0; v=np.where(ok,w,1.0)
    if name=='LogNormal': d=st.norm; z=(np.log(v)-a)/b; f=d.logpdf(z)-np.log(b)-np.log(v); s=d.logsf(z); F=d.logcdf(z)
    else: d=fam(name,a,b); f,s,F=d.logpdf(v),d.logsf(v),d.logcdf(v)
    return np.where(ok,f,-INF),np.where(ok,s,0.0),np.where(ok,F,-INF)
class M:
    """one sample and its model"""
    def __init__(s,name,x,c=None,n=None,tl=None,offset=False,lfp=False,zi=False,mix=0,promo=False,fixed=None):
        s.name,s.offset,s.lfp,s.zi,s.mix,s.promo=name,offset,lfp,zi,mix,promo
        x=[v for v in x]; s.c=np.zeros(len(x),int) if c is None else np.asarray(c,int); s.n=np.ones(len(x)) if n is None else np.asarray(n,float); s.tl=tl
        s.lo=np.array([v[0] if np.ndim(v) else v for v in x],float); s.hi=np.array([v[1] if np.ndim(v) else v for v in x],float); s.x=x
    def fit(s):
        import surpyval as sp
        x=np.c_[s.lo,s.hi] if (s.c==2).any() else s.lo; k=dict(c=s.c,n=s.n.astype(int))
        if s.tl is not None: k['tl']=s.tl
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if s.mix: return sp.MixtureModel.fit(x,**k,dist=getattr(sp,s.name),m=s.mix)
            if s.promo: return sp.PromotionTime(getattr(sp,s.name)).fit(x,**k)
            return getattr(sp,s.name).fit(x,**k,offset=s.offset,lfp=s.lfp,zi=s.zi)
    def phi(s,m):
        """the estimate"""
        if s.mix: w=np.asarray(m.w,float); return np.r_[np.asarray(m.params,float).ravel(),w[:-1]]
        return np.r_[[m.gamma] if s.offset else [],m.params,[m.lfp_p] if s.lfp else [],[m.f0] if s.zi else []].astype(float)
    def names(s):
        two={'Weibull':['alpha','beta'],'LogNormal':['mu','sigma'],'Gamma':['alpha','beta'],'LogLogistic':['alpha','beta']}[s.name]
        if s.mix: return [f'{q}_{j}' for j in range(s.mix) for q in two]+[f'w_{j}' for j in range(s.mix-1)]
        return ['gamma']*s.offset+two+['theta']*s.promo+['lfp_p']*s.lfp+['f0']*s.zi
    def three(s,x,phi):
        """log density, log sf, log cdf of the whole model"""
        phi=np.asarray(phi,float); x=np.asarray(x,float)
        if s.mix:
            k=s.mix; w=phi[2*k:]; w=np.r_[w,1-w.sum()]
            if (w<=0).any(): w=np.clip(w,1e-300,1)
            L=[logs(s.name,x,*phi[2*j:2*j+2]) for j in range(k)]; lw=np.log(w)
            return tuple(logsumexp([l[i]+lw[j] for j,l in enumerate(L)],axis=0) for i in range(3))
        i=0; g=0.0
        if s.offset: g=phi[0]; i=1
        a,b=phi[i:i+2]; i+=2; f,S,F=logs(s.name,x-g,a,b)
        if s.promo: th=phi[i]; H=th*np.exp(F); return np.log(th)+f-H,-H,np.log(-np.expm1(-H))
        p=phi[i] if s.lfp else 1.0; i+=s.lfp; q=phi[i] if s.zi else 0.0
        with np.errstate(all='ignore'):
            # (p is of all units, the zeros q among them)
            r=p-q; sf=(1-p)+r*np.exp(S) if (p<1 or q) else None
            lsf=S if sf is None else np.log(sf); lcdf=F if sf is None else np.log(q*(x>=0)+r*np.exp(F)); lf=f+np.log(r) if r>0 else f-INF
            if q or s.zi: lf=np.where(x==0,np.log(q) if q else -INF,lf)
        return lf,lsf,lcdf
    def nll(s,phi):
        with np.errstate(all='ignore'):
            f,S,F=s.three(s.lo,phi); _,S2,F2=s.three(s.hi,phi); c=s.c
            t=np.where(c==0,f,np.where(c==1,S,np.where(c==-1,F2,0.0))); k=c==2
            if k.any(): t=np.where(k,np.log(np.maximum(np.exp(S)-np.exp(S2),0)),t)
            out=float(s.n@t)
            if s.tl is not None:
                e=np.broadcast_to(np.asarray(s.tl,float),s.lo.shape); out-=float(s.n@s.three(e,phi)[1])
        return -out if np.isfinite(out) else INF
    # what is bounded, on a scale of its own
    def value(s,what,at,phi):
        if what=='param': return phi[s.names().index(at)]
        if what=='sf': return float(np.exp(s.three(np.array([at]),phi)[1][0]))
        if what=='q':
            from scipy.optimize import brentq
            g=phi[0] if s.offset else 0.0; F=lambda t:-np.expm1(s.three(np.array([g+np.exp(t)]),phi)[1][0])-at
            lo,hi=-30.,30.
            if not np.isfinite(F(0.0)): return np.nan
            if F(hi)<=0: return INF
            if F(lo)>=0: return g
            return g+np.exp(brentq(F,lo,hi,xtol=1e-12))
        if what=='mean':
            assert not (s.mix or s.promo or s.lfp or s.zi); g=phi[0]; a,b=phi[1:3]
            return g+{'LogNormal':lambda:np.exp(a+b*b/2)}.get(s.name,lambda:fam(s.name,a,b).mean())()
def draw(seed,name,n,a,b,gamma=0.0,p=1.0,f0=0.0,run=None,rows='x',counts=False,tl=None,**k):
    r=np.random.default_rng([2521,seed]); 
    d=fam(name,a,b); x=np.exp(d.rvs(n,random_state=r)) if name=='LogNormal' else d.rvs(n,random_state=r); x=gamma+x
    x=np.where(r.random(n)<p,x,INF); c=np.zeros(n,int)
    if tl: x=np.where(x>tl,x,np.nan); x=x[~np.isnan(x)]; c=c[:len(x)]
    if run: c=(x>run).astype(int); x=np.minimum(x,run)
    x=np.round(x,3); lo,hi=x.copy(),x.copy(); m=len(x)
    if rows=='mixed':
        kind=r.choice(4,m,p=[.6,.15,.1,.15]); order=np.argsort(x)[:2]; kind[order]=0; kind=np.where(c==1,0,kind)
        c=np.where(kind==1,1,np.where(kind==2,-1,np.where(kind==3,2,c))); hi=np.where(c==2,np.round(x*1.0+.1*np.ptp(x),3),x)
    if f0: z=int(round(f0*m)); lo=np.r_[np.zeros(z),lo]; hi=np.r_[np.zeros(z),hi]; c=np.r_[np.zeros(z,int),c]; m+=z
    w=r.integers(1,4,m) if counts else None
    return M(name,[[a,b] if q==2 else a for a,b,q in zip(lo,hi,c)],c,w,tl,**k)
def mixed(seed,name,n,parts,run=None,counts=False,tl=None,**k):
    r=np.random.default_rng([2521,seed]); x=np.concatenate([(np.exp(fam(name,a,b).rvs(q,random_state=r)) if name=='LogNormal' else fam(name,a,b).rvs(q,random_state=r)) for q,a,b in parts]); x=np.round(x,3); c=np.zeros(len(x),int)
    if tl: x=x[x>tl]; c=c[:len(x)]
    if run: c=(x>run).astype(int); x=np.minimum(x,run)
    return M(name,x,c,r.integers(1,4,len(x)) if counts else None,tl,mix=len(parts),**k)
from surpyval.tests.univariate.parametric.test_lr_share_two_minima import FAILURES,ENTRY,END,RUNNING
two=lambda:M('LogLogistic',np.r_[np.array(FAILURES.split(),float),[END]*RUNNING],np.r_[np.zeros(len(FAILURES.split()),int),np.ones(RUNNING,int)],None,ENTRY,offset=True,lfp=True)
from surpyval.tests.univariate.parametric import test_offset_power_law_tail as PL
def tail(d,name):
    x,c,e=d; return M(name,x,c,None,e,offset=True)
MODELS={
 'WO':lambda:draw(1,'Weibull',40,20,2.5,10,offset=True),
 'WOr':lambda:draw(2,'Weibull',50,20,3,10,run=32,counts=True,offset=True),
 'LO':lambda:draw(3,'LogNormal',40,3,.4,10,offset=True),
 'LOm':lambda:draw(4,'LogNormal',45,3,.4,10,rows='mixed',offset=True),
 'GO':lambda:draw(5,'Gamma',50,4,.2,10,offset=True),
 'LLO':lambda:draw(6,'LogLogistic',40,20,4,10,run=45,offset=True),
 'WL':lambda:draw(7,'Weibull',60,20,2,p=.5,run=45,lfp=True),
 'WLs':lambda:draw(8,'Weibull',50,20,2,p=.8,run=22,lfp=True),      # follow-up too short: the share can reach 1
 'LL':lambda:draw(9,'LogNormal',60,3,.5,p=.6,run=50,rows='mixed',lfp=True),
 'WLt':lambda:draw(10,'Weibull',80,20,2,p=.6,run=45,tl=5.0,lfp=True),
 'WZ':lambda:draw(11,'Weibull',40,20,2,f0=.15,counts=True,zi=True),
 'WZL':lambda:draw(12,'Weibull',50,20,2,p=.7,run=45,f0=.1,zi=True,lfp=True),
 'WOL':lambda:draw(13,'Weibull',70,20,2.5,10,p=.7,run=55,offset=True,lfp=True),
 'TWO':two,
 'TAIL':lambda:tail(PL.RUNNING_DATA,'LogNormal'),
 'MW':lambda:mixed(14,'Weibull',0,[(40,10,2),(40,50,5)]),
 'MWr':lambda:mixed(15,'Weibull',0,[(30,10,2),(40,50,4)],run=60,counts=True),
 'ML':lambda:mixed(16,'LogNormal',0,[(40,2,.4),(40,4,.3)]),
 'PW':lambda:M('Weibull',*(lambda m:(m.lo,m.c))(draw(17,'Weibull',60,20,2,p=.6,run=45)),promo=True),
 'PWc':lambda:M('Weibull',*(lambda m:(m.lo,m.c,m.n))(draw(18,'Weibull',50,20,2,p=.6,run=40,counts=True)),promo=True),
}

def conf(which):
    from surpyval.tests.conformance import registry_cases as R
    d=getattr(R,which)(); x=d.get('x'); x=np.asarray(x,float) if x is not None else np.c_[d['xl'],d['xr']]; return d,list(x)
def _mc():
    d,x=conf('mixture_data'); return M('Weibull',x,d.get('c'),d.get('n'),d.get('tl'),mix=2)
def _pc():
    d,x=conf('lfp_data'); return M('Weibull',x,d.get('c'),d.get('n'),d.get('tl'),promo=True)
MODELS['MC']=_mc; MODELS['PC']=_pc
