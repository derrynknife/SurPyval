"""The profile's deviance about the ends that differ between two heads, by many climbs with the slopes by hand"""
import sys; ask=sys.argv[1:]; sys.argv=['x','/dev/null','0','1','0']; exec(open('rs/run.py').read()); warnings.simplefilter('ignore'); np.seterr(all='ignore')
from scipy.optimize import minimize; from scipy.stats import chi2
D_={65:('beta',[.2,.12,.10832,.1,.05,.01,1e-3]),104:('alpha',[6e-5,5.3467e-5,5e-5,4e-5,2e-5,1e-6]),125:('alpha',[1e-4,1.189e-4,1.3e-4,2e-4,1e-3,1]),145:('alpha',[6,6.7051,7,8,20,1e3,1e6]),205:('alpha',[12,10.5713,10,8,3,.1]),234:('alpha',[10,8.3019,8,6,2,.1]),89:('beta',[4e-7,3.0164e-7,2.5e-7,1.787e-7,1.5e-7,1e-7])}
D_[80]=('alpha',[1.5e6,1.7e6,1811902.42,1.9e6,2.5e6,1e7])
D_[2050]=('beta',[186582,240000,249774,3e5,1e6,1e8])
for J in map(int,ask):
    j=205 if J==2050 else J; D,f,R=fit(j); M=f(); F=M._neg_ll; both=M._neg_ll.value_and_grad if hasattr(M._neg_ll,'value_and_grad') else M._neg_ll._function().value_and_grad; P=np.array(M._mle_values(),float); nm=list(M.parameter_names); best=float(F(P)); name,vals=D_[J]; k=nm.index(name); hi0=1. if 'ARA' in R['D'] or 'ARI' in R['D'] else np.inf
    al=[.05,.2,.01][j%3]; bd=["two-sided","two-sided","lower","upper"][(j//5)%4]; crit=chi2.ppf(1-al if bd=='two-sided' else 1-2*al,1); print(j,R['D'],R['kw'],'fit',P,name,'critical %.4f'%crit)
    o=[i for i in range(P.size) if i!=k]; prev=[]
    for v in vals:
        def full(z):
            t=np.empty(P.size); t[k]=v; 
            for i,y in zip(o,z): t[i]=(1/(1+np.exp(-y)) if hi0==1 else np.exp(min(y,600))) if i==0 else np.exp(min(y,600))
            return t
        def g(z):
            t=full(z); a,b=both(t); 
            if not np.isfinite(a): return 1e12,np.zeros(len(o))
            d=np.array([(t[i]*(1-t[i]) if (i==0 and hi0==1) else t[i]) for i in o]); s=b[o]*d; return a,np.where(np.isfinite(s),s,0)
        best2=(1e99,None); r=np.random.default_rng(1); S=list(prev)
        base=[np.log(max(P[i],1e-12)) if not (i==0 and hi0==1) else 3. for i in o]
        for q0 in ((-6,-2,0,2,6) if hi0==1 else (-30,-5,-2,0,2,5,12)):
            for sc in (0,-1.5,1.5,4,-4):
                z=np.array(base); 
                if o[0]==0: z[0]=q0
                z[-1]+=sc; S.append(z)
        for z in S:
            y=minimize(g,z,jac=True,method='L-BFGS-B',options=dict(maxiter=400,ftol=1e-15,gtol=1e-10)); 
            y=minimize(lambda z:g(z)[0],y.x,method='Nelder-Mead',options=dict(maxiter=300,xatol=1e-8,fatol=1e-11)) if y.fun<best2[0]+1 else y
            if y.fun<best2[0]: best2=(y.fun,y.x)
        prev=[best2[1]]; print('  %-10.6g deviance %.6f'%(v,2*(best2[0]-best)),'at',full(best2[1]),flush=True)
