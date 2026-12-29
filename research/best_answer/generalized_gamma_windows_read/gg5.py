# the likelihood that each fit reports beside integrals of the density over the log age, 40 digits, in the windows
import glob,pickle,sys,time,importlib.util,mpmath as mp,numpy as np,warnings; warnings.simplefilter("ignore"); mp.mp.dps=50
sp_=importlib.util.spec_from_file_location("gg1","../gg1.py"); G=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(G)
GX,GW=np.polynomial.legendre.leggauss(24)
def ll(s,p):
    x,kw,_=G.data(s); mu,sg,Q=(mp.mpf(float(q)) for q in p); n=kw.get("n",np.ones(len(x),int)); r=Q/sg; v0=mp.log(float(np.median(x[:,0])))
    lift=mp.exp(r*(v0-mu)) if Q else 0
    def g(v):
        d=mp.mpf(v)
        if Q==0: return -d*(d+2*(v0-mu))/(2*sg**2)
        return d/(Q*sg)-lift*mp.expm1(r*d)/Q**2
    mode=mu-v0 # (log concave, highest there)
    def logI(a,b):
        m=min(max(mode,a),b); top=g(m); tot=mp.mpf(0)
        for side,edge in((1,b),(-1,a)):
            span=abs(edge-m)
            if span==0: continue
            lo,hi=mp.mpf(0),(span if span!=mp.inf else mp.mpf(1))
            while span==mp.inf and top-g(m+side*hi)<70: hi*=2
            if top-g(m+side*hi)>70:
                for _ in range(200):
                    mid=mp.sqrt(lo*hi) if lo>0 else hi/16
                    if top-g(m+side*mid)>70: hi=mid
                    else: lo=mid
                    if lo>0 and hi/lo<1.1: break
            cuts=[hi*mp.mpf(j)/16 for j in range(17)]; cuts=[mp.mpf(0),hi/1024,hi/256,hi/64]+cuts[1:]
            for u,w in zip(cuts,cuts[1:]):
                h=(w-u)/2; c=(u+w)/2
                tot+=h*sum(mp.mpf(q)*mp.exp(g(m+side*(c+h*mp.mpf(z)))-top) for z,q in zip(GX,GW))
        return top+mp.log(tot)
    L=lambda q: -mp.inf if not q>0 else mp.inf if q==np.inf else mp.log(float(q))-v0
    memo={}
    def I(l,h):
        if (l,h) not in memo: memo[l,h]=logI(L(l),L(h))
        return memo[l,h]
    tot=mp.mpf(0)
    for (a,b),c,(l,h),m in zip(x,kw["c"],kw["t"],n):
        a,b,l,h=(float(q) for q in(a,b,l,h))
        v=g(L(a))-mp.log(a) if c==0 else I(a,h) if c==1 else I(l,a) if c==-1 else I(a,b); tot+=int(m)*(v-I(l,h))
    return float(tot)
if len(sys.argv)>3:
    s=int(sys.argv[3]); o=G.fit(s)[0]; print(s,o,'exact',ll(s,o[1])); sys.exit()
O={}; tag=sys.argv[1]
for f in glob.glob(f"../gg1n_{tag}_*.pkl"): O.update(pickle.load(open(f,"rb")))
end=time.time()+float(sys.argv[2]); n=0; off=[]; skip=[]
# (the far ones first)
for s in sorted(O,key=lambda s:-(np.log(O[s][0][1][1])+np.log(abs(O[s][0][1][2])+1e-9)) if O[s][0][1] is not None else 0):
    o=O[s][0]
    if o[1] is None: continue
    if time.time()>end: break
    if o[1][2] and abs(o[1][2])<1e-3: skip.append(s); continue
    try: e=ll(s,o[1])
    except Exception as x: print(s,"no exact",type(x).__name__); continue
    n+=1
    if abs(e-o[2])>1e-4*max(1,abs(e)): off.append((s,o[0],o[1].tolist(),"reported",o[2],"exact",e))
print(tag,"checked",n,"of",len(O),"off",len(off),"left out for |Q|<1e-3:",len(skip)); [print("  ",q) for q in off]
