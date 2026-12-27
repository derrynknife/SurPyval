"""cliff.py's, but not to be computed a little past the maximum; and a profile that
can only be followed in short steps, with its maximum far out."""
exec(open("../wt/cliff.py").read().split("for k in (3.")[0])
for k in (30.,300.,3e3,1e5):
  for past in (0.,1.,3.):      # the edge lies `past`/k beyond the maximum
    C=Counter(); ex=None; top=-40.3+np.log(10*k)/k; edge=top-past/k
    for u0 in np.linspace(-30,-10,161):
        def f(p):
            if float(getattr(p[0],"_value",p[0]) if not hasattr(p[0],"_value") else getattr(p[0]._value,"_value",p[0]._value))<edge: return p[0]*np.nan
            return 0.1*p[0]+anp.exp(-k*(p[0]+40.3))+(p[1]-1.)**2
        o,n=walk(O,f,[u0,1.],1500),walk(N,f,[u0,1.],1500); C[(o[0],"->",n[0])]+=1
        if o[0]=="interior" and n[0]=="run-off" and ex is None: ex=(u0,o,n)
    print("steepness",k,"edge",past,dict(C),ex)
P=N.profile_point; PO=O.profile_point
def short(mod,h,peak):
    base=P if mod is N else PO
    def pp(fun,guess,j,w):
        if abs(w-O.to_log(float(guess[j])))>h: return None
        return base(fun,guess,j,w)
    mod.profile_point=pp
    f=lambda p:anp.exp(0.02*(p[0]-peak))-0.02*p[0]+(p[1]-1.)**2
    try: r=mod.walk_profile(f,np.array([-10.,1.]),0,one_sided=(0,)); return None if r is None else (r.kind,r.res is not None and r.res.x[0])
    finally: mod.profile_point=base
for h,peak in ((.5,-60),(.5,-150.),(1.,-150.),(1.,-400.),(3.,-900.)): print("steps of at most",h,"maximum at",peak,"dev",short(O,h,peak),"branch",short(N,h,peak))
