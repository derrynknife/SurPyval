exec(open('small.py').read().split('for a in')[0])
for a in (3.0,.5,1e-3,1e-8,1e-20,1e-60,1e-100,1e-140,1e-150):
    o=evaluate(lambda p:log_gammainc(p[0],Iv(2.0)),np.array([[a]]),np.array([[a]]),2)
    v,d,h=ref(a,2.0)
    print(a,float(o.bend.lo.ravel()[0])<=h<=float(o.bend.hi.ravel()[0]),"H",o.bend.lo[0,0,0],o.bend.hi[0,0,0],"exact",mp.nstr(h,8))
def T(p): return log_gammainc(p[0],Iv(2.0))-0.0*p[0]
# what a proof makes of it: log P(a,2)-(log a)^2/... rises towards a=1e-150 .. a region whose best end is the upper one
L=lambda p: log_gammainc(p[0],Iv(2.0))*(-1.0)     # rises with a: best at the upper end
for r in (([1e-200],[1e-155]),([1e-3],[1e-2])):
    m=prove_maximum(L,r[0],r[0],r[1],-np.inf); print("fit at the lower end",r,m.status,m.gap,m.point)
S=lambda p: 1e155*log_gammainc(p[0],Iv(2.0))*(-1.0)
m=prove_maximum(S,[1e-200],[1e-200],[1e-155],-np.inf); print(m.status,m.gap)
