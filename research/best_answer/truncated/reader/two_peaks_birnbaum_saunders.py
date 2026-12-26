# a valid example for the BirnbaumSaunders: a rectangle with V > 0 all over. Bounds by the page's own programme (border), values by the package.
import sys,time,itertools,numpy as np,surpyval as sp;np.seterr(all='ignore')
sys.path.insert(0,'research/best_answer/highest_peak')
from a_peak_beside_one_time import border,value
import importlib.util
from scipy.optimize import minimize
from scipy.special import log_ndtr
f='BirnbaumSaunders';best=[]
t0=time.time()
for l1,l3,n1,n2,n3 in itertools.product((5,6,7,8,9),(0,),(1,2,5),(5,10,20,50),(1,2,5)):
    d=(l1,l3,n1,n2,n3)
    if time.time()-t0>45:break
    g=lambda q:-value(f,d,q[0],q[1]) if q[1]<np.exp(q[0]) else 1e9
    r=min((minimize(g,s,method='Nelder-Mead',options=dict(maxiter=300)) for s in([2.,1.4],[1.2,1.])),key=lambda r:r.fun)
    o,t=r.x
    if not(t<np.exp(o)*.98):continue
    for lo in(.3,.6,1.):
        for hi in(.6,1.2):
            for dn in(.6,1.,1.4):
                for w in(.8,1.5):
                    b=(o-lo,o+hi,t-dn,t+w)
                    if b[3]>=np.exp(b[0])*.999 or b[2]<=-np.exp(b[0]):continue
                    m=-r.fun-border(f,d,b,300)
                    if m>0:best.append((m,d,tuple(np.round(b,3)),(round(o,3),round(t,3))))
best.sort(reverse=True)
for m,d,b,p in best[:3]:
    print(d,b,p,'inside >',value(f,d,*p),'border <',border(f,d,b,4000),'least U+V-(U-V)=2V on it',np.exp(b[0])-b[3])
if best:
    m,d,b,(o,t)=best[0];s=np.exp(o);U,V=(s+t)/2,(s-t)/2
    q=(1/np.sqrt(U*V),10*V/U);D=sp.BirnbaumSaunders;l1,l3,n1,n2,n3=d
    S=lambda x:float(D.log_sf(np.array([x*1.]),*q)[0])
    for eps in(0,1e-3):
        print('package, alpha, beta',np.round(q,4),n1*(float(D.log_df(np.array([10.]),*q)[0])-S(l1)+np.log(20))+n2*float(D.log_ff(np.array([10-eps]),*q)[0])+n3*S(10))
print(len(best),time.time()-t0)
