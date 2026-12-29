import warnings, sys, copy, threading, numpy as np, surpyval as sp; sys.setrecursionlimit(400); warnings.simplefilter("ignore")
from surpyval.utils.aliases import is_own
x=np.array([3.,5,7,8,9,12,15,18.]); T=type(sp.Weibull)
def show(t,f):
    try: r=f()
    except RecursionError: r="RECURSION"
    except Exception as e: r=type(e).__name__+": "+str(e)[:240]
    print("-",t,":",r)
# ways a user has written these before
class A(T):                     # calls the family by its name, not by super()
    def Hf(self,x,*p): return T.Hf(self,x,*p)/2
    def hf(self,x,*p): return T.hf(self,x,*p)/2
show("T.Hf(self..)",lambda:A("A").fit(x).params)
class B(T):                     # uses another of its own functions inside
    def Hf(self,x,a,b): return (x/a)**b/2
    def sf(self,x,a,b): return np.exp(-self.Hf(x,a,b))
    def hf(self,x,a,b): return b/a*(x/a)**(b-1)/2
show("self.Hf in sf",lambda:B("B").fit(x).params)
class C(T):                     # mean through super()
    def Hf(self,x,a,b): return super().Hf(x,2*a,b)
    def hf(self,x,a,b): return super().hf(x,2*a,b)
    def mean(self,a,b): return super().mean(2*a,b)
    def qf(self,u,a,b): return super().qf(u,2*a,b)
show("own mean by super(), against the truth",lambda:(C("C").mean(10.,2.),sp.Weibull.mean(20.,2.)))
def mk(F,k):
    class C(type(F)):
        def Hf(self,x,a,*b): return super().Hf(x,a*k,*b)
        def hf(self,x,a,*b): return super().hf(x,a*k,*b)
        def mean(self,a,*b): return super().mean(a*k,*b)
        def qf(self,u,a,*b): return super().qf(u,a*k,*b)
    return C("C")
for n,p in (("InverseGaussian",(10.,30.)),("Poisson",(4.,)),("NegativeBinomial",(3.,.4)),("GeneralizedF",(2.,.5,.4,.6)),("ExpoWeibull",(10.,2.,1.3)),("DiscreteWeibull",(.4,1.2))):
    F=getattr(sp,n); c=mk(F,2.); q=(2*p[0],*p[1:]); u=np.array([.3,.9])
    show(n+" qf, mean by super()",lambda:(c.qf(u,*p),"true",F.qf(u,*q),"|",c.mean(*p),"true",F.mean(*q)))
class D(T):
    def sf(self,x,*p): return np.exp(-super().Hf(x,*p)/2)
show("sf from super().Hf",lambda:D("D").fit(x).params)
class E(T):
    def df(self,x,*p): return super().hf(x,*p)/2*np.exp(-super().Hf(x,*p)/2)
    def sf(self,x,*p): return super().sf(x,*p)**.5
show("df and sf",lambda:E("E").fit(x).params)
class Ab(T):
    def __init__(self): super().__init__("ab")
    @staticmethod
    def Hf(x,a,b): return (x/a)**b/2
show("a static Hf",lambda:Ab().fit(x).params)
import functools
o=copy.copy(sp.Weibull); o.Hf=functools.partial(lambda k,x,a,b:(x/a)**b*k,.5); show("a partial on a copy",lambda:o.fit(x).params)
r=[]; ts=[threading.Thread(target=lambda:r.append(tuple(A("A").fit(x).params.round(6)))) for _ in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]; show("threads",lambda:set(r))
