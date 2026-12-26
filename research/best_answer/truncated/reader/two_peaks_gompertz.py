# The Gompertz example of Theorem 9a by the package's own likelihood; and a share or zeros with windows; a hazard ratio with a time touched from both sides
import warnings, numpy as np, surpyval as sp
warnings.simplefilter("ignore")
inf=np.inf
x=[[5,5],[3,3],[4,4],[1,1],[2,6],[5,5]]; c=[0,0,0,0,-1,1]; n=[2,3,3,1,1,3]; t=[[2,9],[2,9],[2,5],[0,5],[2,inf],[0,inf]]
xx=[5,3,4,1,6,5]
d=sp.SurpyvalData(xx,c=c,n=n,t=np.array(t,float))
def ll(a,lev): # hazard e^(lev+a(y-4)) = shape form rate*exp(shape*x)
    return -float(sp.Gompertz._neg_ll_func(d,a,np.exp(lev-4*a),0.,0.,1.))
print("at the points",ll(-.25,-3.22),ll(.59,-.98))
for box in ((-.65,.55,-5.7,-1.7),(.2,1.,-1.58,-.38)):
    a1,a2,b1,b2=box; s=np.linspace(0,1,1500)
    print(box,"border",max(max(ll(a1+(a2-a1)*v,b) for v in s for b in (b1,b2)),max(ll(a,b1+(b2-b1)*v) for v in s for a in (a1,a2))))
