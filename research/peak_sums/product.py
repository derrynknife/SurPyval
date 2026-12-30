"""No grid, no search, no steps that repeat until they settle: two circles' worth of points for the shape, one circle for the scale.
 best scale:   f(v) = c + r * sum_j w_j^2 / l_f(c + r w_j, v)  /  sum_j w_j / l_f(c + r w_j, v)      (w_j = the M-th roots of 1)
 flat points:  Z = log( prod_k |g(v_k at R2)| / |g(v_k at R1)| ) / (N log(R2/R1)),  v_k = mid + half/2 (R z_k + 1/(R z_k)),  z_k the N-th roots of 1"""
from common import *
np.seterr(all="ignore")
golden=dict(x=[4,4,2,2],c=[-1,1,-1,1],n=[31,1,10,10],tl=[0.,0,1,1]); inf=np.inf
three=dict(x=[5,5,5,13,2,4,4,5,6],c=[-1,-1,-1,-1,1,1,1,1,1],tl=[0.,0,0,8,0,0,1,3,3],tr=[8,13,inf,inf,inf,inf,inf,13,13],w=[30.0482819632,174.664913893,294.372269445,37.9367524812,28.421695989,166.400050779,100.833891624,134.623075433,32.6990683939])
def scale_by_sums(d,v,c,r,M):
    b=shape(v); w=np.exp(2j*np.pi*(np.arange(M)+.5)/M); F=c[None,:]+r*w[:,None]; B=np.broadcast_to(b,F.shape); q=1/d.all(F.ravel(),B.ravel())[1].reshape(F.shape); return c+r*(w[:,None]**2*q).sum(0)/(w[:,None]*q).sum(0)
def g_at(d,v,M,line,r):
    f=scale_by_sums(d,v,line(v),r,M); b=shape(v); return b*d.all(f,b)[2]
def Z(d,v0,v1,R1,R2,N,M,line,r):
    z=np.exp(2j*np.pi*(np.arange(N)+.5)/N); mid,half=.5*(v0+v1),.5*(v1-v0); P=[]
    for R in (R1,R2): v=mid+half/2*(R*z+1/(R*z)); P.append(np.log(np.abs(g_at(d,v,M,line,r))).sum())
    return (P[1]-P[0])/N/np.log(R2/R1)
if __name__=="__main__":
    for name,d0,(v0,v1),want in (("two peaks",golden,(-2.,2.),3),("three peaks",three,(-1.2,6.6),5)):
        d=D3(d0); y=np.linspace(v0,v1,60); f=d.GG(y)[2]; co=np.polyfit(y,f,3); line=lambda v:np.polyval(co,v); print(name,"scale's line is off by",np.abs(line(y)-f).max().round(3),"wanted",want)
        for R1,R2 in ((1.15,1.3),(1.1,1.2)):
            for M in (12,24):
                print("  R",R1,R2,"inner",M,[(N,round(Z(d,v0,v1,R1,R2,N,M,line,.6),6)) for N in (8,16,32,64,128,256)])
