"""A LogNormal seen through windows, with two peaks: a search from the lower one."""
import sys; sys.path.insert(0,sys.path[0])
from ceiling import *
data=dict(x=[[5,5],[1,1],[1,1],[1,2]],c=[1,0,1,2],n=[1,1,3,2],tl=[4,0,0,1],tr=[inf,5,inf,4]); P=problem("LogNormal",**data)
start=float(P.L(*where(P,"LogNormal",(.3891,.5014)))); status,best,at,n,t,info=solve(P,start)
print("from %.5f: %s, nothing is above %.5f by more than 1e-6; that is at mu %.3f, sigma %.3f; %d triangles, %.2f s"%(start+P.off,status,best+P.off,P.y0-at[1]*P.w/at[0],P.w/at[0],n,t))
