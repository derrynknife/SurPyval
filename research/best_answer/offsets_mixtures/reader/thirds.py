# the constants in Theorem 16, by themselves, on a fine grid in 40 digits' arithmetic
import mpmath as mp
mp.mp.dps=40
def grid(f,a,b,n=6000): return [f(mp.mpf(a)+(mp.mpf(b)-a)*i/n) for i in range(n+1)]
lam=lambda z:mp.npdf(z)/mp.ncdf(z)
def nrm(z): l=lam(z); w=z+l; return -l*w, l*(w*w+l*w-1)
v=grid(nrm,-30,8); print("normal, log G: second in",mp.nstr(min(a for a,_ in v),6),mp.nstr(max(a for a,_ in v),6),"third in",mp.nstr(min(b for _,b in v),6),mp.nstr(max(b for _,b in v),6),"(allowed 5/3)")
z=mp.mpf('.7'); print(" derivative check",mp.nstr(mp.diff(lambda q:mp.log(mp.ncdf(q)),z,3)-nrm(z)[1],3))
def ev(z): t=mp.exp(z); e=t/mp.expm1(t); s=t+e-1; return -e*s, e*(s*(s+e)-t)
v=grid(ev,-20,5); print("smallest, found failed: second in",mp.nstr(min(a for a,_ in v),6),"third in",mp.nstr(min(b for _,b in v),6),mp.nstr(max(b for _,b in v),6),"(allowed 1/2 and 1)")
print(" derivative check",mp.nstr(mp.diff(lambda q:mp.log(-mp.expm1(-mp.exp(q))),z,2)-ev(z)[0],3),mp.nstr(mp.diff(lambda q:mp.log(-mp.expm1(-mp.exp(q))),z,3)-ev(z)[1],3))
