"""Theorem 5a of ph_one_curve.rst from the density itself, 40 digits. No random numbers."""
import mpmath as mp
mp.mp.dps=40
def L(b,u,g):
    v=mp.mpf(0)
    for x,z,r in((mp.e**-4,-1,1),(mp.e**-4,1,1),(mp.mpf(1),0,None)):
        t=mp.e**(u+g*z); v+=mp.log(b)+u+g*z+(b-1)*mp.log(x)-t*x**b
        if r: v-=mp.log(-mp.expm1(-t*r**b))
    return v
gr=lambda b,u,g:[mp.diff(L,(b,u,g),d) for d in((1,0,0),(0,1,0),(0,0,1))]
p=mp.findroot(gr,(.733,.052,2.851)); print('point',[mp.nstr(v,12) for v in p],'height',mp.nstr(L(*p),12),'mirror',mp.nstr(L(p[0],p[1],-p[2]),12))
H=mp.matrix(3,3)
for i in range(3):
    for j in range(3):
        d=[0,0,0];d[i]+=1;d[j]+=1;H[i,j]=mp.diff(L,tuple(p),tuple(d))
print('eigenvalues',[mp.nstr(v,8) for v in mp.eigsy(H)[0]])
print('at (3/4,0,3)',mp.nstr(L(mp.mpf(3)/4,0,3),10))
h=lambda c,w:3*mp.log(w)-2*mp.log(-mp.expm1(-w))-c*w
s=lambda c,w:3-2*w/mp.expm1(w)-c*w
for c,w1,w2 in((1,2.5,2.6),(mp.mpf('1.18'),2.0,2.1)):
    a,b_=mp.mpf(w1),mp.mpf(w2);u1,u2=mp.log(a),mp.log(b_);s1,s2=s(c,a),s(c,b_)
    x=(h(c,b_)-h(c,a)+s1*u1-s2*u2)/(s1-s2); print('two tangents in log w, c',c,'slopes',mp.nstr(s1,5),mp.nstr(s2,5),'height at most',mp.nstr(h(c,a)+s1*(x-u1),8))
