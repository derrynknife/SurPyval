"""The form J1 in arb, for the last two boxes."""
from arbj import *
def F(k0,k1,q0,q1):
    k,q=B(k0,k1),B(q0,q1); h=1/(mom(A(k0),A(q1))[0].union(mom(A(k1),A(q0))[0]))
    y=acb(A(k0)+1).digamma().real.union(acb(A(k1)+1).digamma().real)-q.log(); p=tri(k0,k1)
    c=arb(1);s1=s2=a=b=d=arb(0)
    for j in range(1,40): r=1/(k+j); c=c*q*r; s1+=r; s2+=r*r; a+=c; b+=c*s1; d+=c*(s1*s1+s2)
    U=a*(y*y-p)+2*y*b+d; Z=1+k*k*(U+y*y)+h*k*((1+a)*y+b)**2
    return 1+k*k*U+h*k*k/(k+h)*(a*y+b)**2-q/(k+h)*Z
for b in ([1.8,1.825,.25001893506288453,.2621896707133735],[1.975,2.0,.3170927311404014,.32471894340724017]):
    h=1/mom(A(b[0]),A(b[2]))[0]; print(cover(F,b,0,12),F(b[0],b[0],b[2],b[2]),J(b[0],b[0],b[2],b[2])/h/(A(b[0])+h))
