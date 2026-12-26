import sympy as s
u=s.symbols('u',positive=True) # u=1/v
n=8
# Mills: S/phi = u*sum (-1)^k (2k-1)!! u^2k
R=sum((-1)**k*s.factorial2(2*k-1)*u**(2*k) for k in range(n))
h=1/(u*R); g=h-1/u; M=1/g
M=s.series(s.together(M*u),u,0,2*n-4).removeO()/u  # M = v(...)
v=1/u
N=s.expand(M**2-v*M-1)
ser=lambda e,k=8:s.series(s.together(e),u,0,k)
Ns=ser(N);e=M**2*(1-N)/(1+N)
print('M',s.expand(M));print('N',Ns);es=ser(e);print('e',es)
print('e-N^2',ser(e-N**2));print('2e-N',ser(2*e-N,3));print('N-e',ser(N-e,5));print('(v)',ser(N-N**3-e+2*e*N**2-e**2,8))
