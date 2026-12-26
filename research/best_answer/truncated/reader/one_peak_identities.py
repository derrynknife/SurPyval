# exact algebra of the identities, in the free symbols M,N (v from them)
import sympy as s
M,N,M0,N0=s.symbols('M N M0 N0',positive=True)
v=lambda M,N:(M**2-1-N)/M
e=lambda M,N:M**2*(1-N)/(1+N)
K=lambda M,N:M*(1+N)
z=lambda x:s.simplify(x)
Np=2*M*N-M-v(M,N)*N; Nd=Np/(1+N)
E=e(M,N);Ed=s.diff(E,M)*N/(1+N)+s.diff(E,N)*Nd
Kd=s.diff(K(M,N),M)*N/(1+N)+s.diff(K(M,N),N)*Nd
print('MN.',z(M*Nd-(N-E)),'K.',z(Kd-(2*N-E)),'Me.',z(M*Ed-2*E*(E-N**2)/(1-N**2)))
P=M/N;Pp=s.diff(P,M)*N+s.diff(P,N)*Np;f=-Pp
print('f',z(f-(N-E*(1+N))/N**2),'1-f',z(1-f-(1-N)*(M**2-N)/N**2),'P+v',z(P+v(M,N)-(1+N)*(M**2-N)/(M*N)))
e0=e(M0,N0);sg=v(M0,N0)+M0-v(M,N)-M;B=K(M0,N0)-K(M,N)+e0*sg
C=-2*(sg+M)-2*M*N+P*(1+N)*(2*N-E+e0)
print('C',z(C-(-2*sg+(1+N)*P*(e0-E))),'C+B',z(C+B-((e0-E)*(P+v(M,N))-2*(1-e0)*(v(M0,N0)-v(M,N)))))
E1,NN=s.symbols('E1 NN');ed=2*E1*(E1-NN**2)/(1-NN**2);nd=NN-E1
phi=NN-NN**3-E1+2*E1*NN**2-E1**2
d=s.diff(phi,NN)*nd+s.diff(phi,E1)*ed
print('(v) link',z((2*nd-ed)*(1-NN**2)/2-phi), 'at zero', s.factor(z((s.diff(phi,NN)+2*s.diff(phi,E1))) ))
