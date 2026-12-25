"""python one_peak_check.py: the steps of the one-peak proof. Identities by algebra (sympy), signs far out by series, inequalities at many points in 60 digits."""
import sympy as sp, mpmath as mp, random
M, N, M0, N0, z = sp.symbols('M N M0 N0 z', positive=True)
v = (M**2-1-N)/M; h = v+1/M; e = M**2*(1-N)/(1+N); dM = N; dN = 2*M*N-M-v*N                 # d/dv along the curve, with v read off N = M^2 - vM - 1
D = lambda f: sp.diff(f, M)*dM+sp.diff(f, N)*dN; dot = lambda f: D(f)/(1+N); K = M*(1+N); P = M/N
zero = lambda name, f: print('%-34s' % name, sp.simplify(f) == 0)
zero("dv/dv = 1", D(v)-1); zero("M N. = N - e", M*dot(N)-(N-e)); zero("K. = 2N - e", dot(K)-(2*N-e)); zero("M e. = 2e(e-N^2)/(1-N^2)", M*dot(e)-2*e*(e-N**2)/(1-N**2))
zero("P + v = h(1+N)/N", P+v-h*(1+N)/N); zero("1 + P' = M h (1-N)/N^2", 1+D(P)-M*h*(1-N)/N**2); zero("M N - v = (1-e)(M-v)", M*N-v-(1-e)*(M-v))
zero("N'' = -2N(1-N) where N' = 0", (sp.diff(N*(1+N)-M**2*(1-N), M)*dM/M+2*N*(1-N)))          # M N' = N(1+N) - M^2(1-N): the terms without N'
Y = (N-e)*(1-N**2)-e*(e-N**2); zero("M K.. = 2Y/(1-N^2)", M*dot(2*N-e)-2*Y/(1-N**2))
E, n, a, b = sp.symbols('E n a b'); Yf = (n-E)*(1-n**2)-E*(E-n**2)        # at Y = 0: e. = 2 N.
zero("Y. = -N.[(1-N^2)+4e(1-N)] at Y = 0", (sp.diff(Yf, n)*a+sp.diff(Yf, E)*2*a)+a*((1-n**2)+4*E*(1-n)))
zero("(e - N/2). at e = N/2", (2*E*(E-n**2)/(1-n**2)-(n-E)/2).subs(E, n/2)+n*(3*n**2-2*n+1)/(4*(1-n**2)))
sub = {M: M0, N: N0}; v0, e0, K0 = v.subs(sub), e.subs(sub), K.subs(sub); x0 = v0+M0; s = x0-v-M; B = K0-K+e0*s; C = -2*(s+M)-2*M*N+P*(1+N)*(2*N-e+e0); T = s**2+2*s*M-P*B
zero("T' = C - P' B", D(T)-(C-D(P)*B)); zero("C + B", C+B+(1-e0)*(P-v+2*v0)-(1-e)*(P+v))
L = K-K0+(2*N0-e0)*s+2*s*(N-N0)+s**2*N/M; zero("T = P L", T-P*L)
q = 1+(v-x0)**2*N/M**2; t = 1+(v-x0)/M; lam = -(1+N0)*M0; be = -((2*N0-e0)-2*N0)        # w/g = lam + be * tau, tau = -s
zero("w + q = g L", (lam-be*s)/M+q-L/M); zero("t = g tau", t+s/M)
zero("L/tau^2 at v0: e(1-e)/(M(1-N^2))", N/M-2*dot(N)+dot(2*N-e)/2-e*(1-e)/(M*(1-N**2)))
# far out: g = 1/v - 2/v^3 + 10/v^5 - 74/v^7 + 706/v^9 - 8162/v^11 ..., from h' = h(h - v)
u = sp.symbols('u', positive=True); c = [1]                                              # h = v + 1/v + ..., g = sum c_k v^-(2k+1): g' = g^2 + v g - 1
for k in range(1, 9): c.append(-(2*k-1)*c[k-1]-sum(c[i]*c[k-1-i] for i in range(k)))
g = sum(ck*u**(2*k+1) for k, ck in enumerate(c)); Ms = sp.series(1/g, u, 0, 13).removeO(); Ns = sp.expand(-u**2*sp.diff(Ms, u)); es = Ms**2*(1-Ns)/(1+Ns)
lead = lambda f: sp.series(sp.simplify(f), u, 0, 9)
print('far out, u = 1/v:  1-N =', lead(1-Ns)); print('  N\' =', lead(-u**2*sp.diff(Ns, u))); print('  e - N^2 =', lead(es-Ns**2)); print('  Y =', lead((Ns-es)*(1-Ns**2)-es*(es-Ns**2)))
# the inequalities, at points
mp.mp.dps = 60; m = mp.mpf; random.seed(1)
def at(v):
    H = mp.npdf(v)/(mp.erfc(v/mp.sqrt(2))/2); M = 1/(H-v); N = M*M-v*M-1; e = M*M*(1-N)/(1+N); return dict(v=v, h=H, M=M, N=N, e=e, K=M*(1+N), x=v+M, P=M/N, dP=1-(1+N)*(N-e)/N**2)
pts = [at(m(i)/10) for i in range(-400, 801)]; lo = lambda f: mp.nstr(min(f(p) for p in pts), 4)
print('least of N, 1-N, N-e, e-N/2, e-N^2, Y, 1+P\':', lo(lambda p: p['N']), lo(lambda p: 1-p['N']), lo(lambda p: p['N']-p['e']), lo(lambda p: p['e']-p['N']/2), lo(lambda p: p['e']-p['N']**2), lo(lambda p: (p['N']-p['e'])*(1-p['N']**2)-p['e']*(p['e']-p['N']**2)), lo(lambda p: 1+p['dP']))
n = 0; a1 = a2 = a3 = m(9); print_ = []
for _ in range(60000):
    p, o = random.choice(pts), random.choice(pts); s = o['x']-p['x']
    if s == 0: continue
    n += 1; Lv = p['K']-o['K']+(2*o['N']-o['e'])*s+2*s*(p['N']-o['N'])+s*s*p['N']/p['M']; a1 = min(a1, Lv*p['M']/s**2/p['N']); a2 = min(a2, (s*s/p['M']-Lv)*p['M']/s**2)
print(n, 'pairs: least of L M/(N tau^2)', mp.nstr(a1, 5), 'and of 1 - L M/tau^2', mp.nstr(a2, 5))
