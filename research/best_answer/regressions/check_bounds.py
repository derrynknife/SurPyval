"""python check_bounds.py: the inequalities that part 7 rests on, at random points in 30 to 50 digits. Each number has to be 0 or below"""
import random
import mpmath as mp
def concave(n=20000):
    """h^2 times the second derivative in h of log(1 - exp(-h c)) - log(1 - exp(-h A)), c <= A; and the formula against a derivative by mpmath"""
    g = lambda x: x/(2*mp.sinh(x/2)); worst = -mp.inf; off = 0
    for i in range(n):
        A = mp.mpf(10)**random.uniform(-6, 3); c = A*mp.mpf(10)**random.uniform(-8, 0); h = mp.mpf(10)**random.uniform(-6, 2); worst = max(worst, g(h*A)**2-g(h*c)**2)
        if i < 200: A = mp.mpf(random.uniform(.1, 5)); c = A*random.random(); h = mp.mpf(random.uniform(.1, 3)); off = max(off, abs(mp.diff(lambda t: mp.log(-mp.expm1(-t*c))-mp.log(-mp.expm1(-t*A)), h, 2)-(g(h*A)**2-g(h*c)**2)/h**2))
    return worst, off
def far(n=20000):
    """step 2: log of a row's chance + b * its distance - 3/2, for b >= 1/(s - l), 1/(r - l)"""
    worst = -mp.inf
    for _ in range(n):
        l = 0.; s = random.choice([0, random.random()]); e = s+random.random(); r = e+random.choice([0, random.random()]); b = max(1/x for x in (s-l, r-l) if x > 0)*10**random.uniform(0, 1.5); w = random.uniform(-1, 4)
        H = lambda p, q: mp.exp(b*(q-w))-mp.exp(b*(p-w)); v = -H(l, s)+mp.log(-mp.expm1(-H(s, e)))-mp.log(-mp.expm1(-H(l, r))); worst = max(worst, v+b*((min(w, r)-e if w > e else 0)+(s-w if w < s and s > l else 0))-1.5)
    return worst
def open_end(n=4000):
    """a unit from new, found failed, no end: log(1 - e^-x) - d x - d log d, d < 1"""
    worst = -mp.inf
    for _ in range(n): d = mp.mpf(10)**random.uniform(-12, -.01); x = mp.mpf(10)**random.uniform(-3, 2); worst = max(worst, mp.log(-mp.expm1(-x))-d*x-d*mp.log(d), -mp.log(1+d)-d*mp.log((1+d)/d)-d*mp.log(d))
    return worst
def shut_end(n=3000):
    """the same in a window that ends at r: the gain of a hazard h + b (d y + R y/(e^y - 1)), y = h exp(b r)/b"""
    worst = -mp.inf
    for _ in range(n):
        e = random.random(); r = e+(1-e)*random.random(); q = mp.mpf(10)**random.uniform(-6, .3); b = q*random.random(); D = mp.mpf(10)**random.uniform(-4, 1); d = D*mp.exp(-q*r); R = (r-e)*mp.exp(-q*(r-e))
        y = mp.mpf(10)**random.uniform(-3, 1.5); h = y*b/mp.exp(b*r); worst = max(worst, -D*h+mp.log(-mp.expm1(-h*mp.exp(b*e)/b))-mp.log(-mp.expm1(-y))+b*(d*y+R*y/mp.expm1(y)))
    return worst
if __name__ == "__main__":
    mp.mp.dps = 50; random.seed(5); a, off = concave(); print("concave in h:", mp.nstr(a, 4), "; formula off by", mp.nstr(off, 3)); mp.mp.dps = 30
    print("far out:", mp.nstr(far(), 4)); mp.mp.dps = 40; print("from new, no end:", mp.nstr(open_end(), 4)); print("from new, a window that ends:", mp.nstr(shut_end(), 4))
