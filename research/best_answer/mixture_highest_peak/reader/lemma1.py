import mpmath as mp,random; random.seed(3); mp.mp.dps=50; worst=9; w2=9
for _ in range(40000):
    K=random.randint(1,4); xp=mp.exp(random.uniform(-12,4)); tau=mp.exp(random.uniform(-6,3)); W=mp.exp(random.gauss(0,5)); S=lambda x:mp.exp(-x)
    f=s=sp=mp.mpf(0)
    for _ in range(K): q=mp.mpf(random.choice([1,1-1e-6,random.random(),10**random.uniform(-6,0)])); X=mp.exp(random.uniform(-15,5)); w=mp.exp(random.gauss(0,5)); f+=w*q*X*S(X); s+=w*S(X*mp.exp(-q*tau)); sp+=w*S(X)
    r=W*xp*S(xp)/(W*xp*S(xp)+f); sj=W*S(xp*mp.exp(-tau)); rho=sj/(sj+s); rp=W*S(xp)/(W*S(xp)+sp)
    worst=min(worst,mp.exp(xp-1)/(xp*(1-mp.exp(-tau)))*r/rho); w2=min(w2,mp.exp(xp)*rp/rho)
print("Lemma 1: least bound/share",mp.nstr(worst,8),mp.nstr(w2,8))
