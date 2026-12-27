exec(open("../wt/lcfit.py").read().split("for seed in range(int(sys.argv[3])")[0])
for seed in range(240):
    r=np.random.default_rng([seed,141]); D=data(r,("any","any","exact","range")[seed%4]); law=(sp.LogLogistic,sp.Logistic)[seed%2]; why.clear()
    if law is sp.Logistic: D={k:(np.log(v) if k in("x","tl","tr") else v) for k,v in D.items()}
    try: m=law.fit(**D)
    except Exception as e: continue
    if not why["another member is higher"]: continue
    A=P.ages_of(m.dist,m.surv_data); L=-m.neg_ll(); at=P.member_at(A,m.params); z=[minimize(lambda q:-float(np.nan_to_num(P.likelihood(A,np.exp(q[0]),q[1])[0],nan=-1e300)),[np.log(at[0])+d,at[1]],method="Nelder-Mead",options=dict(maxiter=4000,xatol=1e-13,fatol=1e-14)).fun for d in (0,1e-3,-1e-3)]
    print(seed,law.name,m.maximum,"ll %.9g"%L,"a member higher by %.3g"%(-min(z)-L),"b %.3g"%at[0],"units %.3g"%D["n"].sum(),dict(why))
