import subprocess,sys
F="surpyval/degradation/destructive.py"; s=open(F).read()
a="            if peak:\n                # The check allows"; assert s.count(a)==1
t=s.replace(a,"            settled = settled and not here.fun < float(fun_own(at)) - 1e-6\n"+a); open(F,"w").write(t)
