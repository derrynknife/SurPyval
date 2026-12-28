import subprocess,sys
def one(name,f,a,b,n=1):
    s=open(f).read(); assert s.count(a)==n,(name,s.count(a)); open(f,"w").write(s.replace(a,b))
    D="surpyval/tests/degradation/"
    try: o=subprocess.run([sys.executable,"-m","pytest","-q","-n","3",D+"test_destructive_paths_and_units.py",D+"test_gamma_run_off.py"],capture_output=True,text=True).stdout.strip().split("\n")
    finally: open(f,"w").write(s)
    print(name,"|",len([l for l in o if l.startswith(("FAILED","ERROR"))]),o[-1],flush=True)
F="surpyval/degradation/destructive.py"; G="surpyval/degradation/process_models.py"
one("none",F,"#: The location for the limit","#: The  location for the limit")
one("path not held",F,"        ended = loc <= 0\n","        ended = loc < -np.inf\n")
one("nan below 0 gone",F,"            return np.nan\n        return self._neg_ll_at","            pass\n        return self._neg_ll_at")
one("no second search",F,"                res = self._in_any_unit(dist, phi_t, y, c, (fun, res))","                pass")
one("ridge step off",F,"if np.isfinite(on.fun) and on.fun < here.fun - 1e-6:","if False:")
one("keeps lower",F,"if not np.isfinite(value) or value > res.fun + 1e-6:","if not np.isfinite(value):")
one("gamma scale sign",F,'"Gamma": (0.0, -1.0,','"Gamma": (0.0, 1.0,')
one("IG scale",F,'"InverseGaussian": (1.0, 1.0,','"InverseGaussian": (1.0, 0.0,')
one("alpha per step",G,"alpha = max(cls._start(dt, dy)[0], min(gamma_rate(dt, dy)[0], 1e6))","alpha = cls._start(dt, dy)[0]")
one("refit searched",G,"                and (fitted_anyway() or estimates_only_active())\n","                and False\n")
