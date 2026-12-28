import subprocess,sys
def one(name,f,a,b,n=1):
    s=open(f).read(); assert s.count(a)==n,(name,s.count(a)); open(f,"w").write(s.replace(a,b))
    D="surpyval/tests/univariate/regression/"
    try: o=subprocess.run([sys.executable,"-m","pytest","-q","-n","2","-k","2400",D+"test_truncation.py"],capture_output=True,text=True).stdout.strip().split("\n")
    finally: open(f,"w").write(s)
    print(name,"|",[l[60:170] for l in o if l.startswith(("FAILED","ERROR"))][:4],o[-1],flush=True)
F="surpyval/univariate/regression/_fit_skeleton.py"; E="surpyval/univariate/regression/_every_peak.py"
one("ends not told",F,"        peaks.ends = False\n        return peaks","        return peaks")
one("highest not asked",E,"peaks is not None and peaks.ends and bool(np.isfinite(peaks.highest))","peaks is not None and peaks.ends")
one("limited coefficients",F,"        if not unlimited:\n            return verdict, init_t, None","        if False:\n            return verdict, init_t, None")
one("direct held too",F,"if log_linear and direct is None and (unlimited","if log_linear and (unlimited")