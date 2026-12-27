import subprocess,sys
R="surpyval/univariate/regression/_rare_groups.py"; F="surpyval/univariate/regression/_fit_skeleton.py"
T=["surpyval/tests/univariate/regression/test_truncation.py","surpyval/tests/univariate/regression/test_proportional_odds_far_out.py"]
def one(name,f,a,b):
    s=open(f).read(); assert s.count(a)==1,(name,s.count(a)); open(f,"w").write(s.replace(a,b))
    try: o=subprocess.run([sys.executable,"-m","pytest","-q","-n","2","-x","-k","2400 or likelihood or brought or runs_off or users_own or rare",*T],capture_output=True,text=True).stdout.strip().split("\n")
    finally: open(f,"w").write(s)
    print(name,"|",[l[:130] for l in o if l.startswith("FAILED")][:2],o[-1],flush=True)
one("no peak check",R,"if found.fun < reached and _is_a_peak(whole, found.x)","if found.fun < reached")
one("sign PO",R,"return -1.0 if kind == PROPORTIONAL_ODDS else 1.0","return 1.0")
one("exponential place",R,"own = np.array([np.exp(-place)])","own = np.array([np.exp(place)])")
one("no shapes",R,"for b in (frame.wide,) if frame.held else _SHAPES:","for b in ():")
one("no back among",R,"starts = [_back_among_the_data(frame, here)]","starts = [None]")
one("no short of",R,"        starts.append(some.short_of_it)","        pass")
one("reads the same always",F,"return abs(ours - careful) <= _READS_THE_SAME * max(1.0, abs(careful))","return True")
one("no move",F,"                verdict = _back_from_a_limit(\n                    lower,","                verdict = (lambda v,*a: v)(\n                    lower,")
one("fixed not barred",F,"                and not fixed\n                and _no_bounds(bounds[fitter.k_dist :])\n            ):\n\n                def own","                and _no_bounds(bounds[fitter.k_dist :])\n            ):\n\n                def own")
one("two_peaks off",F,"left = two_peaks(verdict, lower)","left = left")
