"""Plant one fault at a time and run the tests that should see it."""
import subprocess,sys,os
R=os.getcwd(); M="surpyval/multistate/"; C="surpyval/univariate/competing_risks/"
TM="surpyval/tests/multistate/"; TC="surpyval/tests/univariate/competing_risks/"
al,an=TC+"test_alone.py",TM+"test_answers.py"
F=[
("together: ages that only touch",C+"_alone.py","None not in scales and last < first","None not in scales and last <= first",[al,an]),
("together: no look at late entry",C+"_alone.py","if entry is not None and np.any(np.asarray(entry) > min(starts)):","if False:",[al,an]),
("proven_none: another's window may hold the age",C+"_alone.py","            and np.all(rows.low[other] < at.min())\n","",[al,an]),
("proven_none: another's window not over",C+"_alone.py","np.max(np.where(other, rows.high, rows.low))","np.max(rows.low)",[al,an]),
("at_a_limit: causes not recorded",C+"_alone.py"," or any(map(is_missing_event, e))","",[al,an]),
("shape ratio: pivots exchanged",C+"_shape_ratio_proof.py","((r0, self.low[rows]), (r1, self.high[rows]))","((r0, self.high[rows]), (r1, self.low[rows]))",[TC+"test_shape_ratio_proof.py"]),
("shape ratio: only ratios above the fit's",C+"_shape_ratio_proof.py","for up in (True, False):","for up in (True,):",[TC+"test_shape_ratio_proof.py"]),
("shape ratio: box without the covariance",C+"_shape_ratio_proof.py","                out -= (1.0 + share) * np.einsum(","                out -= 0.0 * np.einsum(",[TC+"test_shape_ratio_proof.py"]),
("shape ratio: no look outside the box",C+"_shape_ratio_proof.py","                if found is None or found[0] - level > below:","                if False:",[TC+"test_shape_ratio_proof.py"]),
("illness: remainder of log g halved",M+"_illness_proof.py","(r1 + r2) ** 2 / 24.0","(r1 + r2) ** 2 / 48.0",[TM+"test_illness_proof.py"]),
("illness: no remainder of A",M+"_illness_proof.py","each * (p * bend + r3 * off + 2.0 * _OFF)","each * (2.0 * _OFF)",[TM+"test_illness_proof.py"]),
("illness: corner of A at the high share",M+"_illness_proof.py","A = (1 - p0) * left(l1) + p0 *","A = (1 - p1) * left(l1) + p1 *",[TM+"test_illness_proof.py"]),
("two way: whole numbers the other way",M+"_two_way_proof.py","return more > 0 or (","return more >= 0 or (",[TM+"test_two_way_proof.py",TM+"test_constant_rates_proof.py"]),
("two way: limit without margin sign",M+"_two_way_proof.py","if level > limit + margin:","if level > limit - margin:",[TM+"test_two_way_proof.py"]),
("two way: no end at infinity",M+"_two_way_proof.py","np.where(np.isinf(s1), -rounding, room)","np.where(np.isinf(s1), 1.0, room)",[TM+"test_two_way_proof.py"]),
("unknown times: a state never left",M+"_unknown_times_proof.py","if not (np.all(d.least > 0) and np.all(d.moves > 0)):","if False:",[TM+"test_unknown_times_proof.py"]),
("unknown times: open ranges allowed",M+"_unknown_times_proof.py","np.where(ended, room, -rounding)","np.where(ended, room, 1.0)",[TM+"test_unknown_times_proof.py"]),
("truncated: two ways allowed",M+"_truncated_times_proof.py","return ways[0] if single and len(ways) == 1 else None","return ways[0] if ways else None",[TM+"test_truncated_times_proof.py"]),
("a user's own law taken for the package's",C+"_shape_ratio_proof.py","names = [own_name(dist) for dist in dists]","names = [dist.name for dist in dists]",[TM+"test_proofs_users_laws.py",TC+"test_shape_ratio_proof.py"]),
("panel: moved to a run-off",M+"_starts.py",None,None,[]),
]
for name,f,a,b,t in F:
    if a is None: continue
    s=open(f).read(); k=s.count(a)
    if k<1: print("NOT FOUND",name,flush=True); continue
    open(f,"w").write(s.replace(a,b,1))
    try:
        p=subprocess.run([sys.executable,"-m","pytest","-q","-x","-p","no:cacheprovider",*t],capture_output=True,text=True,timeout=1500); o=[l for l in p.stdout.splitlines() if l.startswith(("FAILED","ERROR"))]; print("SEEN  " if p.returncode else "MISSED",name,"|",(o or p.stdout.splitlines()[-1:])[0][:150],flush=True)
    except subprocess.TimeoutExpired: print("TIME",name,flush=True)
    finally: open(f,"w").write(s)
