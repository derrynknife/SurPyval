import subprocess,sys
def one(name,f,a,b):
    s=open(f).read(); assert s.count(a)==1,(name,s.count(a)); open(f,"w").write(s.replace(a,b))
    try: o=subprocess.run([sys.executable,"-m","pytest","-q","-n","2","surpyval/tests/multistate/test_panel_fit_ends.py","surpyval/tests/multistate/test_parametric_panel_run_off.py","surpyval/tests/multistate/test_two_way_proof.py"],capture_output=True,text=True).stdout.strip().split("\n")
    finally: open(f,"w").write(s)
    print(name,"|",[l[:150] for l in o if l.startswith("FAILED")],o[-1],flush=True)
M="surpyval/multistate/"
one("none",M+"panel.py","            # (singular, though rounding let its factors be taken)","            # x")
one("polish raises",M+"panel.py","            # (singular, though rounding let its factors be taken)\n            break","            raise")
one("cov raises",M+"_truncation.py","            return np.nan\n        return value if","            raise\n        return value if")
one("cov high value",M+"_truncation.py","            return np.nan\n        return value if","            return 1e300\n        return value if")
one("old slope",M+"_two_way_proof.py","t * np.exp(-y) / -np.expm1(-y)","t / np.expm1(y)")
one("wrong slope",M+"_two_way_proof.py","t * np.exp(-y) / -np.expm1(-y)","t / -np.expm1(-y)")
