import re; src=open("mut.py").read(); pre,post=src.split("env = dict"); exec(pre)
M=[m for m in M if m[0].split()[0] in("3","4","5","6","7","14")]
M.append(("1b a window that can be empty: half too low",W,"float(self.alone[go].sum())","1.5 * float(self.alone[go].sum())"))
env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS="1")
for name,f,a,b in [("0 as it is",W,"_EPS","_EPS")]+M:
    s=f.read_text(); assert name[0]=="0" or s.count(a)==1; f.write_text(s.replace(a,b))
    try:
        for c in (["probe2.py"],["probe.py","26122601"]):
            o=subprocess.run(["python",*c],env=env,capture_output=True,text=True); print(name,"|",o.stdout.strip() or o.stderr[-300:],flush=True)
        if name[:2]=="1b":
            o=subprocess.run(["python","-m","pytest","-q","-p","no:cacheprovider","surpyval/tests/univariate/nonparametric/test_window_ceiling.py"],cwd=R,env=env,capture_output=True,text=True).stdout; print(o.strip().splitlines()[-4:])
    finally: f.write_text(s)
