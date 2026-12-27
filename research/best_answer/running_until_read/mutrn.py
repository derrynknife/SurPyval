import subprocess,os,re,glob
fs=[l for l in subprocess.run("grep -rlE 'rows_as_read import' surpyval --include=*.py | grep -v tests/",shell=True,capture_output=True,text=True).stdout.split()]
# only what the change touches: the names imported there
for f in sorted(fs):
    s=open(f).read()
    m=re.search(r"^from surpyval\.utils\.rows_as_read import (\([^)]*\)|[^\n]*)\n",s,re.M)
    if not m: print("?",f); continue
    names=re.findall(r"\w+",m.group(1)); add="import numpy as _np\n"
    if "known_to_have_failed" in names: add+="def known_to_have_failed(c,t=None): return _np.asarray(c)!=1\n"
    if "rows_as_read" in names: add+="def rows_as_read(x,c,t=None):\n    x=_np.asarray(x,float); a,b=(x[:,0],x[:,1]) if x.ndim==2 else (x,x)\n    return a,b,_np.asarray(c)\n"
    open(f,"w").write(s.replace(m.group(0),add))
    o=subprocess.run("python -m pytest -q -x -n 3 surpyval/tests/utils/test_rows_as_read.py -p no:cacheprovider",shell=True,capture_output=True,text=True,env={**os.environ,"PYTHONPATH":".","OMP_NUM_THREADS":"1"}).stdout.strip().splitlines()[-1]
    print("caught" if "failed" in o else "NOT caught",f,"|",o[:70],flush=True); open(f,"w").write(s)
