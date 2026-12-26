import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; f='surpyval/univariate/competing_risks/_alone.py'
M=[('entry ignored',"    if entry is not None and np.any(np.asarray(entry) > min(starts)):\n        return None\n    last","    last"),
('early never',"            early = True\n","            pass\n"),
('early of any window',"            if name not in _SCALES or np.any(opens != opens[0]):","            if name not in _SCALES:"),
('early of any family',"            if name not in _SCALES or np.any(opens != opens[0]):","            if np.any(opens != opens[0]):"),
('never at a limit',"    return -neg_ll > most - 1e-5 * max(1.0, units.sum())","    return False"),
('windows that overlap',"    if np.any(windows[1:, 0] < windows[:-1, 1]):\n        return False\n","")]
for n,a,b in M:
    d=S+'mut25'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'mst/surpyval',d+'/surpyval',ignore=shutil.ignore_patterns('__pycache__')); [shutil.copy(S+'mst/'+q,d) for q in('conftest.py','pyproject.toml')]
    s=open(d+'/'+f).read(); assert s.count(a)==1,n; open(d+'/'+f,'w').write(s.replace(a,b))
    r=subprocess.run([sys.executable,'-m','pytest','-q','-x','-p','no:cacheprovider','surpyval/tests/univariate/competing_risks/test_alone.py'],cwd=d,capture_output=True,text=True,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines(); print(n,'|',r[-1],[x[:130] for x in r if x.startswith('FAILED')],flush=True)
shutil.rmtree(d)
