import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; f='surpyval/univariate/competing_risks/_alone.py'
M=[('entry ignored',"    if entry is not None and np.any(np.asarray(entry) > min(starts)):\n        return None\n    last","    last"),
('mixed axes allowed',"if len(scales) == 1 and None not in scales and last < first:","if last < first:"),
('running at tau allowed in 1',"None not in scales and last < first:","None not in scales and last <= first:"),
('second look allowed',"    if np.any(rows.low[failed] > max(starts)) or np.any(\n        rows.high[failed] != first\n    ):\n        return None","    pass"),
('running at another age',"    if np.any(rows.low[~failed] != first):\n        return None\n","")]
for n,a,b in M:
    d=S+'mut25'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'mst/surpyval',d+'/surpyval',ignore=shutil.ignore_patterns('__pycache__')); [shutil.copy(S+'mst/'+q,d) for q in('conftest.py','pyproject.toml')]
    s=open(d+'/'+f).read(); assert s.count(a)==1,n; open(d+'/'+f,'w').write(s.replace(a,b))
    r=subprocess.run([sys.executable,'-m','pytest','-q','-x','-p','no:cacheprovider','surpyval/tests/univariate/competing_risks/test_alone.py'],cwd=d,capture_output=True,text=True,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines(); print(n,'|',r[-1],[x[:130] for x in r if x.startswith('FAILED')],flush=True)
shutil.rmtree(d)
