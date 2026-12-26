import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; U='surpyval/univariate/parametric/'
M=[('never keeps a peak',U+'_fit_inputs.py',"if not (at_a_peak or wanted):","if not wanted:"),
('no rise not refused',U+'_maximum_exists.py',"    if not rows.one_sided or chance_rises(\"log\", rows):\n        return Answer()\n    failed","    if True:\n        return Answer()\n    failed"),
('always says none','surpyval/utils/no_maximum.py','found, but = ("", "") if shown is None or shown() else _NOT_SHOWN','found, but = ("", "")')]
import re
T=[['test_existence','test_fit_maximum','test_generalized_gamma_maximum','test_not_proven'],['test_generalized_gamma_censored'],['test_expo_weibull_maximum','test_generalized_gamma_censored','test_shape_proof_hypotheses']]
for k,(n,f,a,b) in enumerate(M):
    if k%4!=int(sys.argv[1]) or a is None: continue
    d=S+f'mutl/{k}'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'lf4/surpyval',d+'/surpyval'); shutil.copy(S+'lf4/conftest.py',d); shutil.copy(S+'lf4/pyproject.toml',d)
    s=open(d+'/'+f).read(); assert s.count(a)==1,(n,s.count(a)); open(d+'/'+f,'w').write(s.replace(a,b))
    try: r=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider','-x',*[U.replace('surpyval/','surpyval/tests/',1)+t+'.py' for t in T[k]]],cwd=d,capture_output=True,text=True,timeout=250,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines()
    except subprocess.TimeoutExpired as e: print(n,'TIME',(e.stdout or b'')[-300:].decode(),flush=True); continue
    print(n,'|',r[-1],'|',[x[:130] for x in r if x.startswith('FAILED')][:3],flush=True)
