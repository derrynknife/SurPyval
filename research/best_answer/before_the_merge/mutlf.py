import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; U='surpyval/univariate/parametric/'
M=[('peak always kept',U+'_fit_inputs.py',"if not (at_a_peak or wanted):","if False:"),
('never keeps a peak',U+'_fit_inputs.py',"if not (at_a_peak or wanted):","if not wanted:"),
('no better member',U+'optimised_fit.py',"        if start is None:\n            return results\n        with ignoring","        if True:\n            return results\n        with ignoring"),
('never proven to have one',U+'optimised_fit.py',"        if not plain or estimates_only_active():\n            return False","        if True:\n            return False"),
('always says none',U+'optimised_fit.py',"    answer = read_data(dist, surv_data, offset, lfp, zi, fixed, hr)\n    if answer is None or answer.refusal is None or answer.level:\n        return False","    if False:\n        return False"),
('Beta4 has a ceiling',U+'fitters/no_ceiling.py',"return unbounded(rows.start, rows.end) is not None","return False"),
('step always unbeaten',U+'_edge_laws.py',"        return {int(k) for k in near} <= held","        return True"),
('no rise not refused',U+'_maximum_exists.py',"    if not rows.one_sided or chance_rises(\"log\", rows):\n        return Answer()\n    failed","    if True:\n        return Answer()\n    failed"),
('proof of a changed copy',"surpyval/utils/maximum_check.py",None,None)]
T=[['test_expo_weibull_maximum','test_generalized_gamma_censored','test_generalized_gamma_cut_off_limits'],['test_expo_weibull_maximum','test_generalized_gamma_censored'],['test_expo_weibull_maximum','test_generalized_gamma_censored'],['test_expo_weibull_maximum','test_generalized_gamma_censored','test_existence'],['test_maximum_exists_options','test_expo_weibull_maximum','test_generalized_gamma_censored'],['test_beta4_no_highest_point'],['test_shape_proof_hypotheses','test_maximum_exists_options','test_maximum_exists_edges'],['test_shape_proof_hypotheses','test_generalized_f_maximum','test_expo_weibull_maximum']]
for k,(n,f,a,b) in enumerate(M):
    if k%4!=int(sys.argv[1]) or a is None: continue
    d=S+f'mutl/{k}'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'lf4/surpyval',d+'/surpyval'); shutil.copy(S+'lf4/conftest.py',d); shutil.copy(S+'lf4/pyproject.toml',d)
    s=open(d+'/'+f).read(); assert s.count(a)==1,(n,s.count(a)); open(d+'/'+f,'w').write(s.replace(a,b))
    try: r=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider','-x',*[U.replace('surpyval/','surpyval/tests/',1)+t+'.py' for t in T[k]]],cwd=d,capture_output=True,text=True,timeout=250,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines()
    except subprocess.TimeoutExpired as e: print(n,'TIME',(e.stdout or b'')[-300:].decode(),flush=True); continue
    print(n,'|',r[-1],'|',[x[:130] for x in r if x.startswith('FAILED')][:3],flush=True)
