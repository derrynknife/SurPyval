import sys,os,subprocess,pathlib; sys.path.insert(0,"ci"); import report_failed_night as R
real=subprocess.run; os.environ["GITHUB_REPOSITORY"]="derrynknife/SurPyval"
def run(c,**k):
    if c[1]=="issue": print("WOULD",c[:6]); print(pathlib.Path(c[c.index("--body-file")+1]).read_text()); return subprocess.CompletedProcess(c,0)
    return real(c,**k)
R.subprocess.run=run
for r in sys.argv[1:]:
    print("#####",r); os.environ["RUN_TO_TELL_OF"]=r
    try: R.main()
    except SystemExit as e: print("exit",e.code)
