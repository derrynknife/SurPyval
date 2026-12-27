"""Default fits of the regressions, every kind of row and window: the lines that wide.py makes, params to the last bit."""
import os,sys
os.environ.update(SEEDS="0",FAMS="Weibull,LogNormal,LogLogistic,Gompertz,Normal",FNS="PH,AFT,PO,AH,Distributional,cure,frailty"); sys.argv=["",sys.argv[1],sys.argv[2],"4"]
exec(open("../wide/nar.py").read())
