import sys,pytest
import surpyval.utils.frailty_proof as u, surpyval.recurrent._frailty_proof as p
p.runs_to_the_end=u.runs_to_the_end=lambda *a:False
sys.exit(pytest.main(["-q","-x" if 0 else "-q","--tb=no","-p","no:cacheprovider","surpyval/tests/recurrent/test_frailty_no_maximum.py","surpyval/tests/recurrent/test_frailty_record.py","surpyval/tests/recurrent/test_frailty_verified.py"]))
