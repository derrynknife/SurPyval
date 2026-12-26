P=/tmp/claude-0/s/829236739211/scratchpad/v12/bin/python
python3 ../w/words.py; python3 ../w/mig.py; $P -m black -q surpyval/utils/theorems.py; bash ../w/gen.sh; bash ../w/chk.sh; git add -A; git commit -qm "Merge claude/proof-$1" && git log -1 --oneline
