P=python
python3 research/merge_rehearsal/words.py; python3 research/merge_rehearsal/mig.py; $P -m black -q surpyval/utils/theorems.py; bash research/merge_rehearsal/gen.sh; bash research/merge_rehearsal/chk.sh; git add -A; git commit -qm "Merge claude/proof-$1" && git log -1 --oneline
