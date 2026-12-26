cur=$1; shift
bash research/merge_rehearsal/fin.sh $cur
for n in "$@"; do bash research/merge_rehearsal/next.sh $n
if [ -n "$(git diff --name-only --diff-filter=U -z | xargs -0 grep -l '^<<<<<<<' 2>/dev/null | grep -v 'docs/Proof Record\|solution_tables')" ]; then echo "STOP at $n"; exit; fi
bash research/merge_rehearsal/fin.sh $n; done
