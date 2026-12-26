# one.sh NAME SHA : merge a named head, resolve what is always the same
n=$1; h=$2; echo "##### $n $h"
git merge --no-edit -m "Merge claude/proof-$n ($h)" $h 2>&1 | grep -E "CONFLICT|rror|Already"
U=$(git diff --name-only --diff-filter=U)
echo "$U" | grep -q theorems.py && git diff -- surpyval/utils/theorems.py | head -60
echo "$U" | grep -q maximum_check.py && python3 ../w/mc.py
git diff --name-only --diff-filter=U | grep -v "docs/Proof Record\|solution_tables" | while read f; do c=$(grep -c "^<<<<<<<" "$f"); [ "$c" != 0 ] && echo "LEFT $f $c"; done
