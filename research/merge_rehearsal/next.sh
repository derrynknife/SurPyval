n=$1; P=/tmp/claude-0/s/829236739211/scratchpad/v12/bin/python
echo "##### $n $(git rev-parse --short origin/claude/proof-$n)"
git merge --no-edit origin/claude/proof-$n 2>&1 | grep -E "CONFLICT|rror|Already"
U=$(git diff --name-only --diff-filter=U)
echo "$U" | grep -q theorems.py && python3 ../w/res.py surpyval/utils/theorems.py b
echo "$U" | grep -q proof_record.toml && python3 ../w/toml.py
echo "$U" | grep -q maximum_check.py && python3 ../w/mc.py
git diff --name-only --diff-filter=U | grep -v "docs/Proof Record\|solution_tables" | while read f; do c=$(grep -c "^<<<<<<<" "$f"); [ "$c" != 0 ] && echo "LEFT $f $c"; done
