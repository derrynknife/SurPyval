n=$1; P=python
echo "##### $n $(git rev-parse --short origin/claude/proof-$n)"
git merge --no-edit origin/claude/proof-$n 2>&1 | grep -E "CONFLICT|rror|Already"
U=$(git diff --name-only --diff-filter=U)
echo "$U" | grep -q theorems.py && git checkout --ours -- surpyval/utils/theorems.py && echo "theorems.py: the record's kept"
echo "$U" | grep -q proof_record.toml && python3 research/merge_rehearsal/toml.py
echo "$U" | grep -q maximum_check.py && python3 research/merge_rehearsal/mc.py
git diff --name-only --diff-filter=U | grep -v "docs/Proof Record\|solution_tables" | while read f; do c=$(grep -c "^<<<<<<<" "$f"); [ "$c" != 0 ] && echo "LEFT $f $c"; done
