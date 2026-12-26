# generated pages: take ours, then rebuild from the toml
for f in $(git diff --name-only --diff-filter=U | grep -E "^docs/(Proof.Record.rst|solution_tables/)" | tr ' ' '?'); do git checkout --ours -- "$f"; done
git diff --name-only --diff-filter=U | grep -q "Proof Record.rst" && git checkout --ours -- "docs/Proof Record.rst"
PYTHONPATH=$PWD python scripts/proof_record.py 2>&1 | tail -15
