# Rehearsal of the merge

This branch is a trial: the branches with proofs merged one after the other, to
find what conflicts and what merges cleanly and is still wrong. It is not to be
merged. The resolutions are in its merge commits (`git show --cc <commit>`); a
clone can fill `git rerere` from them with git's `contrib/rerere-train.sh`.

- `next.sh NAME`: merge a branch, and resolve what is always the same: the list
  of theorems that were read, and the table of proofs.
- `res.py`, `hunks.py`: take one side or both, and print the conflicts.
- `words.py`, `mig.py`: put an older branch's rows of `proof_record.toml` in the
  newer form. Without them its tables say "argued", and git says nothing.
- `dup.py`: a row whose keys or theorems came from two branches.
- `gen.sh`: the pages that `scripts/proof_record.py` makes, made again.
- `chk.sh`: markers left, flake8, black, isort, an import of every module.
- `fin.sh`, `go.sh`: all of these, and the commit.
