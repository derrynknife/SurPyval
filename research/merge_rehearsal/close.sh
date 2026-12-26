bash ../w/gen.sh; python3 ../w/dup.py; bash ../w/chk.sh | grep -v "^docs/\|Skipped"; git add -A; git commit -q --no-edit; git log -1 --oneline
