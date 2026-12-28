#!/bin/bash
# The regressions of a checkout beside those of 0.36, whose results are kept in
# regressions_036/ (they are not run again). From the root of the checkout to
# look at, with this file wherever it is:
#
#     bash PATH/two_versions_regressions.sh OUT        # PROCESSES=4 in the environment
#
# It fits the 3,900 cases (300 of each family), the 800 with a Gompertz
# baseline and asks 780 for their bounds, and writes what "compare" lists into
# OUT/fits.txt, OUT/gompertz.txt and OUT/answers.txt. A piece already there is
# not run again, so an interrupted run goes on where it was.
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=$(mkdir -p "$1" && cd "$1" && pwd)
export OMP_NUM_THREADS=1
script="$here/two_versions_regressions.py"
for kind in fits gompertz answers; do
    mkdir -p "$out/036" "$out/$kind"
    tar -C "$out/036" -xJf "$here/regressions_036/$kind.tar.xz"
    case $kind in
    fits) set -- "BASELINE=" "ASK=" ;;
    gompertz) set -- "BASELINE=Gompertz" "ASK=" ;;
    answers) set -- "BASELINE=" "ASK=1" ;;
    esac
    settings=()
    for each in "$@"; do
        [ -n "${each#*=}" ] && settings+=("$each")
    done
    # (the pieces of 0.36, by their names: FAMILY_FIRST and as many lines)
    for old in "$out/036/$kind"/*.jsonl; do
        name=$(basename "$old" .jsonl)
        first=${name##*_}
        [ -s "$out/$kind/$name.jsonl" ] && continue
        echo "${name%_*} $out/$kind/$name.part $first $((first + $(wc -l <"$old")))"
    done | xargs -r -P "${PROCESSES:-4}" -L 1 bash -c \
        "env ${settings[*]:-} python '$script' run \$0 \$1 \$2 \$3 && mv \$1 \${1%.part}.jsonl"
    env ${settings[*]:-} python "$script" compare "$out/$kind" \
        "$out/036/$kind" >"$out/$kind.txt"
done
