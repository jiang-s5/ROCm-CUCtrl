#!/usr/bin/env bash
# Sanitise hostnames, user paths, UIDs and PIDs in a generated results tree.
#   scripts/sanitize_results.sh <results_dir>
set -euo pipefail
cd -- "${1:?results dir}"
rm -rf -- logs

redactions=(
    -e 's#/home/[^[:space:]"<>]+#<path>#g'
    -e 's#(cuctrl/|cuctrl-[0-9]+/)[0-9]+\.sock#\1<pid>.sock#g'
    -e 's#(/run/user/|/tmp/cuctrl-)[0-9]+#\1<uid>#g'
    -e 's#(^|[^[:alnum:]_])(pid[=[:blank:]]+)[0-9]+#\1\2<pid>#g'
    -e '/PID[[:blank:]]+DEV[[:blank:]]+MODE/s#(\|[[:blank:]]+)[0-9]+([[:blank:]]{2,})#\1<pid>\2#g'
    -e '/^[[:blank:]]*[0-9]+[[:blank:]]+([0-9]+[[:blank:]]+(recreate|pool)|\(stale)/s/^([[:blank:]]*)[0-9]+/\1<pid>/'
)

residual_patterns=(-e '/home/')
# Replace the full hostname before its short form and treat dots literally.
for form in -f -s; do
    host=$(hostname "$form" 2>/dev/null || true)
    [[ -n "$host" ]] || continue
    residual_patterns+=(-e "$host")
    escaped=$(printf '%s' "$host" | sed 's/[][\\.^$*+?(){}|#]/\\&/g')
    redactions+=(-e "s#${escaped}#<node>#g")
done
find . -type f -exec sed -E -i "${redactions[@]}" {} +

echo "Remaining sensitive strings (should be empty):"
status=0
grep -rIlF "${residual_patterns[@]}" . || status=$?
if ((status > 1)); then
    exit "$status"
fi
