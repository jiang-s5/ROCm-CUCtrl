#!/usr/bin/env bash
# Sanitise a results tree before it leaves the machine: no hostnames, user paths, uid/pids.
#   scripts/sanitize_results.sh <results_dir>
set -euo pipefail
DIR="${1:?results dir}"
cd "$DIR"
rm -rf logs
HOST_S="$(hostname -s 2>/dev/null || true)"
HOST_F="$(hostname -f 2>/dev/null || true)"
find . -type f | while read -r f; do
  sed -i \
    -e 's#/home/[^ ]*#<path>#g' \
    -e 's#/run/user/[0-9][0-9]*#/run/user/<uid>#g' \
    -e "s#${HOST_S}#<node>#g" \
    -e "s#${HOST_F}#<node>#g" \
    -e 's#cuctrl/[0-9][0-9]*\.sock#cuctrl/<pid>.sock#g' \
    -e 's#pid=[0-9][0-9]*#pid=<pid>#g' \
    "$f"
done
echo "remaining sensitive strings (should be empty):"
grep -rIl -e '/home/' -e "${HOST_S}" -e "${HOST_F}" . || true
