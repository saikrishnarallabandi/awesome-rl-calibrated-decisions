#!/bin/bash
# utils/run_local.sh LOGFILE CMD [ARGS...]
# Local stand-in for Kaldi's run.pl: runs CMD, appends its stdout and
# stderr to LOGFILE with timestamps, and exits with CMD's status.
set -uo pipefail

log=$1; shift
echo "[$(date '+%F %T')] \$ $*" >> "$log"
"$@" >> "$log" 2>&1
status=$?
echo "[$(date '+%F %T')] exit status: $status" >> "$log"
exit $status
