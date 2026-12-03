#!/bin/bash
# usage: hf_jobs/build_followups.sh <out.py>   Bundles the follow-up job of pre-registration 7: header + the shared helpers + kaggle/21_followups.py.
cd "$(dirname "$0")/.." && cat hf_jobs/header_follow.py kaggle/common.py kaggle/21_followups.py | sed 's#/kaggle/#/tmp/kg/#g' > "$1"
