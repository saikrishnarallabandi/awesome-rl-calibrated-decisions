#!/bin/bash
# utils/parse_options.sh -- option parser in the style of Kaldi's
# tools/parse_options.sh. Sourced (not executed) by run.sh.
#
# Parses leading arguments of the forms
#     --stage 3        --stop-stage=7        --help
# into shell variables of the same name (dashes become underscores).
# An option with no following value is set to "true". Parsing stops at
# the first non-option argument; anything left stays in $@.
#
# The variables must be given defaults BEFORE sourcing this file.

while [ $# -gt 0 ]; do
  case "$1" in
    --*=*)
      _opt=${1%%=*}; _val=${1#*=}
      _var=$(echo "${_opt#--}" | tr '-' '_')
      eval "$_var=\"$_val\""
      shift
      ;;
    --*)
      _var=$(echo "${1#--}" | tr '-' '_')
      if [ $# -ge 2 ] && [[ "$2" != --* ]]; then
        eval "$_var=\"$2\""
        shift 2
      else
        eval "$_var=true"
        shift
      fi
      ;;
    *)
      break
      ;;
  esac
done
unset _opt _val _var
