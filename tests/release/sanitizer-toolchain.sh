#!/usr/bin/env bash
set -euo pipefail

# Test jobs use the same instrumented R that built the shared library.
mkdir -p ~/.R
printf 'CXX17FLAGS = -O1 -g1 -fno-omit-frame-pointer\nLTO_OPT =\n' > ~/.R/Makevars
compiler=$(R CMD config CXX17)
printf '%s\n' "$compiler" | grep -- -fsanitize=address,undefined
r_home=$(R RHOME)

{
  cat /etc/os-release
  uname -m
  R --version
  sha256sum "$r_home/bin/exec/R" "$r_home/etc/Makeconf"
  if [[ -f "$r_home/lib/libR.so" ]]; then
    sha256sum "$r_home/lib/libR.so"
  fi
  printf '%s\n' "$compiler"
  sha256sum "$(command -v gcc)" "$(command -v g++)"
  ldd --version
} | sha256sum
