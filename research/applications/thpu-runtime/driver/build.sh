#!/bin/sh
set -eu
cd "$(dirname "$0")"
# Requires the Xlib headers at build time. No dependency on a GL SDK.
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -fPIC -shared \
    ${CPPFLAGS:-} -Ivendor present.cpp vendor/isa.cpp -ldl -o libthpu_present.so
