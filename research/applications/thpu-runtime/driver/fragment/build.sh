#!/bin/sh
set -eu
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -fPIC -shared -O3 -Wall -Wextra \
   -I../vendor shader.cpp ../vendor/isa.cpp -ldl -l:libLLVM.so.20.1 \
   -o libthpu_fragment_llvm20.so
