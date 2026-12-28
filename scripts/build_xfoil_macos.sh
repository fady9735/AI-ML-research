#!/bin/sh
# Local build tested with Apple Silicon, GNU Fortran and XQuartz.
# Requires curl, tar, make, cc, gfortran and /opt/X11 (XQuartz) already installed.
set -eu
cd "$(dirname "$0")/.."
for tool in curl tar make cc gfortran; do
    command -v "$tool" >/dev/null || { echo "Missing prerequisite: $tool" >&2; exit 1; }
done
test -f /opt/X11/include/X11/Xlib.h || { echo 'Install XQuartz first: https://www.xquartz.org/' >&2; exit 1; }
mkdir -p .tools
if [ ! -d .tools/Xfoil ]; then
    curl -L --fail https://web.mit.edu/drela/Public/web/xfoil/xfoil6.996.tgz -o .tools/xfoil.tgz
    tar -xzf .tools/xfoil.tgz -C .tools
fi
flags='-O2 -fdefault-real-8 -std=legacy -fallow-argument-mismatch'
make -C .tools/Xfoil/plotlib gfortranDP FFLAGS="$flags"
make -C .tools/Xfoil/bin -f Makefile_gfortran xfoil FFLAGS="$flags" FFLOPT="$flags" \
    PLTLIB='-L/opt/X11/lib -lX11' INSTALLCMD=true
echo 'Built .tools/Xfoil/bin/xfoil. Set: export XFOIL_BIN="$PWD/.tools/Xfoil/bin/xfoil"'
