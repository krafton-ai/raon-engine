#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
py=${PYTHON:-python3}
bind=${NANOBIND_SOURCE:?Set NANOBIND_SOURCE to a nanobind source checkout}
mlx=$("$py" -c 'from pathlib import Path; import mlx.core; print(Path(mlx.core.__file__).parent)')
inc=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
sdk=$(xcrun --sdk macosx --show-sdk-path)
compiler=(xcrun --sdk macosx clang++ -isysroot "$sdk" -mmacosx-version-min=27.0)
args=(-std=c++20 -O3 -fPIC -fvisibility=hidden -DNB_DOMAIN=mlx -I"$inc" -I"$bind/include")
"${compiler[@]}" "${args[@]}" -I"$bind/ext/robin_map/include" -c "$bind/src/nb_combined.cpp" -o "$here/nanobind.o"
"${compiler[@]}" "${args[@]}" -I"$mlx/include" -I"$mlx/include/metal_cpp" -fobjc-arc -c "$here/projection.mm" -o "$here/native.o"
"${compiler[@]}" -bundle -undefined dynamic_lookup -framework Foundation -framework Metal \
    "$here/native.o" "$here/nanobind.o" -L"$mlx/lib" -lmlx -Wl,-rpath,"$mlx/lib" \
    -o "$here/../../adapters/_partitioned_head$suffix"
