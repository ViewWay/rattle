#!/usr/bin/env bash
# CI splits bootstrap.sh at its existing stage boundaries. No proof is skipped
# beyond what upstream bootstrap.sh already does; the final byte comparison stays.
set -euo pipefail
phase=${1:?expected phase 1..5 or tests}
cd "$(dirname "$0")/../../rattle"
source bootstrap/steps.sh
export ANTT_CACHE_DIR=$PWD/build/stage1/antt-cache

case "$phase" in
  1)
    for stage in 1 2 3 4 5; do
      test ! -e "build/stage$stage" || { echo 'Stage 1 requires a fresh checkout' >&2; exit 1; }
    done
    mkdir -p build/stage{1..5}
    build_antt
    generate_sources
    bootstrap/mounts/generate.sh
    compile_with_antt build/stage1/bootstrap
    ;;
  2)
    test -x build/stage1/bootstrap
    compile_with_prover build/stage1/bootstrap build/stage2
    build_image
    link build/stage1/bootstrap build/stage2 rattle --image "$image"
    ;;
  3)
    test -x build/stage2/rattle
    optimize build/stage2/rattle build/stage3
    link build/stage2/rattle build/stage3 rattle --image "$image"
    ;;
  4|5)
    previous=$((phase - 1))
    test -x "build/stage$previous/rattle"
    optimize "build/stage$previous/rattle" "build/stage$phase" -O3 --profile compiler/cli/rattle/profile.txt
    link "build/stage$previous/rattle" "build/stage$phase" rattle --image "$image"
    if [[ $phase = 5 ]]; then
      diff --recursive --brief build/stage4 build/stage5
      install build/stage5/rattle build/rattle
    fi
    ;;
  tests)
    test -x build/rattle
    bazel test --jobs=2 --define checked=off --test_output=all \
      //compiler/resolve/tests:resolve_tests_run \
      //compiler/driver/tests:driver_tests_run \
      //compiler/backend/aarch64/inst:inst_tests_run \
      //compiler/backend/aarch64/abi:abi_run \
      //compiler/backend/aarch64/scalar:scalar_run \
      //compiler/backend/aarch64/sys:sys_run \
      //compiler/backend/aarch64/assembler:aarch64_assembler_tests_run \
      //compiler/backend/aarch64/runtime:runtime_run \
      //compiler/backend/aarch64/link:link_run \
      //compiler/backend/aarch64/baseline:aarch64_baseline_tests_run
    ;;
  *) echo "Unknown bootstrap phase: $phase" >&2; exit 2 ;;
esac
