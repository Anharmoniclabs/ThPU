#!/usr/bin/env bash
# Retire only the exact integrated branch tips from the November 4 audit.
set -euo pipefail
case "${1:---dry-run}" in --dry-run|--apply) ;; *) echo "Usage: bash $0 [--dry-run|--apply]" >&2; exit 2;; esac
remote=https://github.com/Anharmoniclabs/ThPU.git
git fetch --no-tags "$remote" refs/heads/main
main=$(git rev-parse FETCH_HEAD)
heads=$(git ls-remote --heads "$remote")
leases=()
deletions=()
while read -r sha name; do
  ref="refs/heads/$name"
  actual=$(awk -v ref="$ref" '$2 == ref {print $1}' <<< "$heads")
  [[ -n "$actual" ]] || continue
  if [[ "$actual" != "$sha" ]] || ! git merge-base --is-ancestor "$sha" "$main"; then
    echo "Stopped: $name moved or is not reachable from fetched main." >&2
    exit 1
  fi
  printf 'Integrated: %s %s\n' "$sha" "$name"
  leases+=("--force-with-lease=$ref:$sha")
  deletions+=(":$ref")
done <<'BRANCHES'
a46a73f122a01835fb934b6bc23f462c916af127 codex/green-gram-graphics
d711612e618a9d85ebac8b00b8ea7be3bce1f0cc codex/neon-district-runtime
24f462716bf76c11d0f3e205710f48d09abccd16 codex/optiplex-codespace-no-models
ab041d3fae6984aca3cdcb4e1f449ccd10cb6d64 codex/optiplex-topology-gfx-findings-20261103
ec9b8554b02963179890baa825823f64d4fe8e8f codex/thpu-fabric180
b843cb324db8c1a8680a6f87a6687491d9fcdf60 feat/tgpu-native-rtl-jit-wasm
de9c829dd0209c657e963bc2c54c2d042a66cca5 feat/thpu-colab-cuda-journal
f3381698d91ec8fbe7edc334250cfc0cd0379151 feat/topogpu-codespaces-validation
6a2e92ce5063898919a33628f3eadc8d1190631d feat/warp-torus-green-gram
30c38c5862d075295221939ed9495281642eef30 test/topogpu-strict-lint-gate
BRANCHES
if [[ ${#deletions[@]} == 0 ]]; then
  echo "All recorded historical refs have already been retired."
elif [[ "${1:---dry-run}" == --apply ]]; then
  git push --atomic "${leases[@]}" "$remote" "${deletions[@]}"
else
  echo "Dry run finished. Use --apply to retire the displayed remote names."
fi
