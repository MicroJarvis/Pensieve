#!/bin/bash
# Shared by the CPU gate and its offline negative tests.
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }

verify_originals() {
    local r7=$1 lock=$2 root
    root=$(dirname "$r7")
    cmp "$lock" "$root/r7-originals.sha256" || return 1
    ( cd "$root" && shasum -a 256 -c "$lock" >/dev/null ) || return 1
    [[ $(sha "$r7/launch.json") == c1cf456d9566fb1da9e86ee2742281d5f4b008ff5c0d24b08cf40504912bdc22 &&
       $(sha "$r7/config.json") == 996091bfe29c1f87f23a99993841507e96b3f94bf34add384a6eaa481451cc5a &&
       $(sha "$r7/000240.jpg") == c8f2026d65d75ecf67418b4454455ebb227155be760c1cad0fb2c8d2aceb2792 ]] || return 1
}

resolve_dataset() {
    jq -er --slurpfile config "$1" '
        $config[0].data as $data |
        select(($data | startswith("/")) and .cpp[4] == $data and .rust[3] == $data and
               ((.cpp + .rust) | all(startswith("--seed") | not))) | $data' "$2"
}
