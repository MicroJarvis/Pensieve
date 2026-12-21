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
        select(($data | startswith("/")) and .cpp[3] == "--data" and .cpp[4] == $data and
               .rust[2] == "--dataset" and .rust[3] == $data and .rust[4] == "--config" and
               ((.cpp + .rust) | all(startswith("--seed") | not))) | $data' "$2"
}

# R7 stores a relative Truck inventory. Rebuild it from the actual loader
# directories, including any unexpected files, before mapping each entry.
truck_inventory() (
    cd "$1" || exit 1
    local unexpected
    unexpected=$(find . -type d -path ./logs -prune -o ! -type d ! -type f -print) || exit 1
    test -z "$unexpected" || exit 1
    find . -type d -path ./logs -prune -o -type f -print0 |
        LC_ALL=C sort -z | xargs -0 shasum -a 256 | sed 's@  \./@  @'
)

input_mapping() {
    local r7=$1 dataset rust_config inventory path
    dataset=$(resolve_dataset "$r7/config.json" "$r7/launch.json") || return 1
    rust_config=$(jq -er '.rust[5]' "$r7/launch.json") || return 1
    for path in "$dataset" "$rust_config" "$r7"/{config.json,launch.json,input-config.json,truck.sha256,000240.jpg}; do
        test "$(realpath "$path")" = "$path" || return 1
    done
    cmp "$rust_config" "$r7/input-config.json" || return 1
    inventory=$(truck_inventory "$dataset") || return 1
    cmp "$r7/truck.sha256" - <<< "$inventory" || return 1
    cmp "$dataset/images/000240.jpg" "$r7/000240.jpg" || return 1
    jq -Rne --arg root "$r7" --arg dataset "$dataset" --arg rust_config "$rust_config" \
        --arg truck_sha "$(sha "$r7/truck.sha256")" --arg config_sha "$(sha "$rust_config")" \
        --slurpfile config "$r7/config.json" --slurpfile launch "$r7/launch.json" '
        [inputs | split("  ") | {relative:.[1], physical:($dataset + "/" + .[1]), sha256:.[0]}] as $files |
        select(($files | length) == 255) |
        {r7_root:$root, dataset_realpath:$dataset,
         sources:{config_data:$config[0].data, cpp_argv4:$launch[0].cpp[4], rust_argv3:$launch[0].rust[3]},
         probe_inputs:{cpp:[$root + "/config.json", $dataset], rust:[$root + "/launch.json", $dataset]},
         rust_config:{r7:($root + "/input-config.json"), launch_argv5:$rust_config, sha256:$config_sha},
         truck:{manifest:($root + "/truck.sha256"), sha256:$truck_sha, files:$files}}' <<< "$inventory"
}
