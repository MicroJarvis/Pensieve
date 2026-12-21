#!/bin/bash
# Revalidate the saved CPU delivery and exercise rejection on private copies only.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source tools/ae0102/probe-identity.sh
build=${1:?absolute probe build}
result=${2:?completed CPU output}
work=${3:?new absolute test directory}
[[ $work = /* ]] || exit 2
mkdir "$work"
r7=/Users/tfjiang/Projects/ae0102-r7/originals/r7
lock=$PWD/tools/ae0102/r7-originals.sha256
gate=tools/ae0102/probe-interface.sh
reject() {
    local name=$1
    shift
    local status=0
    "$@" >"$work/$name.log" 2>&1 || status=$?
    if [[ $status == 0 ]]; then
        echo "unexpected acceptance: $name" >&2
        exit 1
    fi
    case "$name" in
        stale_output|wrong_root|wrong_dataset|forbidden_mode|extra_arg) test "$status" = 2 ;;
    esac
    test ! -e "$work/unexpected"
    if grep -Fq 'Running ' "$work/$name.log"; then exit 1; fi
    echo "rejected $name"
}

bash "$gate" "$build" "$r7" "$result" --verify
reject stale_output bash "$gate" "$build" "$r7" "$result"
reject wrong_root bash "$gate" "$build" "$r7/.." "$work/unexpected" --preflight
reject wrong_dataset bash "$gate" "$work/no-binaries" "$r7/config.json" "$r7/launch.json" "$r7/truck" "$work/unexpected"
reject forbidden_mode bash "$gate" "$build" "$r7" "$work/unexpected" --unsupported
reject extra_arg bash "$gate" "$build" "$r7" "$work/unexpected" --verify extra
for field in '.cpp[4]' '.rust[3]'; do
    jq "$field = \"/different\"" "$r7/launch.json" > "$work/launch.json"
    reject "$field" resolve_dataset "$r7/config.json" "$work/launch.json"
done
jq '.data = "/different"' "$r7/config.json" > "$work/config.json"
reject config_data resolve_dataset "$work/config.json" "$r7/launch.json"

copy=$work/originals
cp -R "$(dirname "$r7")" "$copy"
verify_originals "$copy/r7" "$lock"
for file in identity protocol recomputation-evidence; do
    target=$copy/base/$file.json
    echo ' ' >> "$target"
    reject "$file" verify_originals "$copy/r7" "$lock"
    cp "$r7/../base/$file.json" "$target"
done
sed '/base\/identity.json/d' "$lock" > "$copy/r7-originals.sha256"
reject missing_binding verify_originals "$copy/r7" "$lock"
cp "$lock" "$copy/r7-originals.sha256"
verify_originals "$copy/r7" "$lock"

# Exercise the mapping itself, independently of the outer lock rejection.
dataset=$(resolve_dataset "$r7/config.json" "$r7/launch.json")
cp -R "$dataset" "$work/truck"
jq --arg dataset "$work/truck" '.data = $dataset' "$r7/config.json" > "$copy/r7/config.json"
jq --arg dataset "$work/truck" '(.cpp[4], .rust[3]) = $dataset' "$r7/launch.json" > "$copy/r7/launch.json"
input_mapping "$copy/r7" > "$work/private-mapping.json"
echo ' ' >> "$copy/r7/input-config.json"
reject rust_config input_mapping "$copy/r7"
cp "$r7/input-config.json" "$copy/r7/input-config.json"
touch "$work/truck/images/extra.jpg"
reject extra_image input_mapping "$copy/r7"
mv "$work/truck/images/extra.jpg" "$work/extra.jpg"
mv "$work/truck/images/000001.jpg" "$work/first.jpg"
reject missing_image input_mapping "$copy/r7"
ln -s "$work/first.jpg" "$work/truck/images/000001.jpg"
reject symlink_image input_mapping "$copy/r7"
mv "$work/truck/images/000001.jpg" "$work/link.jpg"
cp "$work/first.jpg" "$work/truck/images/000001.jpg"
echo ' ' >> "$work/truck/sparse/0/project.ini"
reject changed_sparse input_mapping "$copy/r7"

cp -R "$result" "$work/delivery"
jq '.truck.files[0].physical = "/different"' "$result/input-mapping.json" > "$work/delivery/input-mapping.json"
reject modified_mapping bash "$gate" "$build" "$r7" "$work/delivery" --verify
cp "$result/input-mapping.json" "$work/delivery/input-mapping.json"
for side in cpp rust; do
    file=$side/$side-interface.json
    for field in dataset frame_path delivered seed draws frame_contract_check.frame_id frame_contract_check.frame_name frame_contract_check.frame_width frame_contract_check.frame_rgb_sha256; do
        jq "del(.$field)" "$result/$file" > "$work/delivery/$file"
        reject "$side-$field" bash "$gate" "$build" "$r7" "$work/delivery" --verify
    done
    cp "$result/$file" "$work/delivery/$file"
done
bash "$gate" "$build" "$r7" "$work/delivery" --verify
echo 'CPU rejection regression passed'
