#!/bin/bash
# Run from the checkout root. Check only the frozen C16.01 pair.
set -euo pipefail
set -C
export LC_ALL=C
unset CDPATH
reject() {
    echo "REJECT before launch: $*" >&2
    exit 2
}

action=${1:?init or check}
run=${2:?absolute directory for the FT8 command files}
root=$(pwd -P)
source_root=$(git rev-parse --show-toplevel)
tools=$(cd -P "$(dirname "$0")" && pwd -P)
archive="$root/artifacts/c16-01"
truck=${3:-"$archive/truck"}
rust="$root/target/release/spirula"
cpp="$archive/release/spirula"
base=4ac93a3f289d3230dcde94f99ae922abbbc37a0d
frame_sha=67ab81e93bd0f5e9b78ef0f6175276b2d258b842a960fed7159c4369940ab4f6
[[ $action == init || $action == check ]] || reject action
[[ $# -le 3 && $run == /* && $truck == /* ]] || reject arguments
[[ $run$truck$HOME$root != *$'\n'* ]] || reject "multiline path"
[[ $(cd -P "$truck" && pwd -P) == "$truck" ]] || reject dataset
[[ $run != */ && $run != */. && $run != */.. && ! -L $run ]] || reject directory

# pwd -P alone can retain a case alias on APFS. Compare device/inode
# from the closest existing directory up to the volume root.
exclude_ancestor() {
    local ancestor=$1 path=$2
    while :; do
        [[ ! $path -ef $ancestor ]] || reject "output overlaps dataset"
        [[ $path != / ]] || break
        path=${path%/*}
        path=${path:-/}
    done
}
parent=$(dirname "$run")
while [[ ! -e $parent && ! -L $parent ]]; do
    parent=${parent%/*}
    parent=${parent:-/}
done
parent=$(cd -P "$parent" && pwd -P) || reject parent
exclude_ancestor "$truck" "$parent"
# init only creates a single new leaf under an existing physical path.
[[ ${parent%/}/${run##*/} == "$run" ]] || reject parent
if [[ -e $run ]]; then
    exclude_ancestor "$run" "$truck"
    [[ $action == check && -d $run ]] || reject directory
fi

# Every line is one argument or one environment entry. Never source or eval these files.
environment() {
    printf '%s\n' "HOME=$HOME" PATH=/usr/bin:/bin LC_ALL=C
}
rust_command() {
    printf '%s\n' "$rust" train --dataset "$truck" --config "$run/config.json" \
        --steps 30000 --seed 42 --eval-mode interval --eval-interval 8 --memory-budget-mib 4096
}
cpp_command() {
    printf '%s\n' "$cpp" train 3dgs --data "$truck" --num-iterations 30000 \
        --max-steps 30000 --steps-per-save 2000 --eval-mode interval --eval-interval 8 \
        --disable-viewer true --output-dir-prefix "$run" --output-dir-name cpp
}
outer_config() {
    jq -n --arg dir "$run" '{
        schema_version: 1, preset: "3dgs", quality: "medium", max_steps: 30000,
        steps_per_save: 2000, disable_viewer: true, output_dir_prefix: $dir,
        output_dir_name: "rust"
    }'
}
match_sha() {
    [[ -f $2 && ! -L $2 ]] || reject "$2"
    [[ $(/sbin/sha256 -q "$2") == "$1" ]] || reject "SHA $2"
}
check_run() {
    local name
    for name in environment.txt rust.argv cpp.argv config.json frames.tsv; do
        [[ -f $run/$name && ! -L $run/$name ]] || reject "$name"
    done
    for name in rust cpp; do
        [[ ! -e $run/$name && ! -L $run/$name ]] || reject "occupied $name"
    done
    environment | cmp -s - "$run/environment.txt" || reject environment
    rust_command | cmp -s - "$run/rust.argv" || reject "Rust argv"
    cpp_command | cmp -s - "$run/cpp.argv" || reject "C++ argv"
    outer_config | cmp -s - "$run/config.json" || reject config
    match_sha "$frame_sha" "$run/frames.tsv"
}
if [[ $action == check ]]; then
    check_run
else
    match_sha "$frame_sha" "$tools/frames.tsv"
fi

# Receipts and documentation may follow the measured build in Git.
inputs=(Cargo.toml Cargo.lock crates fixtures tools/xtask)
git -C "$source_root" diff --quiet "$base" -- "${inputs[@]}" || reject "Rust source"
git -C "$source_root" ls-files --others -- "${inputs[@]}" | cmp -s - /dev/null || reject "extra build input"
[[ $(git -C "$archive/cpp" rev-parse HEAD) == 9a24f09927944a795e7ba1bd8243a625bf419479 ]] || reject "C++ source"
git -C "$archive/cpp" status --porcelain | cmp -s - /dev/null || reject "dirty C++ source"

for exe in "$rust" "$cpp"; do
    [[ -x $exe && $(realpath "$exe") == "$exe" ]] || reject executable
done
match_sha 8fa1b2fcc67ac2fd09e69d61ed61e33312ef1be5b0d9533a92633da15d94b3cf "$rust"
match_sha 80b95e3c70d7482bb1fd9e373cccad6a96c28e22eed813c2c57412e990d469bc "$cpp"
match_sha ef74610b284558b5c1f5a06f7f67edcb9671afb929c1c14722e3d7bc41304147 \
    "$source_root/fixtures/oracle/seed-config-step-v1/quality/default.json"
match_sha 5992f35724777d9bde5bb64bad092a5d8625db7b5036f228b103b254803f63c8 "$tools/truck.sha256"

# Require the exact path set, including dot files. Reject links before reading bytes.
cd "$truck"
find . ! -type d ! -type f -print | cmp -s - /dev/null || reject "nonregular input"
# DatasetCommon.cpp and auxiliary_admit.rs probe existence, even for a
# directory. Use the filesystem's own name matching for all 251 JPEGs.
for tag in mask depth normal; do
    dir=${tag}s
    [[ -d $dir ]] || continue
    [[ -x $dir ]] || reject "inaccessible $dir"
    while read -r _ path; do
        [[ $path == images/* ]] || continue
        name=${path#images/}
        stem=${name%.jpg}
        for candidate in "$dir/$name".{png,PNG,jpg,JPG,jpeg,JPEG} \
                "$dir/$stem".{png,PNG,jpg,JPG,jpeg,JPEG} "$dir/${stem}_$tag.png"; do
            [[ ! -e $candidate ]] || reject "unexpected auxiliary object $candidate"
        done
    done < "$tools/truck.sha256"
done
# ColmapParser.cpp also tests these markers with exists() before training.
for marker in transforms.json sparse/0/{images.bin,images.txt,points3D.bin,points3D.txt,frames.bin}.orig; do
    [[ ! -e $marker ]] || reject "unexpected dataset marker $marker"
done
find . -type f -print | cut -c3- | sort | cmp -s - <(cut -c67- "$tools/truck.sha256") || reject "file set"
shasum -a 256 -c --strict --quiet "$tools/truck.sha256" || reject "Truck SHA"
if [[ $action == init ]]; then
    mkdir "$run" || reject directory
    environment > "$run/environment.txt" || reject environment
    rust_command > "$run/rust.argv" || reject "Rust argv"
    cpp_command > "$run/cpp.argv" || reject "C++ argv"
    outer_config > "$run/config.json" || reject config
    cp "$tools/frames.tsv" "$run/frames.tsv" || reject frames.tsv
    check_run
fi
echo "PASS ft0-truck-medium-quality-v1 255 files 219/32 $run"
