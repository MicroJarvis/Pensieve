#!/bin/bash
# Isolated CPU-only C16.01 fault injections. Keep every original outside the copy.
set -euo pipefail
export LC_ALL=C
root=$(pwd -P)
evidence="$root/artifacts/c16-01"
case_dir=$(mktemp -d "$evidence/cases.XXXXXXXX")
echo "$case_dir"
script="$root/tools/c16-01/check.sh"
run="$case_dir/source"
truck="$evidence/truck"
printf 'case\texpected\tactual\tstage\tmessage\n' > "$case_dir/results.tsv"
exercise() {
    local name=$1 want=$2 expected=$3 action=${4:-check}
    local log="$case_dir/$name.log" rc=0
    bash "$script" "$action" "$run" "$truck" > "$log" 2>&1 || rc=$?
    printf '%s\t%s\t%s\tprelaunch\t%s\n' "$name" "$want" "$rc" \
        "$(tail -1 "$log")" >> "$case_dir/results.tsv"
    [[ $rc == "$want" && ! -e $run/cpp && ! -e $run/rust ]]
    rg -Fq "$expected" "$log"
}
exercise original 0 PASS init
run="$case_dir/run"
truck="$case_dir/truck"
cp -R "$evidence/truck" "$truck"
exercise isolated 0 PASS init
cp -R "$run" "$case_dir/positive"
image="$truck/images/000001.jpg"
mv "$image" "$case_dir/first"
cp "$truck/images/000002.jpg" "$image"
exercise replace 2 "images/000001.jpg: FAILED"
mv "$image" "$case_dir/substitute"
exercise missing 2 'file set'
ln -s "$case_dir/first" "$image"
exercise symlink 2 'nonregular input'
mv "$image" "$case_dir/link"
mv "$case_dir/first" "$image"
exercise restored 0 PASS
touch "$truck/images/.extra"
exercise extra 2 'file set'
mv "$truck/images/.extra" "$case_dir/extra"
for name in images/000251.jpg sparse/0/{images.bin,cameras.bin,points3D.bin,project.ini}; do
    path="$truck/$name"
    old="$case_dir/original-${name##*/}"
    mv "$path" "$old"
    cp "$old" "$path"
    printf 'X' | dd of="$path" bs=1 count=1 conv=notrunc 2>/dev/null
    [[ $(stat -f %z "$path") == "$(stat -f %z "$old")" ]]
    exercise "mutate-${name##*/}" 2 "$name: FAILED"
    mv "$path" "$old.mutant"
    mv "$old" "$path"
done
frames="$run/frames.tsv"
ref="$case_dir/positive"
for change in '1d' '251d' '1s/000002/000001/' '1s/train/eval/' '1s/979/978/' '1s/546/547/'; do
    sed "$change" "$ref/frames.tsv" > "$frames"
    exercise "frame-$(echo "$change" | tr / -)" 2 'SHA'
done
for field in 2 3 4; do
    awk -v field="$field" 'BEGIN {OFS="\t"} NR==1 {$field++} {print}' "$ref/frames.tsv" > "$frames"
    exercise "frame-field-$field" 2 SHA
done
awk 'NR==1 {first=$0; next} NR==2 {print; print first; next} {print}' "$ref/frames.tsv" > "$frames"
exercise reordered 2 SHA
awk 'NR==1 {first=$0} NR==2 {$0=first} {print}' "$ref/frames.tsv" > "$frames"
exercise duplicate 2 SHA
awk '
    {line[NR]=$0}
    END {
        first=line[1]
        line[1]=line[220]
        line[220]=first
        sub(/^eval/, "train", line[1])
        sub(/^train/, "eval", line[220])
        for (i=1; i<=NR; i++) print line[i]
    }
' "$ref/frames.tsv" > "$frames"
exercise swapped-groups 2 SHA
cp "$ref/frames.tsv" "$frames"
for change in '30000 29999' '30000 30001' '2000 1999' '2000 2001' 'medium high' 'true false'; do
    read -r old new <<< "$change"
    sed "s/$old/$new/" "$ref/config.json" > "$run/config.json"
    exercise "config-$new" 2 config
done
jq '.quantization_level=0' "$ref/config.json" > "$run/config.json"
exercise config-q0 2 config
mv "$run/config.json" "$case_dir/q0"
exercise missing-config 2 config.json
cp "$ref/config.json" "$run/config.json"
for switch in SPIRULA_GPU_Q1_CHAIN SPIRULA_GPU_APPEARANCE_FORWARD SPIRULA_GPU_APPEARANCE_VJP \
        SPIRULA_GPU_FUSION SPIRULA_RESIDENT_LEVEL1 SPIRULA_GPU_STAGE_TIMING SS_DUMP_CAMERAS WGPU_BACKEND; do
    cp "$ref/environment.txt" "$run/environment.txt"
    echo "$switch=1" >> "$run/environment.txt"
    exercise "$switch" 2 environment
done
cp "$ref/environment.txt" "$run/environment.txt"
for side in rust cpp; do
    for change in '30000 29999' '30000 30001' '8 7' '8 9' 'train train-native-owner'; do
        read -r old new <<< "$change"
        sed "s/^$old$/$new/" "$ref/$side.argv" > "$run/$side.argv"
        exercise "$side-$new" 2 argv
    done
    sed '1s|/spirula$|/old/spirula|' "$ref/$side.argv" > "$run/$side.argv"
    exercise "$side-wrong-path" 2 argv
    cp "$ref/$side.argv" "$run/$side.argv"
done
for change in '42 41' '4096 4095' '4096 4097'; do
    read -r old new <<< "$change"
    sed "s/^$old$/$new/" "$ref/rust.argv" > "$run/rust.argv"
    exercise "rust-$new" 2 argv
done
cp "$ref/rust.argv" "$run/rust.argv"
mkdir "$run/rust"
exercise occupied 2 occupied
mv "$run/rust" "$case_dir/occupied"
exercise retry 0 PASS

# An isolated mirror of the launch layout. Only these executable copies are damaged.
mirror="$case_dir/mirror"
mkdir -p "$mirror/target/release" "$mirror/artifacts/c16-01/release"
ln -s "$evidence/cpp" "$mirror/artifacts/c16-01/cpp"
cp "$root/target/release/spirula" "$mirror/target/release/"
cp "$evidence/release/spirula" "$mirror/artifacts/c16-01/release/"
run="$case_dir/mirror-run"
cd "$mirror"
exercise binary-original 0 PASS init
for side in rust cpp; do
    path="$mirror/target/release/spirula"
    if [[ $side == cpp ]]; then path="$mirror/artifacts/c16-01/release/spirula"; fi
    mv "$path" "$path.intact"
    exercise "missing-$side" 2 executable
    cp "$path.intact" "$path"
    printf 'X' | dd of="$path" bs=1 count=1 conv=notrunc 2>/dev/null
    exercise "binary-$side" 2 "SHA $path"
    mv "$path" "$path.mutant"
    mv "$path.intact" "$path"
done
exercise binary-restored 0 PASS
cd "$root"
run="$case_dir/final"
truck="$evidence/truck"
exercise original-again 0 PASS init
wc -l "$case_dir/results.tsv"
