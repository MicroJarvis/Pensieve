#!/bin/bash
# Run serially on the GPU host. Only the probe is called on the malformed copies.
set -euo pipefail
root=$(pwd -P)
out="$root/artifacts/c16-01-r2"
[[ ! -L $out ]]
mkdir -p "$out"
p=$(mktemp -d "$out/probe.XXXXXXXX")
echo "$p"
data="$p/truck"
run="$p/run"
cp -R "$root/artifacts/c16-01/truck" "$data"
bash tools/c16-01/startup.sh "$p/ready" > "$p/startup.log" 2>&1
bash tools/c16-01/check.sh init "$run" "$data"
args=()
while IFS= read -r arg; do args+=("$arg"); done < "$run/rust.argv"
probe=("$p/ready/probe" "${args[@]:1}")
printf 'case\texpected\tactual\tstage\n' > "$p/results.tsv"
inspect() {
    local label=$1 want=$2 rc=0
    shift 2
    env -i HOME="$HOME" PATH=/usr/bin:/bin LC_ALL=C "$@" > "$p/$label.report" 2> "$p/$label.jsonl" || rc=$?
    printf '%s\t%s\t%s\tprobe\n' "$label" "$want" "$rc" >> "$p/results.tsv"
    [[ $rc == "$want" && ! -e $run/rust && ! -e $run/cpp ]]
    if [[ $label == missing-image ]]; then
        [[ ! -s $p/$label.report ]]
        head -3 "$p/$label.jsonl" | jq -es 'map(.event)==["SetupAdmitted","Started","Cancelled"]
            and .[2].after_steps==0' > /dev/null
        tail -1 "$p/$label.jsonl" | rg -q 'unexpected FT0 prepared digest'
    elif [[ $want == 1 ]]; then
        [[ ! -s $p/$label.report ]]
        jq -es 'length == 1 and (.[0].code | startswith("SP-")) and (.[0].message | length > 0)' \
            "$p/$label.jsonl" > /dev/null
    else
        jq -es 'map(.event)==["SetupAdmitted","Started","Cancelled"] and .[2].after_steps==0' \
            "$p/$label.jsonl" > /dev/null
        tail -n +3 "$p/$label.report" | cmp - "$run/frames.tsv"
    fi
}
mkdir "$data/masks"
inspect empty 0 "${probe[@]}"
for name in 000002.png 000001.png 000251.jpg.PNG 000249_mask.png; do
    path="$data/masks/$name"
    mkdir "$path"
    inspect "$name" 1 "${probe[@]}"
    # The loader may find the lowercase extension first on a case-insensitive volume.
    reported=$(jq -er 'select(.code=="SP-INP-003") | .context.path' "$p/$name.jsonl")
    [[ $reported -ef $path ]]
    mv "$path" "$p/$name"
done
mv "$data/masks" "$p/empty-masks"
mv "$data/images/000002.jpg" "$p/missing.jpg"
rc=0
bash tools/c16-01/check.sh check "$run" "$data" > "$p/missing-image.log" 2>&1 || rc=$?
[[ $rc == 2 ]]
rg -Fq 'file set' "$p/missing-image.log"
inspect missing-image 1 "${probe[@]}"
mv "$p/missing.jpg" "$data/images/000002.jpg"
mv "$data/images" "$p/images"
inspect missing-all 1 "${probe[@]}"
mv "$p/images" "$data/images"
mv "$run/config.json" "$p/config.json"
inspect missing-config 1 "${probe[@]}"
printf '{' > "$run/config.json"
inspect bad-config 1 "${probe[@]}"
mv "$run/config.json" "$p/bad-config"
mv "$p/config.json" "$run/config.json"
inspect bad-args 1 "${probe[@]}" --unknown
bash tools/c16-01/check.sh check "$run" "$data"
inspect retry 0 "${probe[@]}"
cmp "$p/empty.report" "$p/retry.report"
cmp "$p/empty.jsonl" "$p/retry.jsonl"
wc -l "$p/results.tsv"
