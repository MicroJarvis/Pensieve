#!/bin/bash
# C16.01 prelaunch regressions. All mutations stay in a new, private mirror.
set -euo pipefail
export LC_ALL=C
root=$(pwd -P)
archive="$root/artifacts/c16-01"
out="$root/artifacts/c16-01-r2"
[[ ! -L $out ]]
mkdir -p "$out"
p=$(mktemp -d "$out/guards.XXXXXXXX")
echo "$p"
a="$p/artifacts/c16-01"
data="$a/truck"
run="$p/FT8 正例"
mkdir -p "$p/tools" "$p/target/release" "$a/release" "$p/logs" "$p/saved"
cp -R tools/c16-01 "$p/tools/"
cp -R "$archive/truck" "$data"
cp "$archive/release/spirula" "$a/release/"
cp target/release/spirula "$p/target/release/"
ln -s "$archive/cpp" "$a/cpp"
cd "$p"
find "$data" ! -type d \( ! -type f -o -links +1 \) -print | cmp -s - /dev/null
check=tools/c16-01/check.sh
startup=tools/c16-01/startup.sh
printf 'case\texpected\tactual\tstage\tmessage\n' > results.tsv
expect() {
    local label=$1 expected=$2 reason=$3 rc=0
    shift 3
    local log="$p/logs/$label.log"
    bash "$@" > "$log" 2>&1 || rc=$?
    printf '%s\t%s\t%s\tprelaunch\t%s\n' "$label" "$expected" "$rc" "$(tail -1 "$log")" >> results.tsv
    [[ $rc == "$expected" && ! -e $run/cpp && ! -e $run/rust ]]
    rg -Fq "$reason" "$log"
}

# Record the directory identities as well as every name and every file hash.
snapshot() (
    cd "$data"
    find . -type d -exec stat -f '%d:%i %N' {} + | sort > "$p/logs/$1.dirs"
    find . -print | sort > "$p/logs/$1.paths"
    find . -type f -print0 | xargs -0 shasum -a 256 | sed 's|  \./|  |' | sort -k2 > "$p/logs/$1.sha256"
    cmp "$p/logs/$1.sha256" "$root/tools/c16-01/truck.sha256"
)
expect initial 0 PASS "$check" init "$run"
snapshot before
overlap() {
    local label=$1 path=$2
    for entry in init startup; do
        if [[ $entry == init ]]; then
            expect "$label-init" 2 REJECT "$check" init "$path" "$data"
        else
            expect "$label-startup" 2 REJECT "$startup" "$path"
        fi
        snapshot "$label-$entry"
        cmp logs/before.dirs "logs/$label-$entry.dirs"
        cmp logs/before.paths "logs/$label-$entry.paths"
        expect "$label-$entry-retry" 0 PASS "$check" check "$run"
    done
}
ln -s "$data" alias
ln -s "$data/sparse/0" nested-alias
ln -s "$p/absent" dangling
overlap same "$data"
overlap ancestor "$a"
overlap lower "$data/trial"
overlap nested "$data/sparse/0/trial"
overlap missing-parent "$data/missing/trial"
overlap symlink "$p/alias/trial"
overlap symlink-nested "$p/nested-alias/trial"
overlap symlink-leaf "$p/alias"
overlap dangling-leaf "$p/dangling"
overlap dotdot "$data/images/../trial"
if [[ $a/TRUCK -ef $data ]]; then
    stat -f '%d:%i %N' "$data" "$a/TRUCK" > logs/case-identity.txt
    overlap case "$a/TRUCK/trial"
    overlap case-nested "$a/TrUcK/SpArSe/0/trial"
    overlap case-missing "$a/TRUCK/missing/deeper/trial"
fi
expect sibling 0 PASS "$check" init "$a/truck-output"

# Empty parents are harmless. Exact auxiliary candidates can be directories.
mkdir "$data/masks" "$data/depths" "$data/normals" "$data/masks/000252.png"
expect parents 0 PASS "$check" check "$run"
for name in masks/000002.png masks/000001.png masks/000251.jpg.PNG masks/000249_mask.png \
        masks/000009.jpeg masks/000008.jpg.JPG depths/000002_depth.png depths/000009.jpg.JPEG \
        normals/000002_normal.png normals/000249.JPG transforms.json sparse/0/images.bin.orig; do
    label=${name//\//-}
    mkdir "$data/$name"
    expect "$label" 2 unexpected "$check" check "$run"
    expect "$label-startup" 2 unexpected "$startup" "$p/blocked"
    [[ ! -e $p/blocked ]]
    mv "$data/$name" "saved/$label"
done
touch "$data/masks/000002.png"
expect mask-file 2 auxiliary "$check" check "$run"
mv "$data/masks/000002.png" saved/file
mkfifo "$data/masks/000002.png"
expect mask-fifo 2 nonregular "$check" check "$run"
mv "$data/masks/000002.png" saved/fifo
mv "$data"/{masks,depths,normals} saved/
touch "$data/masks"
expect mask-parent-file 2 'file set' "$check" check "$run"
mv "$data/masks" saved/parent-file
expect recovered 0 PASS "$check" init "$p/blocked"

# All hard links refer only to private copies. A matching regular file is valid.
for file in "$data/images/000002.jpg" "$run/config.json"; do
    label=${file##*/}
    mv "$file" "saved/$label"
    ln "saved/$label" "$file"
    stat -f '%d:%i %l %N' "saved/$label" "$file" >> logs/hardlinks.txt
    expect "$label-hard" 0 PASS "$check" check "$run"
    mv "$file" "saved/$label-hard"
    ln -s "$p/saved/$label" "$file"
    expect "$label-symbolic" 2 REJECT "$check" check "$run"
    mv "$file" "saved/$label-symbolic"
    cp "saved/$label" "$file"
done
for side in rust cpp; do
    ln -s "$p/absent" "$run/$side"
    expect "dangling-$side" 2 occupied "$check" check "$run"
    mv "$run/$side" "saved/dangling-$side"
done

# An existing RUN owns its snapshot. New runs must validate the generator too.
table=tools/c16-01/frames.tsv
mv "$table" saved/table
sed '1d' saved/table > "$table"
expect snapshot 0 PASS "$check" check "$run"
expect bad-table 2 SHA "$check" init "$p/new"
[[ ! -e $p/new ]]
mv "$table" saved/short
mv saved/table "$table"
expect new-table 0 PASS "$check" init "$p/new"
cp saved/short "$p/new/frames.tsv"
expect bad-snapshot 2 SHA "$check" check "$p/new"
cp "$table" "$p/new/frames.tsv"
expect restored-snapshot 0 PASS "$check" check "$p/new"

# A failed fifth write leaves only a diagnostic directory, never a valid RUN.
mkdir fault
ln -s /usr/bin/false fault/cp
PATH="$p/fault:$PATH" expect failed-copy 2 frames.tsv "$check" init "$p/partial"
[[ $(find partial -type f | wc -l) -eq 4 ]]
expect incomplete 2 frames.tsv "$check" check "$p/partial"
expect occupied 2 directory "$check" init "$p/partial"
expect fresh 0 PASS "$check" init "$p/fresh"
snapshot after
cmp logs/before.paths logs/after.paths
cmp logs/before.dirs logs/after.dirs
wc -l results.tsv
