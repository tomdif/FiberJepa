#!/usr/bin/env bash
# Public LeWM HDF5 datasets. Needs about 350 GB of local space during extraction.
set -euo pipefail
task=$1
mkdir -p data/{dmc,ogbench}
case "$task" in
 pusht) repo=pusht; file=pusht_expert_train.h5.zst; out=pusht_expert_train.h5; hash=7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318 ;;
 tworoom) repo=tworooms; file=tworoom.tar.zst; out=tworoom.h5; hash=494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca ;;
 reacher) repo=reacher; file=reacher.tar.zst; out=dmc/reacher_random.h5; hash=4ff2385e49712caa89f21b8e0a246e2614b621d3f22cf2d1224d845e879a1cc2 ;;
 cube) repo=cube; file=cube_single_expert.tar.zst; out=ogbench/cube_single_expert.h5; hash=3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600 ;;
 *) exit 1 ;;
esac
cd data
if [ -e "$out" ]; then echo "Already exists $out"; exit 0; fi
date -u
curl -fsSL --retry 12 --retry-all-errors --connect-timeout 15 --speed-time 90 --speed-limit 2000 -C - -o "$file" -w 'Downloaded %{size_download} B at %{speed_download} B/s\n' "https://huggingface.co/datasets/quentinll/lewm-$repo/resolve/main/$file"
echo "$hash  $file" | shasum -a 256 -c -
if [ "$task" = pusht ]; then
 zstd -dc "$file" > "$out.partial"
else
 zstd -dc "$file" | tar -xOf - > "$out.partial"
fi
mv "$out.partial" "$out"
echo "Ready $out"
date -u
