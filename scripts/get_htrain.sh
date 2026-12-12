#!/usr/bin/env bash
set -euo pipefail
mkdir -p data/hjepa
cd data/hjepa
while read -r hash file; do
 if [ ! -f "$file" ]; then
    curl -fsSL --retry 12 --retry-all-errors --connect-timeout 15 --speed-time 90 --speed-limit 2000 -C - -o "$file.partial" "https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/main/$file"
    echo "$hash  $file.partial" | shasum -a 256 -c -
    mv "$file.partial" "$file"
 else
    echo "$hash  $file" | shasum -a 256 -c -
 fi
done <<EOF
d1cf66088259164229df6db1cc04a795476b546db33d6772785414343867134c fourroom_tp35_d1.h5
48101b0a660a14cb49ab33210f54e6e0d1fc8692fbd47240fa457fad091df6fa fourroom_tp35_d1_val.h5
75f583348e76546136e6c9d5caf7319df5dc55fdd4aee07c25a5b525e3357419 visual_antmaze_medium_explore_stitch_train.h5
f51764ffbf431b946f10013d9e08d77badf70015e721295a0af4af43122824af visual_antmaze_medium_stitch_val.h5
EOF
