#!/bin/bash
# Fetch the held-out COCO test2017 scenes used by the hidden test.
#
# Only needed to REGENERATE eval/test/hidden_test.npz with
# eval/test/build_hidden_test.py. The scored hidden test reads the committed
# eval/test/hidden_test.npz and never needs these images.
#
# Size: 384 JPEGs, about 60 MB. Idempotent (skips files already present).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p hidden_images
while read -r f; do
  [ -z "$f" ] && continue
  if [ ! -s "hidden_images/$f" ]; then
    curl -sf -m 60 -o "hidden_images/$f" "http://images.cocodataset.org/test2017/$f"
  fi
done < hidden_scenes.txt
echo "hidden images: $(ls hidden_images | wc -l)"
