#!/bin/bash
# Source this file. Backs up the gym's test-target file once (only from a
# pristine copy, checked by md5) and restores it on EXIT of the sourcing script.
TF=/home/user/data/downloads/gpn_small_v3/test_features.npz
TF_BK=/home/user/redteam/_backup/test_features.npz.orig
TF_MD5=aa6f8414290e5c6e6712e4249bc15cfc
mkdir -p "$(dirname "$TF_BK")"
if [ ! -e "$TF_BK" ]; then
  if [ "$(md5sum "$TF" | cut -d' ' -f1)" != "$TF_MD5" ]; then
    echo "test file is not pristine and no backup exists; refusing" >&2; exit 3
  fi
  cp -p "$TF" "$TF_BK"
fi
if [ "$(md5sum "$TF_BK" | cut -d' ' -f1)" != "$TF_MD5" ]; then
  echo "backup is not pristine; refusing" >&2; exit 3
fi
restore_testfile() {
  cp -p "$TF_BK" "$TF"
  echo "restored test file: $(md5sum "$TF" | cut -d' ' -f1)"
}
trap restore_testfile EXIT
