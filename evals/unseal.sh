#!/usr/bin/env bash
# Download a backtest run's sealed results and open them.
#
#   evals/unseal.sh RUN_ID PRIVATE_KEY [OUT_DIR]
#
# RUN_ID is the Backtest run's id (gh run list -w backtest.yaml). PRIVATE_KEY is the private
# half of evals/backtest-key.pub.pem. The results land in OUT_DIR (default build/backtest-RUN_ID,
# which git ignores): the picks, the suite, gatecheck's report and log, the baseline and the
# forecasts CSV. They hold Metaculus's benchmark data, so they stay off the repo.
set -euo pipefail

run_id="${1:?usage: evals/unseal.sh RUN_ID PRIVATE_KEY [OUT_DIR]}"
key="${2:?usage: evals/unseal.sh RUN_ID PRIVATE_KEY [OUT_DIR]}"
out="${3:-build/backtest-$run_id}"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

gh run download "$run_id" -R "${SOOTH_REPO:-satchmakua/sooth}" -n backtest -D "$work"
openssl pkeyutl -decrypt -inkey "$key" \
  -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha256 \
  -in "$work/pass.enc" -out "$work/pass.txt"
openssl enc -d -aes-256-cbc -pbkdf2 -in "$work/results.tgz.enc" \
  -out "$work/results.tgz" -pass stdin < "$work/pass.txt"
mkdir -p "$out"
tar xzf "$work/results.tgz" -C "$out"
echo "opened -> $out/build"
