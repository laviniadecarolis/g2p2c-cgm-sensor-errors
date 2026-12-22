#!/usr/bin/env bash
# Extracts the raw per-day files that are stored as archives in this repository.
# Run once from the repository root before regenerating the tables and figures:
#   bash scripts/unpack_results.sh
set -e
cd "$(dirname "$0")/.."
cd results
for z in archives/*.zip; do
  unzip -q -o "$z"
done
echo "Done. The per-day files are now in results/<run>/traces/ and results/<run>/testing/."
