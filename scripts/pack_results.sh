#!/usr/bin/env bash
# Packs the per-day raw files of each run into one archive per run, so that the repository
# stays small. GitHub refuses single files above 100 MB, hence one archive per run.
# Run once from the repository root, before committing:   bash scripts/pack_results.sh
#
# Each archive holds, for one run:
#   <run>/traces/...   the per-day insulin and glucose traces of an evaluation run
#   <run>/testing/...  the per-day files of the authors' validation at the end of training
# The per-worker logs are left out, as in .gitignore.
# The original folders are left untouched. The archives are rebuilt from scratch every time.
set -e
cd "$(dirname "$0")/.."
cd results
mkdir -p archives
rm -f archives/*.zip

find_files () {  # $1 = folder to look in
  find "$1" -type f \( -path "*/traces/*" -o -path "*/testing/*" \) ! -name "logs_worker_*"
}

# every run folder that holds per-day files (runs kept in old/ are named old/<run>)
runs=$(find_files . | sed 's|^\./||' | awk -F/ '{print ($1=="old" ? $1"/"$2 : $1)}' | sort -u)

for r in $runs; do
  name=$(echo "$r" | tr '/' '_')
  n=$(find_files "$r" | wc -l | tr -d ' ')
  find_files "$r" | zip -q -X "archives/$name.zip" -@
  printf '  %-45s %6s files  %6s\n' "$name.zip" "$n" "$(du -h "archives/$name.zip" | cut -f1)"
done

echo
echo "total: $(ls archives/*.zip | wc -l | tr -d ' ') archives, $(du -sh archives | cut -f1)"
echo "largest archive:"
du -h archives/*.zip | sort -rh | head -1
