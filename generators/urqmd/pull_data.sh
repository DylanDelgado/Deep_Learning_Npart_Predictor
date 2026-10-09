#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
data_dir="$script_dir/../../data/raw/urqmd"
source_dir="$data_dir/runs"
destination=${1:-"$data_dir/roots"}

if [[ -e "$destination" ]]; then
    echo "Refusing to overwrite existing destination: $destination" >&2
    exit 1
fi

mkdir -p "$destination"
found=0

while IFS= read -r -d '' source; do
    relative=${source#"$source_dir/"}
    run_name=${relative%%/*}
    file_name=${source##*/}
    cp "$source" "$destination/${run_name}_${file_name}"
    found=1
done < <(find "$source_dir" -mindepth 2 -maxdepth 2 -type f -name 'Event_*.root' -print0 2>/dev/null | sort -z)

if (( found == 0 )); then
    rmdir "$destination"
    echo 'No ROOT files found under runs/' >&2
    exit 1
fi

echo "Copied ROOT files to $destination/"
