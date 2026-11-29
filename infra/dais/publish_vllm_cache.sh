#!/bin/bash
# Publish a warm vLLM start-up cache as a read-only seed for others
# (common.sh VLLM_CACHE_SEED, fetched by fetch_vllm_cache):
#
#   bash infra/dais/publish_vllm_cache.sh <live folder> [<seed root>]
#
# <live folder> is one image's and GPU type's folder of the owner's shared
# cache, e.g. /dais/fs/scratch/$USER/vllm-cache/vllm_vllm-openai_v0.34.0/sm100;
# <seed root> defaults to /dais/fs/scratch/$USER/vllm-cache-seed. The seed is
# a snapshot, never the live folder: not every library writes its cache files
# under a temporary name (FlashInfer's JIT build writes in place, under its
# lock), so a reader could copy a file a running job is writing. The snapshot
# is copied to <seed>/<tag>/sm<cap>.new.<pid>, then renamed into place; a
# reader sees the old or the new snapshot (or, between the two renames, none:
# its fetch then skips). Run it when no job is using the live folder.
# Files are published without write bits for group and others; the folders
# must be readable by the people who fetch (group read and execute on the
# path, e.g. an ACL on the scratch folder).
set -euo pipefail
live="${1:?live cache folder (<shared>/<tag>/sm<cap>)}"
seed="${2:-/dais/fs/scratch/$USER/vllm-cache-seed}"
live="${live%/}"
cap="$(basename "$live")" tag="$(basename "$(dirname "$live")")"
[[ "$cap" =~ ^sm[0-9]+$ ]] || { echo "FATAL: $live does not end in sm<capability>" >&2; exit 2; }
[ -d "$live" ] || { echo "FATAL: no folder $live" >&2; exit 2; }
umask 022
dst="$seed/$tag/$cap"
mkdir -p "$seed/$tag"
rsync -rlt --safe-links --chmod=go-w --exclude=.fetch.lock "$live/" "$dst.new.$$/"
[ -e "$dst" ] && mv "$dst" "$dst.old.$$"
mv "$dst.new.$$" "$dst"
rm -rf "$dst.old.$$"
echo "published $live as $dst: $(find "$dst" -type f | wc -l) files, $(du -sh "$dst" | cut -f1)"
