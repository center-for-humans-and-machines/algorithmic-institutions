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
# Files and folders are published readable by everyone and writable by the
# owner only (checked at the end); the path above the seed must also be
# reachable by the people who fetch (e.g. an ACL on the scratch folder).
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
# readable for everyone, writable by none but the owner: some libraries write
# their cache files mode 600 (FlashInfer's autotune configs, vLLM's modelinfos)
# and CUDA's nv_compute folder is 700, which a fetching user could not read.
# --safe-links skips links that point outside the tree (FlashInfer leaves one
# into the image; FlashInfer recreates it when it is missing).
rsync -rlt --safe-links --chmod=u+rwX,go+rX,go-w --exclude=.fetch.lock "$live/" "$dst.new.$$/"
[ -e "$dst" ] && mv "$dst" "$dst.old.$$"
mv "$dst.new.$$" "$dst"
rm -rf "$dst.old.$$"
unreadable=$(find "$dst" ! -perm -004 -print -quit)
if [ -n "$unreadable" ]; then
  echo "FATAL: the seed $dst has entries others cannot read, e.g.:" >&2
  echo "$unreadable" >&2
  exit 1
fi
echo "published $live as $dst: $(find "$dst" -type f | wc -l) files, $(du -sh "$dst" | cut -f1)"
