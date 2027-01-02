"""Per-segment result cache.

Entries are keyed by a hash of everything that influences a segment's pixels
and audio (see ``WeaveEngine._key_for``), so edits anywhere upstream naturally
invalidate only the affected segment and everything chained after it.
"""

from __future__ import annotations

import os
import re

import torch

import folder_paths

CACHE_ROOT_NAME = "xingqi_h3_cache"


def _safe_tag(text: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text or "")).strip("._-")
    return tag[:48]


class SegmentCache:
    def __init__(self, cache_name: str, node_id: str):
        tag = _safe_tag(cache_name)
        node = _safe_tag(node_id) or "node"
        leaf = f"{tag}_{node}" if tag else f"node_{node}"
        self.dir = os.path.join(folder_paths.get_output_directory(), CACHE_ROOT_NAME, leaf)

    def _path(self, key: str) -> str:
        return os.path.join(self.dir, f"{key}.pt")

    def load(self, key: str):
        path = self._path(key)
        if not os.path.isfile(path):
            return None
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            images = blob["images"].to(torch.float32) / 255.0
            wav = blob["audio"].to(torch.float32)
            return {"images": images, "wav": wav, "sr": int(blob.get("sr", 32000))}
        except Exception:
            return None

    def save(self, key: str, images: torch.Tensor, wav: torch.Tensor, sr: int, meta: dict | None = None) -> str:
        os.makedirs(self.dir, exist_ok=True)
        path = self._path(key)
        tmp = path + ".tmp"
        blob = {
            "images": (images.detach().float().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8),
            "audio": wav.detach().float().cpu(),
            "sr": int(sr),
            "meta": meta or {},
        }
        torch.save(blob, tmp)
        os.replace(tmp, path)
        return path
