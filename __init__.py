"""XingQiHanTu-Director - an original, plan-driven studio for MiniMax H3.

The pack drives the stock ComfyUI MiniMax H3 nodes; it does not bundle or
re-implement model weights.  See README_ZH.md / README.md and the illustrated
tutorials at docs/tutorials/zh/index.html and docs/tutorials/en/index.html.
"""

import logging

from .xq_h3.registry import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web/js"

_log = logging.getLogger("XingQi.H3")

try:
    from .xq_h3.routes import register_routes

    register_routes()
except Exception as exc:  # pragma: no cover
    _log.warning("XingQiHanTu-Director: upload route not registered: %s", exc)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
