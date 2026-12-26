"""nemochonk-16g serve: clean openai-compatible server for v6.nc16 + tlwu + pure-npu prefill.

stdlib-only core (http.server + json). the real engine (engine.model_engine,
numpy) is imported lazily only by `python -m serve` when --mock is not passed.
zero gpu/npu touch at import time: never opens /dev/kfd, /dev/dri/*,
/dev/accel/*.

usage:
  python -m serve --nc16 models/x.nc16 --port 8000 --drafter tlwu --prefill-backend npu
  python -m serve --mock --port 8000          # cpu-only smoke server
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from .server import (  # noqa: E402
    MODEL_ID,
    SERVER_VERSION,
    ApiError,
    ExactPrefixCache,
    Nc16HttpServer,
    NemoChonkServer,
    SamplingParams,
    ServerConfig,
    create_server,
)
from .telemetry import (  # noqa: E402
    HARD_RSS_CAP_GIB,
    WARN_RSS_GIB,
    RssGuard,
    TelemetryCollector,
)

__version__ = SERVER_VERSION

__all__ = [
    "MODEL_ID",
    "SERVER_VERSION",
    "ApiError",
    "ExactPrefixCache",
    "Nc16HttpServer",
    "NemoChonkServer",
    "SamplingParams",
    "ServerConfig",
    "create_server",
    "HARD_RSS_CAP_GIB",
    "WARN_RSS_GIB",
    "RssGuard",
    "TelemetryCollector",
    "__version__",
]
