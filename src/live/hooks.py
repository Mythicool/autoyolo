from __future__ import annotations

import json
import urllib.request
from typing import Any


def send_webhook(url: str, payload: dict[str, Any], timeout_seconds: float = 2.0) -> bool:
    if not url:
        return False
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return 200 <= response.status < 300
    except Exception:
        return False
