"""The two calls an agent worker makes about the version that answers a run.

``resolve`` asks the control plane which version that is: the active one, or the
newest canary for the deterministic 10% of run ids. ``record_canary_observation``
reports a run that finished on the canary. A run never fails because of either:
an error is logged, and the answer is None.
"""

from __future__ import annotations

import json
import logging
from http.client import HTTPException
from typing import Any
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from ultra_deepagents.config import RuntimeSettings

logger = logging.getLogger(__name__)


class ServingWeightsResolver:
    def __init__(self, settings: RuntimeSettings) -> None:
        self._settings = settings

    def resolve(self, model_key: str, run_id: str) -> dict[str, Any] | None:
        """``{model_key, version_id, weights_uri, weights_sha256, is_canary, is_baked}``."""
        query = urllib_parse.urlencode({"run_id": run_id})
        return self._call("GET", model_key, f"resolve?{query}")

    def record_canary_observation(
        self, model_key: str, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        return self._call("POST", model_key, "canary-observations", payload)

    def _call(
        self, method: str, model_key: str, action: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        model = urllib_parse.quote(model_key, safe="")
        url = f"{self._settings.control_base_url.rstrip('/')}/v2/training/models/{model}/{action}"
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if token := self._settings.control_worker_token.strip():
            headers["X-Ultra-Worker-Token"] = token
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        try:
            request = urllib_request.Request(url, data=body, method=method, headers=headers)
            timeout = self._settings.control_status_timeout_seconds
            with urllib_request.urlopen(request, timeout=timeout) as response:
                answer = json.loads(response.read())
        except (OSError, ValueError, HTTPException):
            logger.warning("The control plane did not answer %s %s.", method, url, exc_info=True)
            return None
        return answer if isinstance(answer, dict) else None
