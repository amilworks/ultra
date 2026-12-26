"""The two calls an agent worker makes about the version that answers a run.

``resolve`` asks the control plane which version that is: the active one, or the
newest canary for the deterministic 10% of run ids. ``record_canary_observation``
reports a run that finished on the canary. A run never fails because of either:
an error is logged, and the answer is None.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote, urlencode

from ultra_deepagents.control_plane import ControlPlane, ControlPlaneError, Identity
from ultra_deepagents.settings import RuntimeSettings

logger = logging.getLogger(__name__)


class ServingWeightsResolver:
    def __init__(self, settings: RuntimeSettings) -> None:
        self._control = ControlPlane(
            settings.control_base_url, settings.control_worker_token, Identity()
        )
        self._timeout = settings.control_status_timeout_seconds

    def resolve(self, model_key: str, run_id: str) -> dict[str, Any] | None:
        """``{model_key, version_id, weights_uri, weights_sha256, is_canary, is_baked}``."""
        return self._call("GET", model_key, f"resolve?{urlencode({'run_id': run_id})}")

    def record_canary_observation(
        self, model_key: str, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        return self._call("POST", model_key, "canary-observations", payload)

    def _call(
        self, method: str, model_key: str, action: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        path = f"/v2/training/models/{quote(model_key, safe='')}/{action}"
        try:
            answer = self._control.request(method, path, payload, timeout=self._timeout)
        except ControlPlaneError as error:
            logger.warning("%s %s did not work: %s", method, path, error)
            return None
        return answer if isinstance(answer, dict) else None
