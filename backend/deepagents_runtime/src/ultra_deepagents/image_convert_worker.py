"""CLI entry for the bounded scientific derivative worker.

Run with::

    python -m ultra_deepagents.image_convert_worker
"""

from __future__ import annotations

import argparse
import functools

from ultra_deepagents.worker.process import run_worker


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ultra_deepagents.image_convert_worker",
        description="Run the image/scene derivative worker (pyramids, 3D scenes, and slice video).",
    )
    parser.add_argument(
        "--nats-url",
        default=None,
        help="NATS URL (default: env ULTRA_NATS_URL or ULTRA_CONTROL_NATS_URL).",
    )
    parser.add_argument(
        "--subject", default=None, help="Jobs subject (default: env or ultra.data_agent.jobs)."
    )
    parser.add_argument("--durable", default=None, help="Durable consumer name.")
    args = parser.parse_args()

    from ultra_deepagents.imaging.worker import run_worker_loop

    run_worker(
        functools.partial(
            run_worker_loop, nats_url=args.nats_url, subject=args.subject, durable=args.durable
        )
    )


if __name__ == "__main__":
    main()
