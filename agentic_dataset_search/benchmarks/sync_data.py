"""Syncs benchmark data with a shared GCS bucket.

An optional mirror for a team: one person builds data/ with
benchmarks.download and the rest pull an exact copy, avoiding the upstream
sources' rate limits and timeouts.

  upstream --benchmarks.download--> data/ <--sync_data--> gs://$BUCKET/data

AGENTIC_DATASET_SEARCH_GCS_BUCKET names the bucket.

Usage:
    python -m agentic_dataset_search.benchmarks.sync_data           # pull
    python -m agentic_dataset_search.benchmarks.sync_data --upload  # push
"""

import argparse
import logging
import os
import subprocess
import sys

import tenacity

logger = logging.getLogger(__name__)

SYNC_PATHS = [
    "pneuma_corpus/",
    "pneuma/benchmarks/",
    "acordar_corpus/",
    "acordar/benchmarks/",
]


# gcloud storage fails transiently on large parallel transfers. rsync is
# idempotent, so a retry only copies what is still missing.
@tenacity.retry(
    stop=tenacity.stop_after_attempt(3),
    wait=tenacity.wait_exponential(multiplier=5, max=30),
    before_sleep=tenacity.before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _run_gsutil(args: list[str]) -> None:
    cmd = ["gcloud", "storage", *args]
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _gcs_root() -> str:
    bucket = os.environ.get("AGENTIC_DATASET_SEARCH_GCS_BUCKET")
    if not bucket:
        sys.exit(
            "AGENTIC_DATASET_SEARCH_GCS_BUCKET is not set. "
            "Use benchmarks.download to fetch data from upstream."
        )
    return f"gs://{bucket}/data"


def download(data_dir: str) -> None:
    """Makes data_dir an exact mirror of the bucket, deleting local extras."""
    root = _gcs_root()
    failures = []
    for path in SYNC_PATHS:
        src = f"{root}/{path}"
        dst = f"{data_dir}/{path}"

        try:
            _run_gsutil(
                [
                    "rsync",
                    "-r",
                    "--delete-unmatched-destination-objects",
                    src,
                    dst,
                ]
            )
        except subprocess.CalledProcessError:
            failures.append(path)

    if failures:
        logger.error("Failed to sync after retries: %s", failures)
        sys.exit(1)
    logger.info("All data synced to %s", data_dir)


def upload(data_dir: str) -> None:
    """Makes the bucket an exact mirror of data_dir, deleting remote extras."""
    root = _gcs_root()
    failures = []
    for path in SYNC_PATHS:
        src = f"{data_dir}/{path}"
        dst = f"{root}/{path}"

        try:
            _run_gsutil(
                [
                    "rsync",
                    "-r",
                    "--delete-unmatched-destination-objects",
                    src,
                    dst,
                ]
            )
        except subprocess.CalledProcessError:
            failures.append(path)

    if failures:
        logger.error("Failed to sync after retries: %s", failures)
        sys.exit(1)
    logger.info("All data synced to %s", root)


def main() -> None:
    """Syncs in the direction the command line chooses."""
    parser = argparse.ArgumentParser(
        description="Sync benchmark data to/from GCS"
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload local data to GCS (default: download from GCS)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Local data directory (default: data)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.upload:
        upload(args.data_dir)
    else:
        download(args.data_dir)


if __name__ == "__main__":
    main()
