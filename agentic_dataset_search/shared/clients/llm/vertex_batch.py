"""Claude and Gemini requests through Vertex AI batch prediction, staged in GCS.

  requests --hash--> gs://$BUCKET/batches/<digest>/
                     +-- input.jsonl   one row per request
                     +-- job.json      the submitted job's name
                     +-- output/       the responses

  submit, or resume the job in job.json --> poll --> read output --> delete

- The folder outlives a crash, so a rerun resumes the job instead of paying
  again. It is deleted once read, so any later rerun submits a fresh job.
- A Gemini response cut off before it finished resumes in a further batch.
- claude.py and gemini.py write each publisher's rows and read its responses.
"""

from collections.abc import Hashable
import dataclasses
import hashlib
import json
import logging
import os
import time
from types import ModuleType

from google import genai
from google.cloud import storage
from google.genai import errors
from google.genai import types
import pydantic

from agentic_dataset_search.shared.clients import token_usage
from agentic_dataset_search.shared.clients.llm import claude
from agentic_dataset_search.shared.clients.llm import gemini
from agentic_dataset_search.shared.clients.llm import structured

logger = logging.getLogger(__name__)

_POLL_SECONDS = 60
_TERMINAL_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}
_GCS_PREFIX = "batches"
# Batches a request may take when its response keeps being cut off.
_MAX_HOPS = 4


def _publisher(model: str) -> ModuleType:
    if model.startswith("claude"):
        return claude
    if model.startswith("gemini"):
        return gemini
    raise ValueError(f"No Vertex publisher for model {model!r}")


def _bucket() -> storage.Bucket:
    name = os.environ.get("AGENTIC_DATASET_SEARCH_GCS_BUCKET")
    if not name:
        raise RuntimeError(
            "Set AGENTIC_DATASET_SEARCH_GCS_BUCKET: Vertex batch prediction "
            "stages its input and output in GCS."
        )
    return storage.Client().bucket(name)


def _rows(bucket: storage.Bucket, prefix: str) -> list[dict]:
    return [
        json.loads(line)
        for blob in bucket.list_blobs(prefix=f"{prefix}/output")
        if blob.name.endswith(".jsonl")
        for line in blob.download_as_text().splitlines()
    ]


def _name(job: types.BatchJob) -> str:
    if job.name is None:
        raise RuntimeError(f"Vertex batch has no name: {job}")
    return job.name


def _state(job: types.BatchJob) -> str:
    if job.state is None:
        raise RuntimeError(f"Vertex batch {job.name} has no state")
    return job.state.name


def _resumable_job(
    client: genai.Client, bucket: storage.Bucket, prefix: str
) -> types.BatchJob | None:
    saved = bucket.blob(f"{prefix}/job.json")
    if not saved.exists():
        return None
    try:
        job = client.batches.get(
            name=json.loads(saved.download_as_text())["job"]
        )
    except errors.ClientError as e:
        if e.code == 404:
            return None
        raise
    if _state(job) == "JOB_STATE_CANCELLING":
        return None
    logger.info("Resuming Vertex batch %s (%s)", job.name, _state(job))
    return job


def _clear(bucket: storage.Bucket, prefix: str) -> None:
    for blob in bucket.list_blobs(prefix=f"{prefix}/"):
        blob.delete()


def _submit(
    client: genai.Client,
    bucket: storage.Bucket,
    prefix: str,
    model: str,
    bodies: list[dict],
) -> types.BatchJob:
    publisher = _publisher(model)
    _clear(bucket, prefix)
    input_blob = bucket.blob(f"{prefix}/input.jsonl")
    input_blob.upload_from_string(
        "\n".join(
            json.dumps(publisher.row(f"r{i}", body))
            for i, body in enumerate(bodies)
        )
    )
    job = client.batches.create(
        model=f"publishers/{publisher.PUBLISHER}/models/{model}",
        src=f"gs://{bucket.name}/{input_blob.name}",
        config=types.CreateBatchJobConfig(
            dest=f"gs://{bucket.name}/{prefix}/output"
        ),
    )
    bucket.blob(f"{prefix}/job.json").upload_from_string(
        json.dumps({"job": job.name})
    )
    logger.info(
        "Vertex batch %s: %d requests to %s", job.name, len(bodies), model
    )
    return job


def complete[K: Hashable, T: pydantic.BaseModel](
    model: str, requests: dict[K, structured.Request[T]]
) -> dict[K, structured.Result[T]]:
    """Returns each request's result, once its batches end.

    - A cut-off response is resumed in a further batch, up to _MAX_HOPS
      batches in all, and its usage sums every batch's.
    - An unreadable response is logged and left out, like one with no
      result, so the rest of its batch is kept.
    """
    publisher = _publisher(model)
    bodies = {key: publisher.body(request) for key, request in requests.items()}
    results: dict[K, structured.Result[T]] = {}
    earlier: dict[K, token_usage.Usage] = {}
    for hop in range(1, _MAX_HOPS + 1):
        resumed = {}
        for key, response in _batch(model, publisher, bodies).items():
            try:
                result = publisher.result(model, requests[key], response)
            except structured.UnreadableResponseError as e:
                logger.warning(
                    "%s response to %s could not be read: %s. "
                    "Response: %.4000s",
                    model,
                    key,
                    e,
                    json.dumps(response),
                )
                continue
            usage = earlier.get(key, token_usage.Usage.empty()) + result.usage
            token = publisher.continuation(response)
            if token is not None and hop < _MAX_HOPS:
                resumed[key] = {**bodies[key], "continuationToken": token}
                earlier[key] = usage
            else:
                results[key] = dataclasses.replace(result, usage=usage)
        if not resumed:
            break
        logger.info(
            "Resuming %d of %d %s responses cut off before they finished",
            len(resumed),
            len(requests),
            model,
        )
        bodies = resumed
    return results


def _batch[K: Hashable](
    model: str, publisher: ModuleType, bodies: dict[K, dict]
) -> dict[K, dict]:
    """Runs one batch, resumed if already submitted.

    Returns:
        Each request's response. A request with none is left out.
    """
    keys = list(bodies)
    rows = [bodies[k] for k in keys]
    digest = hashlib.sha256(
        json.dumps([model, publisher.LOCATION, rows], sort_keys=True).encode()
    ).hexdigest()[:16]
    prefix = f"{_GCS_PREFIX}/{digest}"

    bucket = _bucket()
    client = genai.Client(
        vertexai=True,
        project=os.environ["VERTEX_PROJECT_ID"],
        location=publisher.LOCATION,
    )
    job = _resumable_job(client, bucket, prefix)
    if job is None:
        job = _submit(client, bucket, prefix, model, rows)
    while _state(job) not in _TERMINAL_STATES:
        time.sleep(_POLL_SECONDS)
        job = client.batches.get(name=_name(job))
    logger.info("Vertex batch %s ended in %s", job.name, _state(job))

    responses, errors_by_key = {}, {}
    for row in _rows(bucket, prefix):
        key = keys[int(publisher.row_id(row)[1:])]
        if row.get("response") and not row.get("status"):
            responses[key] = row["response"]
        else:
            errors_by_key[key] = row.get("status") or row.get("response")
    _clear(bucket, prefix)

    missing = [k for k in keys if k not in responses]
    if missing:
        logger.warning(
            "Vertex batch %s (%s): %d of %d requests got no result, "
            "e.g. %s: %s. Job error: %s",
            job.name,
            _state(job),
            len(missing),
            len(keys),
            missing[0],
            errors_by_key.get(missing[0], "no result row"),
            job.error,
        )
    return responses
