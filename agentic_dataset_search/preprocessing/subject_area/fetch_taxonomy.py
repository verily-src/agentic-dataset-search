"""Fetches the OpenAlex subfield taxonomy into openalex_taxonomy.json.

The subject area classifier reads this committed snapshot, so a new fetch
makes every stored subject area stale.

Usage:
    python -m agentic_dataset_search.preprocessing.subject_area.fetch_taxonomy
"""

import datetime
import json
import logging
import urllib.request

from agentic_dataset_search.preprocessing.subject_area import taxonomy

logger = logging.getLogger(__name__)

SUBFIELDS_URL = (
    "https://api.openalex.org/subfields?per-page=200"
    "&select=id,display_name,description,field,domain&page={page}"
)


def fetch_subfields() -> list[dict]:
    """Returns every subfield from the OpenAlex API, one page at a time."""
    results: list[dict] = []
    page = 1
    while True:
        with urllib.request.urlopen(
            SUBFIELDS_URL.format(page=page), timeout=120
        ) as response:
            body = json.load(response)
        results.extend(body["results"])
        if len(results) >= body["meta"]["count"]:
            return results
        page += 1


def build_taxonomy(subfields: list[dict]) -> dict:
    """Returns the snapshot: each subfield with its field and domain."""
    entries = [
        {
            "id": s["id"],
            "name": s["display_name"],
            "description": s["description"],
            "field": {
                "id": s["field"]["id"],
                "name": s["field"]["display_name"],
            },
            "domain": {
                "id": s["domain"]["id"],
                "name": s["domain"]["display_name"],
            },
        }
        for s in subfields
    ]
    entries.sort(key=lambda e: (e["field"]["id"], e["id"]))
    return {
        "source": "OpenAlex subfields",
        "retrieved": datetime.date.today().isoformat(),
        "subfields": entries,
    }


def main() -> None:
    """Fetches the taxonomy and writes taxonomy.TAXONOMY_PATH."""
    logging.basicConfig(level=logging.INFO)
    snapshot = build_taxonomy(fetch_subfields())
    taxonomy.TAXONOMY_PATH.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n"
    )
    n_fields = len({s["field"]["id"] for s in snapshot["subfields"]})
    logger.info(
        "Wrote %d subfields across %d fields to %s",
        len(snapshot["subfields"]),
        n_fields,
        taxonomy.TAXONOMY_PATH,
    )


if __name__ == "__main__":
    main()
