"""Downloads Pneuma and ACORDAR 2.0 and lays them out under data/.

  data/
  +-- pneuma/benchmarks/
  |   +-- context/<short_name>/    questions and per-table datasheets
  |   +-- content/<collection>.jsonl
  +-- pneuma_corpus/<collection>/<table_id>/
  |   +-- data.csv, schema.json, context.jsonl
  +-- acordar/benchmarks/          all_queries.txt, question_queries.json,
  |                                qrels.txt
  +-- acordar_corpus/<dataset_id>/
      +-- metadata.json, data.nt

Usage:
    python -m agentic_dataset_search.benchmarks.download \
        --benchmark all --data-dir data

--benchmark is pneuma, acordar, or all.
"""

import argparse
from collections.abc import Sequence
import json
import logging
import pathlib
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile

import gdown

from agentic_dataset_search.benchmarks import data_loader
from agentic_dataset_search.benchmarks import extract_candidate_text

logger = logging.getLogger(__name__)

# Public Google Drive ids from Pneuma's repo:
#   data_src/tables/README.md
#   data_src/benchmarks/content/README.md
#   data_src/benchmarks/downloader.py
PNEUMA_GDRIVE_TABLE_IDS: dict[data_loader.PneumaCollection, str] = {
    "public_bi": "1_J532XG7jDBmH4pQ30OHYP8rxBvJtSeE",
    "chicago_10K": "1jNd1b8JIL1MLOTQlzMe3T7TIylqAPQ86",
    "chembl_10K": "1OKRfd8LMpJJFTF2LX_tlNmWzKG25DXDC",
    "fetaqa": "1cBREalsBSnnrTg0nWr62ohLXMwC5ffpX",
    "adventure_works": "1n7RjFpxsyBlCrXTl0Z9JMMm96q7GJvlc",
}
PNEUMA_CONTEXT_BENCHMARK_FOLDER = "1Cg69BWaD2vjLsvzNvOUAhqUMN4DFF6hy"
PNEUMA_CONTENT_BENCHMARK_IDS: dict[data_loader.PneumaCollection, str] = {
    "chicago_10K": "17uvtP62eKUU52RgsVdoa4zahx_2babbM",
    "public_bi": "1-_Mo6G4MCucS6rm5N0XW4I6pI_Hs8hL4",
    "chembl_10K": "1h-pJQjlY3vF8gX_899W_BXmsKxWv5Pmf",
    "fetaqa": "1_N8asNRuJTt-n9OPGYEzCfBjm95tsvLW",
    "adventure_works": "1ao_QffXsyJggH2YTN-fl0Vo6yfHt0NIa",
}

ACORDAR_REPO = "https://github.com/nju-websoft/ACORDAR-2.git"
ACORDAR_ZENODO_URL = "https://zenodo.org/record/6683710/files/acordar-files.zip"
# The datasets.json fields copied into each candidate's metadata.json.
# ACORDAR omits a field it has no value for, so a missing one is written empty.
_ACORDAR_METADATA_KEYS = ("title", "description", "author", "tags")


def _download_file(url: str, dest: pathlib.Path) -> None:
    if dest.exists():
        logger.info("Already exists, skipping: %s", dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, dest)
    # Renamed when complete, so an interrupted download never passes for a
    # finished one.
    partial = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(dest)


def _download_gdrive(file_id: str, dest: pathlib.Path) -> None:
    if dest.exists():
        logger.info("Already exists, skipping: %s", dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)

    url = f"https://drive.google.com/uc?id={file_id}"
    logger.info("Downloading from Google Drive (id=%s) -> %s", file_id, dest)
    gdown.download(url, str(dest), quiet=False)
    if not dest.exists():
        raise FileNotFoundError(
            f"Google Drive download of {file_id} did not produce {dest}"
        )


def _clone_repo(repo_url: str, dest: pathlib.Path, depth: int) -> None:
    if dest.exists():
        logger.info("Repo already cloned at %s", dest)
        return
    logger.info("Cloning %s -> %s", repo_url, dest)
    subprocess.run(
        ["git", "clone", "--depth", str(depth), repo_url, str(dest)],
        check=True,
    )


def _extract_table_id(filename: str) -> str:
    """Returns the id in {caption}_SEP_{table_id}.csv, or the whole stem."""
    stem = pathlib.Path(filename).stem
    if "_SEP_" in stem:
        return stem.split("_SEP_")[-1]
    return stem


def _post_process_pneuma_tables(collection_dir: pathlib.Path) -> None:
    """Renames each extracted {caption}_SEP_{id} entry to {id}."""
    for item in list(collection_dir.iterdir()):
        if item.is_dir() or item.is_file():
            name = item.name
            if "_SEP_" in name:
                new_name = name.split("_SEP_")[-1]
                new_path = collection_dir / new_name
                if new_path.exists():
                    raise FileExistsError(
                        f"Cannot rename {item} to {new_path}, which already "
                        "exists"
                    )
                item.rename(new_path)


def _distribute_pneuma_contexts(
    data_dir: pathlib.Path, collections: Sequence[data_loader.PneumaCollection]
) -> None:
    """Writes each table's datasheet Q&A pairs to its context.jsonl."""
    corpus_base = data_dir / "pneuma_corpus"
    context_base = data_dir / "pneuma" / "benchmarks" / "context"

    for collection in collections:
        short_name = data_loader.PNEUMA_COLLECTION_SHORT_NAMES[collection]
        contexts_path = (
            context_base / short_name / f"contexts_{short_name}.jsonl"
        )
        if not contexts_path.exists():
            raise FileNotFoundError(
                f"No context documents for {collection} at {contexts_path}"
            )

        by_table: dict[str, list[dict[str, str]]] = {}
        with contexts_path.open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                by_table.setdefault(record["table"], []).append(
                    {
                        "question": record["context_question"],
                        "answer": record["context"],
                    }
                )

        candidates_dir = corpus_base / collection
        written = 0
        for table_id, qa_pairs in by_table.items():
            table_dir = candidates_dir / table_id
            if not table_dir.exists():
                raise FileNotFoundError(
                    f"Context documents for {table_id} have no candidate "
                    f"directory in {candidates_dir}"
                )
            out_path = table_dir / "context.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(qa) + "\n" for qa in qa_pairs)
            written += 1

        missing = [
            d.name
            for d in candidates_dir.iterdir()
            if d.is_dir() and not (d / "context.jsonl").exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} {collection} tables have no context "
                f"documents, e.g. {missing[:5]}"
            )

        logger.info(
            "Distributed %d context documents to %d tables in %s",
            sum(len(v) for v in by_table.values()),
            written,
            collection,
        )


def download_pneuma(
    data_dir: pathlib.Path,
    collections: Sequence[data_loader.PneumaCollection] | None,
) -> None:
    """Downloads Pneuma's queries and tables from the authors' Google Drive.

    collections is the ones to download, or None for all of them.
    """
    if collections is None:
        collections = data_loader.PNEUMA_COLLECTIONS

    # Context benchmarks: questions and per-table datasheets.
    context_dir = data_dir / "pneuma" / "benchmarks" / "context"
    context_dir.mkdir(parents=True, exist_ok=True)

    short = data_loader.PNEUMA_COLLECTION_SHORT_NAMES
    missing = [
        d
        for d in collections
        if not (context_dir / short[d] / f"contexts_{short[d]}.jsonl").exists()
    ]
    if missing:
        logger.info(
            "Downloading context benchmarks for %s from Google Drive...",
            ", ".join(missing),
        )
        gdown.download_folder(
            "https://drive.google.com/drive/folders/"
            f"{PNEUMA_CONTEXT_BENCHMARK_FOLDER}",
            output=str(context_dir),
            quiet=False,
        )
    else:
        logger.info("Context benchmarks already exist: %s", context_dir)

    # Content benchmarks.
    content_dir = data_dir / "pneuma" / "benchmarks" / "content"
    content_dir.mkdir(parents=True, exist_ok=True)

    for key, gdrive_id in PNEUMA_CONTENT_BENCHMARK_IDS.items():
        if key not in collections:
            continue

        dest = content_dir / f"{key}.jsonl"
        if dest.exists():
            logger.info("Content benchmark already exists: %s", dest)
            continue

        logger.info("Downloading content benchmark for %s...", key)
        _download_gdrive(gdrive_id, dest)

    # Each collection's tables, built into its corpus.
    tables_dir = data_dir / "pneuma" / "tables_raw"
    tables_dir.mkdir(parents=True, exist_ok=True)
    corpus_base = data_dir / "pneuma_corpus"
    corpus_base.mkdir(parents=True, exist_ok=True)

    for collection in collections:
        candidates_dir = corpus_base / collection
        # Written once the corpus is fully built, so a crash midway is redone.
        built_marker = tables_dir / f".pneuma_{collection}.built"
        if built_marker.exists():
            logger.info("Corpus already built: %s", candidates_dir)
            continue

        tar_path = tables_dir / f"pneuma_{collection}.tar"
        extracted_dir = tables_dir / f"pneuma_{collection}"
        _download_gdrive(PNEUMA_GDRIVE_TABLE_IDS[collection], tar_path)
        shutil.rmtree(extracted_dir, ignore_errors=True)
        shutil.rmtree(candidates_dir, ignore_errors=True)
        logger.info("Extracting %s...", tar_path.name)
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(path=tables_dir)
        if not extracted_dir.exists():
            raise FileNotFoundError(
                f"Extracting {tar_path.name} did not produce {extracted_dir}"
            )
        _post_process_pneuma_tables(extracted_dir)

        csv_files = list(extracted_dir.glob("**/*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No tables found in {extracted_dir}")
        logger.info(
            "Moving %d tables from %s into the corpus",
            len(csv_files),
            collection,
        )

        for csv_path in csv_files:
            table_dir = candidates_dir / _extract_table_id(csv_path.name)
            if table_dir.exists():
                raise ValueError(
                    f"Two tables in {extracted_dir} map to the ID "
                    f"{table_dir.name}"
                )
            table_dir.mkdir(parents=True)
            csv_path.replace(table_dir / extract_candidate_text.TABLE_FILE)
            # So the agent can search column names apart from cell values.
            columns = extract_candidate_text.read_csv_header(
                table_dir / extract_candidate_text.TABLE_FILE
            )
            (table_dir / "schema.json").write_text(
                json.dumps({"columns": columns}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        shutil.rmtree(extracted_dir)
        tar_path.unlink()
        built_marker.touch()

    _distribute_pneuma_contexts(data_dir, collections)

    logger.info(
        "Pneuma download complete. Corpus: %s", data_dir / "pneuma_corpus"
    )


def _move_acordar_rdf(data_dir: pathlib.Path) -> None:
    """Moves each extracted .nt file into its candidate directory as data.nt."""
    rdf_files_dir = data_dir / "acordar" / "rdf" / "acordar-files"
    candidates_dir = data_dir / "acordar_corpus"

    if not rdf_files_dir.exists():
        raise FileNotFoundError(
            f"No extracted RDF directory at {rdf_files_dir}"
        )

    moved = 0
    for nt_file in rdf_files_dir.iterdir():
        if not nt_file.name.endswith(".nt"):
            continue
        candidate_dir = candidates_dir / nt_file.stem
        if not candidate_dir.exists():
            raise FileNotFoundError(
                f"RDF file {nt_file.name} has no candidate directory in "
                f"{candidates_dir}"
            )
        nt_file.replace(candidate_dir / extract_candidate_text.RDF_FILE)
        moved += 1

    missing = [
        d.name
        for d in candidates_dir.iterdir()
        if d.is_dir() and not (d / extract_candidate_text.RDF_FILE).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} ACORDAR candidates have no RDF content, e.g. "
            f"{missing[:5]}"
        )

    logger.info("Moved %d RDF content files into the corpus", moved)


def download_acordar(data_dir: pathlib.Path) -> None:
    """Downloads ACORDAR 2.0's queries, metadata, and RDF content.

    GitHub repo  -> queries, qrels, datasets.json -> metadata.json
    Zenodo zip   -> one .nt file per dataset      -> data.nt
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = pathlib.Path(tmpdir) / "acordar2"
        _clone_repo(ACORDAR_REPO, repo_dir, depth=1)

        src_data = repo_dir / "Data"
        if not src_data.exists():
            raise FileNotFoundError(
                f"ACORDAR data directory not found at {src_data}"
            )

        benchmark_dir = data_dir / "acordar" / "benchmarks"
        benchmark_dir.mkdir(parents=True, exist_ok=True)

        for fname in ["all_queries.txt", "question_queries.json", "qrels.txt"]:
            src = src_data / fname
            if not src.exists():
                raise FileNotFoundError(
                    f"ACORDAR benchmark file not found: {src}"
                )
            src.copy(benchmark_dir / fname, preserve_metadata=True)
            logger.info("Copied %s", fname)

        datasets_json_src = src_data / "datasets.json"
        if not datasets_json_src.exists():
            raise FileNotFoundError(
                f"ACORDAR datasets.json not found at {datasets_json_src}"
            )

        candidates_dir = data_dir / "acordar_corpus"
        candidates_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Parsing datasets.json to create corpus directories...")
        with datasets_json_src.open(encoding="utf-8") as f:
            raw = json.loads(f.read(), strict=False)
        if not isinstance(raw["datasets"], list):
            raise TypeError(
                f"Unexpected datasets.json format in {datasets_json_src}"
            )

        seen: set[str] = set()
        for ds in raw["datasets"]:
            if "dataset_id" not in ds:
                raise ValueError(
                    f"ACORDAR dataset has no dataset_id: {str(ds)[:200]}"
                )
            ds_id = str(ds["dataset_id"])
            if ds_id in seen:
                raise ValueError(
                    f"Duplicate ACORDAR dataset ID {ds_id} in "
                    f"{datasets_json_src}"
                )
            seen.add(ds_id)
            ds_dir = candidates_dir / ds_id
            ds_dir.mkdir(exist_ok=True)

            metadata = {key: ds.get(key, "") for key in _ACORDAR_METADATA_KEYS}
            (ds_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2)
            )

        logger.info(
            "Created %d corpus directories from datasets.json", len(seen)
        )

    rdf_dir = data_dir / "acordar" / "rdf"
    rdf_zip = rdf_dir / "acordar-files.zip"
    if not rdf_zip.exists():
        rdf_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading ACORDAR RDF corpus from Zenodo (3.8 GB)...")
        _download_file(ACORDAR_ZENODO_URL, rdf_zip)
        logger.info("RDF corpus downloaded to %s", rdf_zip)

    rdf_extracted_marker = rdf_dir / ".extracted"
    if not rdf_extracted_marker.exists():
        logger.info("Extracting ACORDAR RDF zip (this may take a while)...")
        with zipfile.ZipFile(rdf_zip, "r") as zf:
            zf.extractall(path=rdf_dir)
        rdf_extracted_marker.touch()
        logger.info("RDF corpus extracted to %s", rdf_dir)
    else:
        logger.info("RDF already extracted at %s", rdf_dir)

    _move_acordar_rdf(data_dir)

    logger.info(
        "ACORDAR download complete. Corpus: %s", data_dir / "acordar_corpus"
    )


def main() -> None:
    """Downloads the benchmarks the command line chooses."""
    parser = argparse.ArgumentParser(
        description="Download benchmark data for agentic dataset search"
    )
    parser.add_argument(
        "--benchmark",
        choices=[*data_loader.BENCHMARKS, "all"],
        required=True,
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path("data"),
    )
    parser.add_argument(
        "--collections",
        nargs="*",
        choices=data_loader.PNEUMA_COLLECTIONS,
        default=None,
        help="For Pneuma: specific collections to download (default: all 5)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.benchmark in ("pneuma", "all"):
        download_pneuma(args.data_dir, collections=args.collections)
    if args.benchmark in ("acordar", "all"):
        download_acordar(args.data_dir)


if __name__ == "__main__":
    main()
