#!/usr/bin/env python3
"""
Download NCBI genome assemblies for selected accessions.

The script resolves the real GenBank FTP path through NCBI eutils and downloads:
  *_genomic.fna.gz

Optionally decompresses to .fna for later BLAST / QC steps.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from wgs_project_paths import DEFAULT_NCBI_ASSEMBLY_DIR


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_FTP_BASE = "https://ftp.ncbi.nlm.nih.gov/genomes/all/"
RETRY_ATTEMPTS = 8
RETRY_SLEEP_SECONDS = 15
RETRY_BACKOFF = 1.5
MAX_RETRY_SLEEP_SECONDS = 300
REQUEST_TIMEOUT_SECONDS = 120
DOWNLOAD_TIMEOUT_SECONDS = 300
ACCESSION_SLEEP_SECONDS = 0.34
EUTILS_EXTRA_PARAMS: dict[str, str] = {}


def read_accessions(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retry_sleep(label: str, attempt: int, error: Exception) -> None:
    if attempt == RETRY_ATTEMPTS:
        print(
            f"{label} failed on final attempt {attempt}/{RETRY_ATTEMPTS}: {error}.",
            flush=True,
        )
        return
    delay = min(
        MAX_RETRY_SLEEP_SECONDS,
        RETRY_SLEEP_SECONDS * (RETRY_BACKOFF ** (attempt - 1)),
    )
    print(
        f"{label} failed on attempt {attempt}/{RETRY_ATTEMPTS}: {error}. "
        f"Retrying in {delay:.1f}s...",
        flush=True,
    )
    time.sleep(delay)


def with_eutils_params(url: str) -> str:
    if not EUTILS_EXTRA_PARAMS:
        return url
    return f"{url}&{urllib.parse.urlencode(EUTILS_EXTRA_PARAMS)}"


def get_json(url: str) -> dict:
    req = urllib.request.Request(with_eutils_params(url), headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            retry_sleep("NCBI eutils request", attempt, exc)
    raise RuntimeError(f"NCBI eutils request failed after {RETRY_ATTEMPTS} attempts: {url}")


def get_text(url: str, label: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            retry_sleep(label, attempt, exc)
    raise RuntimeError(f"{label} failed after {RETRY_ATTEMPTS} attempts: {url}")


def resolve_ftp_path_via_listing(accession: str) -> tuple[str, str]:
    if not accession.startswith(("GCA_", "GCF_")):
        raise RuntimeError(f"Direct FTP lookup only supports GCA_/GCF_ accessions: {accession}")

    prefix, num_version = accession.split("_", 1)
    num_part = num_version.split(".")[0]
    parent_dir = f"{prefix}/{num_part[:3]}/{num_part[3:6]}/{num_part[6:9]}/"
    parent_url = f"{NCBI_FTP_BASE}{parent_dir}"
    listing = get_text(parent_url, "NCBI FTP directory listing")

    for line in listing.splitlines():
        if accession not in line or 'href="' not in line:
            continue
        match = re.search(r'href="([^"]+)"', line)
        if not match:
            continue
        target_dir = match.group(1).strip("/").rstrip("/")
        if accession in target_dir:
            return target_dir, f"{parent_url}{target_dir}"

    raise RuntimeError(f"No FTP directory found in listing for {accession}")


def resolve_ftp_path_via_eutils(accession: str) -> tuple[str, str]:
    term = urllib.parse.quote(f"{accession}[Assembly Accession]")
    esearch = get_json(f"{EUTILS}/esearch.fcgi?db=assembly&term={term}&retmode=json")
    ids = esearch["esearchresult"]["idlist"]
    if not ids:
        raise RuntimeError(f"No assembly UID found for {accession}")
    uid = ids[0]
    esummary = get_json(f"{EUTILS}/esummary.fcgi?db=assembly&id={uid}&retmode=json")
    rec = esummary["result"][uid]
    ftp = rec.get("ftppath_genbank") or rec.get("ftppath_refseq")
    if not ftp:
        raise RuntimeError(f"No FTP path in assembly summary for {accession}")
    return rec["assemblyname"], ftp.replace("ftp://", "https://")


def resolve_ftp_path(accession: str) -> tuple[str, str]:
    if accession.startswith(("GCA_", "GCF_")):
        try:
            return resolve_ftp_path_via_listing(accession)
        except Exception as exc:
            print(
                f"Direct FTP lookup failed for {accession}: {exc}. Falling back to NCBI eutils.",
                flush=True,
            )
    return resolve_ftp_path_via_eutils(accession)


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            if tmp_path.exists():
                tmp_path.unlink()
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_SECONDS) as resp, tmp_path.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
            if tmp_path.stat().st_size == 0:
                raise RuntimeError(f"Downloaded empty file from {url}")
            tmp_path.replace(path)
            return
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            retry_sleep("NCBI assembly download", attempt, exc)
    raise RuntimeError(f"Download failed after {RETRY_ATTEMPTS} attempts: {url}")


def gzip_is_readable(gz_path: Path) -> bool:
    try:
        with gzip.open(gz_path, "rb") as fh:
            while fh.read(1024 * 1024):
                pass
        return True
    except (EOFError, OSError, gzip.BadGzipFile):
        return False


def ensure_valid_gzip_download(url: str, gz_path: Path, fa_path: Path) -> None:
    """Keep retrying until the gzip exists and passes an end-to-end read."""
    if gz_path.exists() and gzip_is_readable(gz_path):
        return

    if gz_path.exists():
        print(f"Removing incomplete download: {gz_path.name}", flush=True)
        gz_path.unlink()
        if fa_path.exists():
            print(f"Removing FASTA paired with incomplete download: {fa_path.name}", flush=True)
            fa_path.unlink()

    last_error: Exception | None = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            print(f"Downloading {gz_path.name} (attempt {attempt}/{RETRY_ATTEMPTS})", flush=True)
            download(url, gz_path)
            if gzip_is_readable(gz_path):
                return
            last_error = RuntimeError(f"Downloaded gzip failed validation: {gz_path}")
            gz_path.unlink(missing_ok=True)
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_error = exc
            gz_path.unlink(missing_ok=True)
        retry_sleep("NCBI validated gzip download", attempt, last_error)

    raise RuntimeError(
        f"Could not obtain a valid gzip after {RETRY_ATTEMPTS} attempts: {gz_path}"
    ) from last_error


def decompress(gz_path: Path, fa_path: Path) -> None:
    tmp_path = fa_path.with_suffix(fa_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        with gzip.open(gz_path, "rb") as src, tmp_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Decompressed empty FASTA from {gz_path}")
        tmp_path.replace(fa_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def read_manifest_rows(path: Path, decompress_requested: bool) -> dict[str, dict[str, str]]:
    reusable: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("status") != "ok":
                continue
            gz_path = Path(row.get("gz_path", ""))
            if not gz_path.exists() or not gzip_is_readable(gz_path):
                continue
            if decompress_requested:
                fa_path = Path(row.get("fa_path", ""))
                if not fa_path.exists() or fa_path.stat().st_size == 0:
                    continue
            reusable[row["accession"]] = row
    return reusable


def read_previous_manifests(paths: list[Path], decompress_requested: bool) -> dict[str, dict[str, str]]:
    reusable: dict[str, dict[str, str]] = {}
    for path in paths:
        if not path.exists():
            continue
        reusable.update(read_manifest_rows(path, decompress_requested))
    return reusable


def main() -> None:
    global RETRY_ATTEMPTS
    global RETRY_SLEEP_SECONDS
    global RETRY_BACKOFF
    global MAX_RETRY_SLEEP_SECONDS
    global REQUEST_TIMEOUT_SECONDS
    global DOWNLOAD_TIMEOUT_SECONDS
    global ACCESSION_SLEEP_SECONDS
    global EUTILS_EXTRA_PARAMS

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accessions", required=True, help="Text file with one accession per line")
    parser.add_argument("--outdir", default=str(DEFAULT_NCBI_ASSEMBLY_DIR))
    parser.add_argument("--decompress", action="store_true")
    parser.add_argument("--retry-attempts", type=int, default=RETRY_ATTEMPTS)
    parser.add_argument("--retry-sleep", type=float, default=RETRY_SLEEP_SECONDS)
    parser.add_argument("--retry-backoff", type=float, default=RETRY_BACKOFF)
    parser.add_argument("--max-retry-sleep", type=float, default=MAX_RETRY_SLEEP_SECONDS)
    parser.add_argument("--request-timeout", type=float, default=REQUEST_TIMEOUT_SECONDS)
    parser.add_argument("--download-timeout", type=float, default=DOWNLOAD_TIMEOUT_SECONDS)
    parser.add_argument(
        "--sleep-between-accessions",
        type=float,
        default=ACCESSION_SLEEP_SECONDS,
        help="Pause between accessions to avoid hammering NCBI eutils. Default: 0.34s.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("NCBI_API_KEY", ""),
        help="Optional NCBI API key for higher eutils rate limits. Defaults to $NCBI_API_KEY.",
    )
    parser.add_argument(
        "--email",
        default=os.environ.get("NCBI_EMAIL", ""),
        help="Optional contact email sent to NCBI eutils. Defaults to $NCBI_EMAIL.",
    )
    parser.add_argument("--tool", default="wgsproject_download_ncbi_assemblies")
    parser.add_argument(
        "--no-manifest-resume",
        action="store_true",
        help="Do not reuse successful rows from an existing download_manifest.tsv.",
    )
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Record failed accessions in the manifest and continue with the rest of the list.",
    )
    args = parser.parse_args()

    RETRY_ATTEMPTS = args.retry_attempts
    RETRY_SLEEP_SECONDS = args.retry_sleep
    RETRY_BACKOFF = args.retry_backoff
    MAX_RETRY_SLEEP_SECONDS = args.max_retry_sleep
    REQUEST_TIMEOUT_SECONDS = args.request_timeout
    DOWNLOAD_TIMEOUT_SECONDS = args.download_timeout
    ACCESSION_SLEEP_SECONDS = args.sleep_between_accessions
    EUTILS_EXTRA_PARAMS = {"tool": args.tool}
    if args.email:
        EUTILS_EXTRA_PARAMS["email"] = args.email
    if args.api_key:
        EUTILS_EXTRA_PARAMS["api_key"] = args.api_key

    outdir = Path(args.outdir)
    manifest_path = outdir / "download_manifest.tsv"
    previous_manifest_path = outdir / "download_manifest.previous.tsv"
    outdir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "accession",
        "assembly_name",
        "url",
        "gz_path",
        "gz_bytes",
        "fa_path",
        "fa_bytes",
        "status",
        "error",
    ]
    rows: list[dict[str, str]] = []
    accessions = read_accessions(Path(args.accessions))
    reusable_rows = (
        {}
        if args.no_manifest_resume
        else read_previous_manifests([previous_manifest_path, manifest_path], args.decompress)
    )
    if manifest_path.exists() and not args.no_manifest_resume:
        shutil.copy2(manifest_path, previous_manifest_path)

    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for index, accession in enumerate(accessions, start=1):
            row = {key: "" for key in fieldnames}
            row["accession"] = accession

            if accession in reusable_rows:
                row.update({key: reusable_rows[accession].get(key, "") for key in fieldnames})
                rows.append(row)
                writer.writerow(row)
                fh.flush()
                print(f"[{index}/{len(accessions)}] Reusing existing OK {accession}", flush=True)
                continue

            print(f"[{index}/{len(accessions)}] Resolving {accession}", flush=True)
            try:
                assembly_name, ftp = resolve_ftp_path(accession)
                base = ftp.rsplit("/", 1)[-1]
                url = f"{ftp}/{base}_genomic.fna.gz"
                gz_path = outdir / f"{base}_genomic.fna.gz"
                fa_path = outdir / f"{base}_genomic.fna"

                row["assembly_name"] = assembly_name
                row["url"] = url
                row["gz_path"] = str(gz_path)

                ensure_valid_gzip_download(url, gz_path, fa_path)

                row["gz_bytes"] = str(gz_path.stat().st_size)

                if args.decompress:
                    row["fa_path"] = str(fa_path)
                    if not fa_path.exists() or fa_path.stat().st_size == 0:
                        decompress(gz_path, fa_path)
                    row["fa_bytes"] = str(fa_path.stat().st_size)

                row["status"] = "ok"
                print(f"[{index}/{len(accessions)}] OK {accession}", flush=True)
            except Exception as exc:
                row["status"] = "failed"
                row["error"] = str(exc)
                print(f"[{index}/{len(accessions)}] FAILED {accession}: {exc}", flush=True)
                if not args.continue_on_failure:
                    rows.append(row)
                    writer.writerow(row)
                    fh.flush()
                    raise
            rows.append(row)
            writer.writerow(row)
            fh.flush()
            if ACCESSION_SLEEP_SECONDS > 0 and index < len(accessions):
                time.sleep(ACCESSION_SLEEP_SECONDS)

    ok = sum(1 for row in rows if row["status"] == "ok")
    failed = sum(1 for row in rows if row["status"] != "ok")
    print(f"Downloaded {ok}/{len(accessions)} NCBI assemblies")
    print(f"Failed/skipped: {failed}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
