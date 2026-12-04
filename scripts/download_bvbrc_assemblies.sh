#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <bvbrc_genome_ids.txt> <outdir> [retry_attempts] [retry_sleep_seconds] [sleep_between_genomes_seconds] [max_consecutive_forbidden] [empty_retry_attempts]"
  exit 1
fi

IDS_FILE="$1"
OUTDIR="$2"
RETRY_ATTEMPTS="${3:-2}"
RETRY_SLEEP_SECONDS="${4:-30}"
SLEEP_BETWEEN_GENOMES_SECONDS="${5:-2}"
MAX_CONSECUTIVE_FORBIDDEN="${6:-3}"
EMPTY_RETRY_ATTEMPTS="${7:-1}"

BVBRC_DOWNLOAD_METHOD="${BVBRC_DOWNLOAD_METHOD:-ftp}"
BVBRC_FTP_BASE="${BVBRC_FTP_BASE:-ftps://ftp.bv-brc.org/genomes}"
BVBRC_DOWNLOAD_TIMEOUT="${BVBRC_DOWNLOAD_TIMEOUT:-600}"

if [[ "$BVBRC_DOWNLOAD_METHOD" == "ftp" ]]; then
  if command -v wget >/dev/null 2>&1; then
    BVBRC_FETCHER="wget"
  elif command -v curl >/dev/null 2>&1; then
    BVBRC_FETCHER="curl"
  else
    echo "Missing FTP downloader: install wget or curl, or set BVBRC_DOWNLOAD_METHOD=cli to use p3-genome-fasta." >&2
    exit 2
  fi
elif [[ "$BVBRC_DOWNLOAD_METHOD" == "cli" ]]; then
  if ! command -v p3-genome-fasta >/dev/null 2>&1; then
    echo "Missing BV-BRC CLI command: p3-genome-fasta" >&2
    echo "Install or activate the BV-BRC CLI first, or use BVBRC_DOWNLOAD_METHOD=ftp." >&2
    exit 2
  fi
  BVBRC_FETCHER="p3-genome-fasta"
else
  echo "Unsupported BVBRC_DOWNLOAD_METHOD=$BVBRC_DOWNLOAD_METHOD; use ftp or cli." >&2
  exit 2
fi

mkdir -p "$OUTDIR"
MANIFEST="$OUTDIR/download_manifest.tsv"
printf "genome_id\tfasta_path\tbytes\tstatus\n" > "$MANIFEST"

downloaded=0
reused=0
failed=0
consecutive_forbidden=0

classify_failure() {
  local stderr_path="$1"
  local tmp_path="$2"
  if [[ -s "$stderr_path" ]] && grep -Eiq '(^|[^0-9])403([^0-9]|$)|forbidden|nginx' "$stderr_path"; then
    echo "forbidden"
    return
  fi
  if [[ -s "$stderr_path" ]] && grep -Eiq 'not found|does not exist|no records|no data|not in database|invalid genome' "$stderr_path"; then
    echo "not_found"
    return
  fi
  if [[ -f "$tmp_path" && ! -s "$tmp_path" ]]; then
    echo "empty_no_sequence"
    return
  fi
  echo "failed_or_not_found"
}

download_one() {
  local genome_id="$1"
  local tmp_path="$2"
  local err_path="$3"
  local url="${BVBRC_FTP_BASE%/}/${genome_id}/${genome_id}.fna"

  case "$BVBRC_DOWNLOAD_METHOD:$BVBRC_FETCHER" in
    ftp:wget)
      wget -q --timeout="$BVBRC_DOWNLOAD_TIMEOUT" --tries=1 -O "$tmp_path" "$url" 2> "$err_path"
      ;;
    ftp:curl)
      curl -L --fail --silent --show-error --connect-timeout 60 --max-time "$BVBRC_DOWNLOAD_TIMEOUT" -o "$tmp_path" "$url" 2> "$err_path"
      ;;
    cli:p3-genome-fasta)
      p3-genome-fasta --contig "$genome_id" > "$tmp_path" 2> "$err_path"
      ;;
    *)
      echo "Internal downloader selection error: $BVBRC_DOWNLOAD_METHOD:$BVBRC_FETCHER" > "$err_path"
      return 2
      ;;
  esac
}

max_attempts_for_status() {
  local status="$1"
  case "$status" in
    empty_no_sequence|not_found)
      echo "$EMPTY_RETRY_ATTEMPTS"
      ;;
    *)
      echo "$RETRY_ATTEMPTS"
      ;;
  esac
}

while IFS= read -r genome_id; do
  [[ -z "$genome_id" ]] && continue
  fasta_path="$OUTDIR/${genome_id}.fna"
  tmp_path="${fasta_path}.tmp"
  err_path="${fasta_path}.stderr.tmp"
  if [[ -s "$fasta_path" ]]; then
    size=$(stat -c%s "$fasta_path")
    printf "%s\t%s\t%s\t%s\n" "$genome_id" "$fasta_path" "$size" "exists" >> "$MANIFEST"
    reused=$((reused + 1))
    consecutive_forbidden=0
    continue
  fi

  echo "Downloading $genome_id via $BVBRC_DOWNLOAD_METHOD"
  rm -f "$tmp_path" "$err_path"
  success=0
  last_status="failed_or_not_found"
  for attempt in $(seq 1 "$RETRY_ATTEMPTS"); do
    rm -f "$tmp_path" "$err_path"
    if download_one "$genome_id" "$tmp_path" "$err_path" && [[ -s "$tmp_path" ]]; then
      success=1
      break
    fi
    last_status=$(classify_failure "$err_path" "$tmp_path")
    if [[ "$last_status" == "forbidden" ]]; then
      consecutive_forbidden=$((consecutive_forbidden + 1))
      echo "BV-BRC returned 403/Forbidden for $genome_id on attempt $attempt/$RETRY_ATTEMPTS; consecutive_forbidden=$consecutive_forbidden/$MAX_CONSECUTIVE_FORBIDDEN" >&2
      if [[ "$consecutive_forbidden" -ge "$MAX_CONSECUTIVE_FORBIDDEN" ]]; then
        printf "%s\t%s\t%s\t%s\n" "$genome_id" "$fasta_path" "0" "$last_status" >> "$MANIFEST"
        echo "BV-BRC forbidden circuit breaker tripped after $consecutive_forbidden consecutive 403/Forbidden failures. Stop the BV-BRC queue instead of retrying all genome IDs." >&2
        rm -f "$tmp_path" "$err_path" "$fasta_path"
        exit 9
      fi
    else
      consecutive_forbidden=0
    fi
    max_attempts=$(max_attempts_for_status "$last_status")
    rm -f "$tmp_path"
    if [[ "$attempt" -lt "$max_attempts" ]]; then
      echo "BV-BRC download failed for $genome_id with status=$last_status on attempt $attempt/$max_attempts; retrying in ${RETRY_SLEEP_SECONDS}s" >&2
      sleep "$RETRY_SLEEP_SECONDS"
    else
      break
    fi
  done
  if [[ "$success" -ne 1 ]]; then
    echo "BV-BRC download failed with status=$last_status, skipping $genome_id" >&2
    rm -f "$tmp_path" "$err_path" "$fasta_path"
    printf "%s\t%s\t%s\t%s\n" "$genome_id" "$fasta_path" "0" "$last_status" >> "$MANIFEST"
    failed=$((failed + 1))
    continue
  fi
  mv "$tmp_path" "$fasta_path"
  rm -f "$err_path"
  size=$(stat -c%s "$fasta_path")
  printf "%s\t%s\t%s\t%s\n" "$genome_id" "$fasta_path" "$size" "ok" >> "$MANIFEST"
  downloaded=$((downloaded + 1))
  consecutive_forbidden=0
  if [[ "$SLEEP_BETWEEN_GENOMES_SECONDS" != "0" && "$SLEEP_BETWEEN_GENOMES_SECONDS" != "0.0" ]]; then
    sleep "$SLEEP_BETWEEN_GENOMES_SECONDS"
  fi
done < "$IDS_FILE"

echo "Manifest: $MANIFEST"
echo "BV-BRC downloaded: $downloaded"
echo "BV-BRC reused: $reused"
echo "BV-BRC failed_or_empty: $failed"
