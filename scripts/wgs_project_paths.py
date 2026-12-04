#!/usr/bin/env python3
"""Shared paths for inputs, outputs and temporary files."""

from __future__ import annotations

import os
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]
SERVER_ROOT = Path(os.environ.get("WGS_ROOT") or REPO_DIR).expanduser().resolve()
DATA_DIR = SERVER_ROOT / "data"
OUTPUT_DIR = SERVER_ROOT / "output"
TMP_DIR = SERVER_ROOT / "tmp"

IPM_DATA_DIR = DATA_DIR / "ipm_minimal"
IPM_OUTPUT_DIR = OUTPUT_DIR / "ipm_minimal"

DEFAULT_SUPPLEMENT_XLSX = REPO_DIR / "paper" / "jcm.01805-22-s0002.xlsx"
DEFAULT_NCBI_ASSEMBLY_DIR = IPM_DATA_DIR / "assemblies" / "ncbi"
DEFAULT_BVBRC_ASSEMBLY_DIR = IPM_DATA_DIR / "assemblies" / "bvbrc"
DEFAULT_ARG_BLAST_DIR = IPM_DATA_DIR / "blast"

DEFAULT_CARD_ROOT = DATA_DIR / "reference_sources" / "arg" / "card" / "2026-05-02"
DEFAULT_CARD_RAW_DIR = DEFAULT_CARD_ROOT / "raw"
DEFAULT_CARD_SOURCE_FASTA = DEFAULT_CARD_RAW_DIR / "nucleotide_fasta_protein_homolog_model.fasta"
DEFAULT_CARD_ARO_INDEX = DEFAULT_CARD_RAW_DIR / "aro_index.tsv"

# ARG references are task-independent.  Keep the BLAST DB under the CARD source
# tree rather than under one species/drug task directory, so later tasks do not
# depend on an A. baumannii-specific path.
DEFAULT_ARG_REFERENCE_DIR = DEFAULT_CARD_ROOT / "arg_db"
DEFAULT_ARG_FASTA = DEFAULT_ARG_REFERENCE_DIR / "arg_reference.fa"
DEFAULT_ARG_MANIFEST = DEFAULT_ARG_REFERENCE_DIR / "arg_reference_manifest.tsv"
DEFAULT_ARG_DB_PREFIX = DEFAULT_ARG_REFERENCE_DIR / "arg_reference"
