#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <install_prefix> [version]"
  echo "Example: $0 ~/software/BV-BRC 1.040"
  exit 1
fi

PREFIX="$1"
VERSION="${2:-1.040}"

case "$VERSION" in
  1.040)
    ASSET="singularity-cli-1.040.sif"
    URL="https://github.com/BV-BRC/BV-BRC-CLI/releases/download/1.040/${ASSET}"
    ;;
  *)
    echo "Unsupported version: $VERSION"
    echo "Only 1.040 is supported by this installer because newer BV-BRC releases do not publish a Linux runtime image."
    exit 2
    ;;
esac

if command -v apptainer >/dev/null 2>&1; then
  ENGINE="apptainer"
elif command -v singularity >/dev/null 2>&1; then
  ENGINE="singularity"
else
  echo "Neither apptainer nor singularity was found in PATH."
  echo "Install one of them first, then rerun this installer."
  exit 3
fi

mkdir -p "${PREFIX}/bin" "${PREFIX}/images"
SIF_PATH="${PREFIX}/images/${ASSET}"

if [[ ! -s "$SIF_PATH" ]]; then
  echo "Downloading ${ASSET}"
  curl -L --fail --retry 3 -o "$SIF_PATH" "$URL"
else
  echo "Using existing image: $SIF_PATH"
fi

WRAPPER="${PREFIX}/bin/bvbrc-run"
cat > "$WRAPPER" <<EOF
#!/usr/bin/env bash
set -euo pipefail

SIF_PATH="${SIF_PATH}"
if command -v apptainer >/dev/null 2>&1; then
  ENGINE="apptainer"
elif command -v singularity >/dev/null 2>&1; then
  ENGINE="singularity"
else
  echo "Neither apptainer nor singularity was found in PATH." >&2
  exit 3
fi

if [[ ! -s "\$SIF_PATH" ]]; then
  echo "Missing SIF image: \$SIF_PATH" >&2
  exit 4
fi

cmd="\$(basename "\$0")"
if [[ "\$cmd" == "bvbrc-run" ]]; then
  if [[ \$# -lt 1 ]]; then
    echo "Usage: bvbrc-run <command> [args...]" >&2
    exit 1
  fi
  cmd="\$1"
  shift
fi

exec "\$ENGINE" exec "\$SIF_PATH" "\$cmd" "\$@"
EOF
chmod +x "$WRAPPER"

for cmd in p3-genome-fasta p3-login p3-logout p3-ls p3-whoami; do
  ln -sf "bvbrc-run" "${PREFIX}/bin/${cmd}"
done

cat <<EOF
Install complete.

Image:
  $SIF_PATH

Wrapper commands:
  ${PREFIX}/bin/p3-genome-fasta
  ${PREFIX}/bin/p3-login
  ${PREFIX}/bin/p3-logout
  ${PREFIX}/bin/p3-ls
  ${PREFIX}/bin/p3-whoami

Activate for current shell:
  export PATH="${PREFIX}/bin:\$PATH"

Quick test:
  ${PREFIX}/bin/p3-whoami
  echo 83333.1 | ${PREFIX}/bin/p3-genome-fasta | head
EOF
