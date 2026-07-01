# Replication runtime for DubeMonopsony_DataPreparation.
#
# Provides Python 3.9 with the pinned scientific-Python stack (step 4) and R with
# the packages build_monopsony_datasets.R needs (step 5), so the whole pipeline runs
# in this one image. The code is deliberately NOT baked into the image: it is
# bind-mounted at run time (see README.md). Paths come from two env vars the scripts
# read -- REPL_DIR (read-only replication package: raw_data/, estimates/) and OUT_DIR
# (all generated files). A typical run mounts the code at /work, the package at
# /repl:ro, and an output dir at /out:
#   docker run --rm -v "$PWD":/work -v "$REPL":/repl:ro -v "$OUT":/out \
#     -e REPL_DIR=/repl -e OUT_DIR=/out dube-monopsony python build_ipeirotis.py
FROM python:3.9.23-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1

# Install the pinned Python dependencies.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt

# Install R (step 5) and the packages build_monopsony_datasets.R uses, plus stringr
# for the optional compare_with_reference.R helper. Debian trixie ships all of these
# as prebuilt binaries (r-cran-*), so no compilation is needed.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      r-base-core \
      r-cran-readstata13 \
      r-cran-readr \
      r-cran-dplyr \
      r-cran-stringr \
 && rm -rf /var/lib/apt/lists/*

# Default working directory; this repo folder is bind-mounted at /work at run time.
WORKDIR /work

# No single default command — run a step explicitly with the mounts/env from README.md,
# e.g. python build_ipeirotis.py (step 4) or Rscript
# build_monopsony_datasets.R (step 5).
CMD ["python", "-c", "print('Run a pipeline step explicitly, e.g. python build_ipeirotis.py (see README.md)')"]
