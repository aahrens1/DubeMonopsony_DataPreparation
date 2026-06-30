# Replication runtime for DubeMonopsony_DataPreparation.
#
# Provides Python 3.9 and the exact scientific-Python stack that ml_pipeline.py
# needs. The pipeline *code* is deliberately NOT baked into the image: it is
# bind-mounted at run time (see README.md). The pipeline reads ../raw_data and
# writes sibling output folders (../group_data, ../cleaned_data, ...), so it must
# run from a `double_ml_code` directory inside the AEA replication package; keeping
# the code on the host makes those relative paths resolve against the real package.
FROM python:3.9.23-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    NLTK_DATA=/usr/share/nltk_data

# Install the pinned dependencies, then pre-fetch the only NLTK corpus the
# pipeline uses (stopwords) so no network access is required at run time.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
 && python -m nltk.downloader -d "${NLTK_DATA}" stopwords \
 && rm /tmp/requirements.txt

# Default working directory; the AEA package is bind-mounted at /work at run time.
WORKDIR /work/double_ml_code

CMD ["python", "ml_pipeline.py", "ipeirotis"]
