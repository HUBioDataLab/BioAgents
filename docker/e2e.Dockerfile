# Lightweight sandbox image for CI end-to-end tests (~200 MB, builds in ~15 s).
#
# Mirrors the container layout, REPL server and environment variables of
# docker/coder.Dockerfile without the ~14 GB Torch/Boltz/PyTDC/RDKit stack, so
# every PR can run the full Docker + live-server + Chromium E2E suite as a fast
# blocking gate. The full docker/coder.Dockerfile build runs whenever Docker,
# sandbox requirements or biokit change, plus on main and nightly schedules.
#
# Build from the repository root:
#   docker build -f docker/e2e.Dockerfile -t bioagents-sandbox:e2e .
ARG PYTHON_IMAGE=python:3.12.11-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app:/opt/biokit \
    HOME=/tmp/sandbox-home \
    XDG_CACHE_HOME=/tmp/sandbox-home/cache \
    MPLCONFIGDIR=/tmp/sandbox-home/matplotlib
WORKDIR /app

RUN mkdir -p /tmp/sandbox-home/cache /tmp/sandbox-home/matplotlib \
    && chmod -R 777 /tmp/sandbox-home \
    && pip install --no-cache-dir biopython==1.88 numpy==2.2.6

COPY biokit /opt/biokit/biokit
COPY bioagents/sandbox/repl/protocol.py bioagents/sandbox/repl/server.py /opt/repl/

RUN python -c "import sys; sys.path.insert(0, '/opt/repl'); import server" \
    && python -c "import Bio.Seq, numpy"

EXPOSE 8899
CMD ["python", "/opt/repl/server.py"]
