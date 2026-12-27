# Build explicitly from the repository root:
# docker build -f docker/coder.Dockerfile -t bioagents-sandbox:local .
# Coder/ML/DL share this image; Boltz and PyTDC use independent Python venvs.
ARG PYTHON_IMAGE=python:3.12.11-bullseye
FROM ${PYTHON_IMAGE} AS environments

# CPU is the portable default. Override both arguments for a CUDA wheel/index.
ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app \
    BIOAGENTS_VENV_ROOT=/opt/venvs \
    BIOAGENTS_INSTALL_CACHE=/opt/bioagents/install-cache \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH=/opt/venvs/coder/bin:$PATH \
    VIRTUAL_ENV=/opt/venvs/coder \
    HOME=/tmp/sandbox-home \
    JUPYTER_RUNTIME_DIR=/tmp/sandbox-home/jupyter/runtime \
    JUPYTER_DATA_DIR=/tmp/sandbox-home/jupyter/data \
    XDG_CACHE_HOME=/tmp/sandbox-home/cache \
    MPLCONFIGDIR=/tmp/sandbox-home/matplotlib
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp/sandbox-home/jupyter/runtime /tmp/sandbox-home/jupyter/data \
        /tmp/sandbox-home/cache /tmp/sandbox-home/matplotlib \
    && chmod -R 777 /tmp/sandbox-home

# PyTDC's cellxgene-census pin supports Python <3.12.
RUN /usr/local/bin/python -m pip install --no-cache-dir uv==0.12.5 \
    && uv python install --no-cache --no-bin 3.11

COPY bioagents/sandbox/install_environments.py /opt/bioagents/install_environments.py
COPY bioagents/sandbox/requirements/coder*.txt /opt/bioagents/requirements/
RUN TORCH_VERSION="${TORCH_VERSION}" TORCH_INDEX_URL="${TORCH_INDEX_URL}" \
    /usr/local/bin/python /opt/bioagents/install_environments.py coder
COPY bioagents/sandbox/requirements/boltz*.txt /opt/bioagents/requirements/
RUN TORCH_VERSION="${TORCH_VERSION}" TORCH_INDEX_URL="${TORCH_INDEX_URL}" \
    /usr/local/bin/python /opt/bioagents/install_environments.py boltz
COPY bioagents/sandbox/requirements/pytdc*.txt /opt/bioagents/requirements/
RUN TORCH_VERSION="${TORCH_VERSION}" TORCH_INDEX_URL="${TORCH_INDEX_URL}" \
    /usr/local/bin/python /opt/bioagents/install_environments.py pytdc

# Record what torch actually turned out to be. TORCH_INDEX_URL defaults to
# the CPU index, so an image built without it is CPU-only -- it installs
# cleanly, starts every container and accepts a GPU from Docker, and the
# first thing to notice is an agent whose co-folding job quietly runs on
# the CPU. Written at build time because by run time the answer needs a
# GPU to discover, and the point is to learn it without one.
RUN /opt/venvs/boltz/bin/python -c 'import torch; print("version=%s\ncuda=%s\narch=%s" % (torch.__version__, torch.version.cuda or "", ";".join(torch.cuda.get_arch_list())))' > /opt/torch_build.txt \
    && cat /opt/torch_build.txt

# Reuse the completed environments without copying the CUDA stack again.
FROM environments
RUN rm -rf /opt/bioagents/install-cache
ENV BIOAGENTS_INSTALL_CACHE=
COPY bioagents/sandbox/python_environments.py /usr/local/bin/bioagents-python
RUN chmod +x /usr/local/bin/bioagents-python && command -v obabel

# biokit is the capability layer agents import *inside* the sandbox: plain
# functions over plain data, composed in one cell. It ships as source on
# PYTHONPATH rather than as a wheel so a rebuild is a file copy, not a
# dependency resolution.
COPY biokit /opt/biokit/biokit
ENV PYTHONPATH=/app:/opt/biokit

# The agents' API reference is generated from biokit on the host and read
# from the host at prompt time, while the calls it describes run in here.
# Nothing connected the two: three functions added today would have been
# advertised to every agent and missing from the image, and the only thing
# that stopped it was remembering to rebuild. A stale reference is worse
# than none -- the agent trusts it, calls a signature that does not exist,
# and spends a cell finding out. So the image certifies itself: if this
# biokit does not generate the checked-in text, the build fails here.
COPY bioagents/core/reference.py bioagents/core/biokit_api.txt /opt/reference/
RUN python - <<'PY'
import sys
sys.path.insert(0, "/opt/reference")
import reference

live, checked_in = reference.build_api_reference(), reference.api_reference()
if live != checked_in:
    sys.exit(
        "biokit in this image does not match bioagents/core/biokit_api.txt.\n"
        "Run `python -m bioagents.core.reference` and rebuild."
    )
print(f"api reference matches this image ({len(live):,} bytes)")
PY

# Boltz downloads ~1GB of weights on first use. Without a fixed cache it puts
# them under $HOME, which is per-container, so every run paid for them again.
ENV BOLTZ_CACHE=/opt/boltz-cache
RUN mkdir -p /opt/boltz-cache

# The REPL server, not a Jupyter kernel gateway. The hand-rolled kernel client
# this replaces is the single largest defect the benchmark exposed: a workload
# that finishes in 1.17s here sat for 606.6s there with no way to tell a slow
# cell from a dead one. The protocol emits a heartbeat every second, so
# silence means dead and only the budget cuts a live cell short.
COPY bioagents/sandbox/repl/protocol.py bioagents/sandbox/repl/server.py /opt/repl/
RUN python -c "import sys; sys.path.insert(0, '/opt/repl'); import server" \
    && python -c "import sys; sys.path.insert(0, '/opt/biokit'); import biokit.chem, biokit.struct, biokit.dock, biokit.fold, biokit.toolbox, biokit.homology, biokit.data.variants, biokit.data.crossbar"

EXPOSE 8899
CMD ["python", "/opt/repl/server.py"]
