# syntax=docker/dockerfile:1.7
#
# MRAG container image.
#
# The image reproduces the software environment of the host on which the paper's analyses ran
# (Ubuntu 20.04, R 4.3.3 / Bioconductor 3.18, Python 3.11 virtual environments, and the
# command-line tools at the same versions), and it lays the code out at the same paths
# (/BIO1/MRAG/Agent, /BIO1/MRAG/venvs/paper_qa, ...), so the code runs unchanged. Reference data,
# the literature index, LLM weights and API keys are NOT in the image; they are mounted at run
# time (see DOCKER.md).
#
# Targets:
#   runtime (default)  the pipeline, the web UI and every tool except Corgi
#   corgi              runtime + the Corgi environment (Section 13; needs an NVIDIA GPU)
#   test               runtime + `mrag-doctor --software` run at build time (used by CI)
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t mrag-agent:0.1.0 .
#   docker build -f docker/Dockerfile --target corgi -t mrag-agent:0.1.0-corgi .
# The corgi target can start from a runtime image you already have instead of rebuilding it:
#   --build-arg CORGI_BASE=ghcr.io/youlabagent/mrag-agent:0.1.0

ARG UBUNTU_IMAGE=ubuntu:20.04
ARG CORGI_BASE=runtime

########################################################################################
FROM ${UBUNTU_IMAGE} AS runtime

ARG DEBIAN_FRONTEND=noninteractive
ARG MRAG_VERSION=0.1.0
ARG UV_VERSION=0.12.5
ARG SAMTOOLS_VERSION=1.17
ARG HTSLIB_VERSION=1.23.1
ARG STAR_VERSION=2.7.11b
ARG RSEM_VERSION=1.3.1
ARG TRIMGALORE_VERSION=0.6.11
ARG HOMER_VERSION=v5.1
ARG HOMER_DATA_VERSION=v7.0
ARG PICARD_VERSION=2.27.4
ARG SRATOOLKIT_VERSION=3.1.1
ARG GIGGLE_COMMIT=215bf202d8e766c40f49faaf7f18dc19226a6d63
ARG ROSE_COMMIT=e3296fe33f62f2aa450d767abeab3d816bc39e7b
ARG DASTK_COMMIT=0570c05cb2c2f0401ad964088adea3c150919fa1
ARG R_DEB_VERSION=4.3.3-1.2004.0

LABEL org.opencontainers.image.title="MRAG" \
      org.opencontainers.image.description="MRAG: Master Regulators of Accessible Genome (code-availability snapshot)" \
      org.opencontainers.image.source="https://github.com/youlabagent/MRAG-agent" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${MRAG_VERSION}"

ENV TZ=Etc/UTC \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# --- System packages. Ubuntu 20.04 is the release of the original host, so these apt packages
# --- are the same builds it used: bowtie2 2.3.5.1, bedtools 2.27.1, bamtools 2.5.1, FastQC 0.11.9,
# --- cutadapt 2.8, deepTools 3.3.2 (python3-deeptools), Python 2.7.18 and Python 3.8.10.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl wget gnupg dirmngr git zip unzip bzip2 xz-utils file less procps \
      iproute2 locales tzdata socat tini \
      build-essential gfortran pkg-config cmake autoconf automake \
      zlib1g-dev libbz2-dev liblzma-dev libncurses5-dev libcurl4-openssl-dev libssl-dev \
      libxml2-dev libfontconfig1-dev libfreetype6-dev libharfbuzz-dev libfribidi-dev \
      libpng-dev libtiff5-dev libjpeg-dev libgsl-dev libdeflate-dev libglpk-dev libuv1-dev \
      perl python2.7 python3 python3-dev python3-pip python3-setuptools python3-wheel \
      python3-deeptools python3-deeptoolsintervals python3-pysam python3-pybigwig \
      python3-plotly python3-tables python3-kiwisolver python3-dateutil python3-simplejson \
      python3-six python3-future \
      bowtie2 bedtools bamtools tabix fastqc cutadapt \
      openjdk-17-jre-headless \
      fonts-dejavu-core fonts-liberation \
 && sed -i 's/^# *en_US.UTF-8/en_US.UTF-8/' /etc/locale.gen && locale-gen \
 && update-alternatives --set java "$(update-alternatives --list java | grep java-17)" \
 && rm -rf /var/lib/apt/lists/*

# --- R 4.3.3 from CRAN's Ubuntu 20.04 repository, with the recommended packages at the host's
# --- versions, then Bioconductor 3.18 and the CRAN packages MRAG loads.
RUN curl -fsSL https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc \
      | gpg --dearmor -o /usr/share/keyrings/cran.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/cran.gpg] https://cloud.r-project.org/bin/linux/ubuntu focal-cran40/" \
      > /etc/apt/sources.list.d/cran.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      r-base-core=${R_DEB_VERSION} r-base-dev=${R_DEB_VERSION} r-base-html=${R_DEB_VERSION} \
      r-recommended=${R_DEB_VERSION} r-base=${R_DEB_VERSION} \
      r-cran-boot=1.3-30-1.2004.0 r-cran-class=7.3-22-2.2004.0 r-cran-cluster=2.1.6-1.2004.0 \
      r-cran-codetools=0.2-19-1cran1.2004.0 r-cran-foreign=0.8.86-1.2004.0 \
      r-cran-kernsmooth=2.23-22-1cran1.2004.0 r-cran-lattice=0.22-5-1.2004.0 \
      r-cran-mass=7.3-60-2.2004.0 r-cran-matrix=1.6-5-1.2004.0 r-cran-mgcv=1.9-1-1.2004.0 \
      r-cran-nlme=3.1.163-1.2004.0 r-cran-nnet=7.3-19-2.2004.0 r-cran-rpart=4.1.23-1cran1.2004.0 \
      r-cran-spatial=7.3-11-2focal0 r-cran-survival=3.5-8-1.2004.0 \
 && apt-mark hold r-base-core r-base-dev r-recommended \
 && rm -rf /var/lib/apt/lists/*
COPY docker/install_r_packages.R /tmp/install_r_packages.R
RUN Rscript /tmp/install_r_packages.R && rm -f /tmp/install_r_packages.R

# --- uv (Python installer) and the two Python versions of the host's environments.
# UV_EXCLUDE_NEWER also fixes the versions of build backends (hatchling, setuptools) used for the
# editable installs.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_EXCLUDE_NEWER=2026-11-29T00:00:00Z
RUN curl -fsSL "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
      | tar -xz --strip-components=1 -C /usr/local/bin uv-x86_64-unknown-linux-gnu/uv uv-x86_64-unknown-linux-gnu/uvx \
 && uv python install 3.11.15 3.13.12

# --- Command-line tools that the host installed outside apt, at the host's paths.
WORKDIR /BIO1/MRAG/Agent/bin/tools
RUN mkdir -p bin \
 # samtools 1.17 at /usr/local/bin/samtools (super-enhancer calling uses that path)
 && curl -fsSL "https://github.com/samtools/samtools/releases/download/${SAMTOOLS_VERSION}/samtools-${SAMTOOLS_VERSION}.tar.bz2" | tar -xj -C /tmp \
 && (cd /tmp/samtools-${SAMTOOLS_VERSION} && ./configure --prefix=/usr/local && make -j"$(nproc)" && make install) \
 && rm -rf /tmp/samtools-${SAMTOOLS_VERSION} \
 # STAR 2.7.11b (static binary)
 && curl -fsSL -o /tmp/star.zip "https://github.com/alexdobin/STAR/releases/download/${STAR_VERSION}/STAR_${STAR_VERSION}.zip" \
 && unzip -q /tmp/star.zip -d /tmp/star && mkdir -p STAR-${STAR_VERSION} \
 && cp /tmp/star/STAR_${STAR_VERSION}/Linux_x86_64_static/STAR STAR-${STAR_VERSION}/ && rm -rf /tmp/star /tmp/star.zip \
 && ln -s ../STAR-${STAR_VERSION}/STAR bin/STAR \
 # RSEM 1.3.1
 && curl -fsSL "https://github.com/deweylab/RSEM/archive/refs/tags/v${RSEM_VERSION}.tar.gz" | tar -xz \
 && mv RSEM-${RSEM_VERSION} RSEM && make -C RSEM -j"$(nproc)" \
 && ln -s ../RSEM/rsem-calculate-expression bin/rsem-calculate-expression \
 && ln -s ../RSEM/rsem-prepare-reference bin/rsem-prepare-reference \
 # Trim Galore 0.6.11
 && curl -fsSL "https://github.com/FelixKrueger/TrimGalore/archive/refs/tags/${TRIMGALORE_VERSION}.tar.gz" | tar -xz \
 && mv TrimGalore-${TRIMGALORE_VERSION} TrimGalore-${TRIMGALORE_VERSION}.src \
 && mkdir TrimGalore-${TRIMGALORE_VERSION} && cp TrimGalore-${TRIMGALORE_VERSION}.src/trim_galore TrimGalore-${TRIMGALORE_VERSION}/ \
 && rm -rf TrimGalore-${TRIMGALORE_VERSION}.src && ln -s ../TrimGalore-${TRIMGALORE_VERSION}/trim_galore bin/trim_galore \
 # DAStk (scripts are run by path with the main Python environment)
 && git clone -q https://github.com/Dowell-Lab/DAStk.git DAStk && git -C DAStk checkout -q ${DASTK_COMMIT} \
 && rm -rf DAStk/.git \
 # Picard and the SRA toolkit, at the host's absolute paths
 && curl -fsSL -o /BIO1/picard.jar "https://github.com/broadinstitute/picard/releases/download/${PICARD_VERSION}/picard.jar" \
 && curl -fsSL "https://ftp-trace.ncbi.nlm.nih.gov/sra/sdk/${SRATOOLKIT_VERSION}/sratoolkit.${SRATOOLKIT_VERSION}-ubuntu64.tar.gz" | tar -xz -C /BIO1

# GIGGLE, built against an htslib build beside it, as on the host. At run time it loads the system
# libhts.so.3 (Ubuntu's htslib 1.10, from the tabix package), which is also what the host's binary
# loads.
WORKDIR /BIO1/MRAG/Agent/bin
RUN curl -fsSL "https://github.com/samtools/htslib/releases/download/${HTSLIB_VERSION}/htslib-${HTSLIB_VERSION}.tar.bz2" | tar -xj \
 && mv htslib-${HTSLIB_VERSION} htslib && (cd htslib && ./configure && make -j"$(nproc)") \
 && git clone -q https://github.com/ryanlayer/giggle.git giggle && git -C giggle checkout -q ${GIGGLE_COMMIT} \
 && make -C giggle HTS_INC=/BIO1/MRAG/Agent/bin/htslib HTS_LIB=/BIO1/MRAG/Agent/bin/htslib \
 && rm -rf giggle/.git

# HOMER v5.1 with the human and mouse organism packages (v7.0). The genome packages (hg38, mm10)
# are data: they are registered here and mounted at run time under data/genomes.
# configureHomer.pl is pinned by checksum. "human-o"/"mouse-o" are HOMER's names for the organism
# packages ("human"/"mouse" alone are ambiguous and install nothing).
WORKDIR /BIO1/MRAG/Agent/bin/tools/homer
ADD --checksum=sha256:ccdaa3004a0e0df0882634671d4a1acc88364761e0e6c7ea329ebbf1eb729537 \
    http://homer.ucsd.edu/homer/configureHomer.pl configureHomer.pl
RUN perl configureHomer.pl -keepScript -install homer -version ${HOMER_VERSION} \
 && perl configureHomer.pl -keepScript -install human-o mouse-o -version ${HOMER_DATA_VERSION} \
 && test -x bin/findMotifsGenome.pl && test -x bin/homer2 \
 && grep -qP "^homer\t${HOMER_VERSION}\t" config.txt \
 && grep -qP "^human\t${HOMER_DATA_VERSION}\t" config.txt && grep -qP "^mouse\t${HOMER_DATA_VERSION}\t" config.txt \
 && ls data/accession/human* data/accession/mouse* >/dev/null \
 && python3 - "${HOMER_DATA_VERSION}" <<'PY'
import sys
v = sys.argv[1]
rows = [
    ("mm10", "mouse genome and annotation for UCSC mm10", "mouse,default"),
    ("hg38", "human genome and annotation for UCSC hg38", "human,default"),
]
lines = open("config.txt").read().split("\n")
i = lines.index("GENOMES") + 1
have = {l.split("\t")[0] for l in lines[i:] if "\t" in l}
for g, desc, opt in rows:
    if g not in have:
        lines.insert(i, "\t".join([g, v, desc,
                                   "http://homer.ucsd.edu/homer/data/genomes/%s.%s.zip" % (g, v),
                                   "data/genomes/%s/" % g, opt]))
open("config.txt", "w").write("\n".join(lines))
PY

# ROSE (Barski-lab fork) with MRAG's patch; it runs under Python 2.
COPY third_party/ROSE /tmp/rose-mrag
WORKDIR /BIO1/MRAG/Agent/bin/tools
RUN git clone -q https://github.com/Barski-lab/ROSE.git ROSE && cd ROSE && git checkout -q ${ROSE_COMMIT} \
 && git apply /tmp/rose-mrag/mrag_rose.patch && cp /tmp/rose-mrag/ROSE_stitchTable.py . \
 && rm -rf .git /tmp/rose-mrag

# --- Python environments, at the paths the code calls them by.
COPY docker/requirements /tmp/requirements
# System Python 3.8: the host's pip add-ons (patched plotHeatmap, pyGenomeTracks, MACS2). MACS2 is
# built against numpy 1.23.5, the version it runs with. setuptools 75 cannot run on Ubuntu's
# python3-importlib-metadata 1.5 and python3-packaging 20.3, so newer ones go in with it (packaging
# at the host's 26.2).
RUN python3 -m pip install --no-cache-dir pip==25.0.1 setuptools==75.3.4 wheel==0.45.1 \
                                         importlib_metadata==8.5.0 zipp==3.20.2 packaging==26.2 \
 && python3 -m pip install --no-cache-dir --no-deps numpy==1.23.5 Cython==0.29.37 \
 && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation MACS2==2.2.9.1 \
 && python3 -m pip install --no-cache-dir --no-deps -r /tmp/requirements/py38-legacy.txt \
 && python3 -m pip uninstall -y Cython \
 && mkdir -p /home/ai/.local/bin && ln -s /usr/local/bin/pyGenomeTracks /home/ai/.local/bin/pyGenomeTracks
# deepTools 3.5.6 (bamCoverage, bigwigAverage) where the host had it: /home/ai/miniconda3/bin.
# Python 2.7 for ROSE where the host had it: /home/ai/miniconda3/envs/rose/bin.
RUN uv venv -q --python 3.13.12 /home/ai/miniconda3 \
 && uv pip install -q --python /home/ai/miniconda3/bin/python -r /tmp/requirements/deeptools356.txt \
 && mkdir -p /home/ai/miniconda3/envs/rose/bin \
 && ln -s /usr/bin/python2.7 /home/ai/miniconda3/envs/rose/bin/python2 \
 && ln -s /usr/bin/python2.7 /home/ai/miniconda3/envs/rose/bin/python

# --- The repository, at /BIO1/MRAG/Agent.
COPY . /BIO1/MRAG/Agent
WORKDIR /BIO1/MRAG/Agent

# Main environment (/BIO1/MRAG/venvs/paper_qa) and the AlphaGenome environment, with the
# repository's own packages installed editable, as on the host.
RUN uv venv -q --python 3.11.15 /BIO1/MRAG/venvs/paper_qa \
 && uv pip install -q --python /BIO1/MRAG/venvs/paper_qa/bin/python -r /tmp/requirements/paper_qa.txt \
 && uv pip install -q --python /BIO1/MRAG/venvs/paper_qa/bin/python --no-deps \
      -e orchestrator -e mcps/enrichment_mcp -e mcps/paperqa_mcp \
 && uv venv -q --python 3.11.15 libs/alphagenome_client/.venv \
 && uv pip install -q --python libs/alphagenome_client/.venv/bin/python -r /tmp/requirements/alphagenome.txt \
 && uv pip install -q --python libs/alphagenome_client/.venv/bin/python --no-deps \
      -e libs/alphagenome_client -e mcps/alphagenome_mcp \
 && ln -s /BIO1/MRAG/venvs/paper_qa/bin/mrag /usr/local/bin/mrag

# --- Corgi's source (Apache-2.0), at the commit the original host used. Section 13 reads
# --- corgi/constants.py (the track list) in every run, also when only the AlphaGenome arm runs.
# --- The Corgi environment itself (torch, flash-attn) is only in the "corgi" target.
ARG CORGI_COMMIT=d84c00082da3d04eb05169e290e53f1c7da2b9c5
RUN git clone -q https://github.com/ekinda/corgi.git libs/corgi_client/corgi \
 && git -C libs/corgi_client/corgi checkout -q ${CORGI_COMMIT} \
 && rm -rf libs/corgi_client/corgi/.git \
 && test -f libs/corgi_client/corgi/corgi/constants.py \
 && test -f libs/corgi_client/corgi/LICENSE

# --- Where mounted data appears. The code reads these paths; each link points into /data, which
# --- holds the user's reference data (/data/reference) and literature index (/data/literature).
# --- A link whose target is not mounted is reported by `mrag-doctor`.
RUN set -e; R=/BIO1/MRAG/Agent/Reference; D=/data/reference; \
    for e in ATAC_hg38 RNA_hg38 ATAC_mm10 RNA_mm10 corgi orthology combined_v12_jaspar.motif; do \
      ln -s "$D/$e" "$R/$e"; done; \
    for e in giggle_index_hg38_tf giggle_index_mm10_tf gsm_factor_map.tsv gsm_factor_map_mm10.tsv; do \
      ln -s "$D/cistrome/$e" "$R/cistrome/$e"; done; \
    mkdir -p bin/tools/homer/data && rm -rf bin/tools/homer/data/genomes \
      && ln -s "$D/homer_genomes" bin/tools/homer/data/genomes; \
    rm -rf bin/tools/ROSE/annotation && ln -s "$D/rose_annotation" bin/tools/ROSE/annotation; \
    mkdir -p /BIO1/MRAG/MD_check \
      && ln -s "$D/gene_info/Homo_sapiens.gene_info.gz" /BIO1/MRAG/MD_check/Homo_sapiens.gene_info.gz; \
    mkdir -p libs/paperqa; for e in qdrant parsed chunks index_ledger.json; do \
      ln -s "/data/literature/$e" "libs/paperqa/$e"; done; \
    mkdir -p /data/reference /data/literature

# --- Writable state, at the paths the code writes to; mount volumes here (see compose.yaml).
# --- Code and environments stay owned by root and read-only for the run user "ai" (uid 1000,
# --- the account name of the original host); only these directories are given to it.
RUN useradd --home-dir /home/ai --uid 1000 --shell /bin/bash ai \
 && W="orchestrator/webui/runs orchestrator/webui/conversations cache run reports \
       /BIO1/MRAG/MRAG_data /BIO1/MRAG/logs /BIO1/MRAG/scratch /BIO1/MRAG/alphagenome_client \
       /BIO1/MRAG/secrets /data/reference /data/literature" \
 && mkdir -p $W /BIO1/MRAG/scratch/webui /BIO1/MRAG/scratch/tmp /BIO1/MRAG/alphagenome_client/.cache \
      /home/ai/.config \
 && chown ai:ai $W /BIO1/MRAG/scratch/webui /BIO1/MRAG/scratch/tmp /BIO1/MRAG/alphagenome_client/.cache \
      /home/ai /home/ai/.config /home/ai/.local /home/ai/.local/bin \
 # Compose may run the container as another uid (MRAG_UID); keep HOME usable for it.
 && chmod 1777 /home/ai /home/ai/.config \
 && rm -rf /tmp/requirements

COPY docker/entrypoint.sh /usr/local/bin/mrag-entrypoint
COPY docker/mrag-webui.sh /usr/local/bin/mrag-webui
COPY docker/mrag_doctor.py /usr/local/lib/mrag/mrag_doctor.py
RUN chmod 755 /usr/local/bin/mrag-entrypoint /usr/local/bin/mrag-webui \
 && printf '#!/bin/sh\nexec /BIO1/MRAG/venvs/paper_qa/bin/python /usr/local/lib/mrag/mrag_doctor.py "$@"\n' \
      > /usr/local/bin/mrag-doctor && chmod 755 /usr/local/bin/mrag-doctor

# Container defaults. The original host's policies (CPU pinning to 32-47, a 60 GB free-memory
# floor, the memory watcher, the Ollama start scripts) assume that shared server; in a container
# they are off. Corgi is off unless the "corgi" target is used. All can be overridden at run time.
ENV HOME=/home/ai \
    HOMER_HOME=/BIO1/MRAG/Agent/bin/tools/homer \
    MRAG_CPU_LIST=none \
    MRAG_MEM_START_FLOOR_GB=0 \
    MRAG_MEM_GUARD=0 \
    MRAG_SCORE_ENSURE_CMD=off \
    MRAG_CHAT_ENSURE_CMD=off \
    MRAG_GPU_LIST= \
    MRAG_NCBI_THROTTLE_FILE=/BIO1/MRAG/Agent/run/mrag_ncbi_throttle \
    HF_HOME=/BIO1/MRAG/Agent/cache/huggingface \
    XDG_CACHE_HOME=/BIO1/MRAG/Agent/cache/xdg \
    MPLCONFIGDIR=/tmp/mrag-matplotlib \
    TMPDIR=/BIO1/MRAG/scratch/tmp \
    MRAG_WEBUI_PORT=8765

USER ai
WORKDIR /BIO1/MRAG/scratch
EXPOSE 8765
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/mrag-entrypoint"]
CMD ["mrag", "--help"]

########################################################################################
# Corgi: runtime + the Corgi environment at libs/corgi_client/.venv (torch, flash-attn); the
# Corgi code (https://github.com/ekinda/corgi) is already in runtime.
FROM ${CORGI_BASE} AS corgi
USER root
COPY docker/requirements/corgi.txt /tmp/corgi.txt
RUN uv venv -q --python 3.11.15 /BIO1/MRAG/Agent/libs/corgi_client/.venv \
 && uv pip install -q --python /BIO1/MRAG/Agent/libs/corgi_client/.venv/bin/python \
      --index-strategy unsafe-best-match -r /tmp/corgi.txt \
 && uv pip install -q --python /BIO1/MRAG/Agent/libs/corgi_client/.venv/bin/python --no-deps \
      -e /BIO1/MRAG/Agent/libs/corgi_client/corgi \
 && rm -f /tmp/corgi.txt
ENV MRAG_GPU_LIST=0
USER ai

########################################################################################
# test: the runtime image checked by mrag-doctor at build time (CI builds this target).
FROM runtime AS test
RUN mrag-doctor --software

########################################################################################
# Default target: the runtime image (this stage is last so that a plain `docker build` builds it).
FROM runtime AS default
