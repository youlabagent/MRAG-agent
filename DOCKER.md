# Running MRAG in a container

MRAG is distributed as a container image with every program it calls, at the versions used for
the paper. Reference data, the literature index, LLM weights and API keys are not in the image;
you mount them when you run it.

- **Image:** `ghcr.io/youlabagent/mrag-agent:0.1.0` (Linux x86_64). It holds the pipeline, the
  web UI, R and Bioconductor, the alignment, peak, motif and super-enhancer tools, and the
  AlphaGenome client.
- **Corgi image:** `mrag-agent:0.1.0-corgi` adds the Corgi environment for Section 13. It is not
  published; you build it with one command; see [Corgi](#corgi).
- **LLM servers:** two Ollama containers, at the Ollama versions and settings of the original host.
- **Docker Compose:** [`compose.yaml`](compose.yaml) ties these together.
  [`.env.example`](.env.example) lists the settings.

The image keeps the directory layout of the host the analyses ran on (code at `/BIO1/MRAG/Agent`,
the main Python environment at `/BIO1/MRAG/venvs/paper_qa`, tools at their original paths), so the
code runs unchanged. That layout is internal to the container; on your machine the data can live
anywhere.

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Reference data](#reference-data)
- [Literature index](#literature-index)
- [Input data and run.toml](#input-data-and-runtoml)
- [LLM servers](#llm-servers)
- [GPUs](#gpus)
- [Corgi](#corgi)
- [Apptainer / Singularity](#apptainer--singularity)
- [Building the image](#building-the-image)
- [Software versions](#software-versions)
- [Container defaults](#container-defaults)
- [Notes and limitations](#notes-and-limitations)

## Requirements

- Linux on x86_64 with Docker Engine 24 or newer and the Compose plugin 2.24 or newer.
- **Disk.** Tens of GB for the image, which carries the CUDA builds of PyTorch. The human (hg38)
  reference data take about 120 GB; mouse (mm10) adds about 45 GB. The literature index takes about
  5 GB.
- **NVIDIA GPUs** with the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).
  A default analysis uses three, as on the original host (three 48 GB GPUs):
  - the target scorer LLM (`qwen3.8:27b-q8_0`, 32k context): about 30 GB;
  - the report LLM (`batiai/qwen3.6-27b:q6`): about 23 GB;
  - the pipeline container: the literature retriever embeds passages on the GPU, and Corgi (in the
    Corgi image) uses about 6.4 GB there (the code caps its share near 7.4 GiB on a 48 GB card).
- **The LLM servers are required for a default run.** A run with the default settings scores
  target genes with the literature, checks the scorer server when it starts, and stops if it cannot
  reach it. Without them you can still use the tools in the image and run `mrag-doctor`.
- An AlphaGenome API key for the AlphaGenome arm of Section 13, and optionally an NCBI API key.

## Quick start

```bash
git clone https://github.com/youlabagent/MRAG-agent.git && cd MRAG-agent
cp .env.example .env
# Edit .env: set MRAG_REFERENCE_DIR (and the other paths), and MRAG_UID/MRAG_GID to the output
# of `id -u` / `id -g`.

# Create the host directories first, so that they belong to you and not to root.
mkdir -p mrag-data/input mrag-data/literature mrag-data/secrets \
         mrag-data/work/{runs,conversations,cache,run,scratch,logs,alphagenome_cache}
chmod 700 mrag-data/secrets
# API keys, as files (or set them as variables in .env):
printf '%s' 'YOUR-ALPHAGENOME-KEY' > mrag-data/secrets/.alphagenome_key
printf 'NCBI_API_KEY=%s\nNCBI_EMAIL=%s\n' 'YOUR-NCBI-KEY' 'you@example.org' > mrag-data/secrets/ncbi.env
chmod 600 mrag-data/secrets/*

docker compose pull
docker compose run --rm mrag mrag-doctor          # checks software, data, services
```

If `docker compose pull` fails because the image is not available to you, build it instead (see
[Building the image](#building-the-image)) and skip the pull; compose then uses the local image.

`mrag-doctor` compares every tool and package with the version the paper used. It then lists the
reference files, LLM servers and models, GPUs and keys it can see.

**Start the LLM servers and pull the two models once:**

```bash
docker compose --profile llm up -d ollama-report ollama-scorer
docker compose --profile llm exec ollama-report ollama pull batiai/qwen3.6-27b:q6
docker compose --profile llm exec ollama-scorer ollama pull qwen3.8:27b-q8_0
```

**Run an analysis from the command line.** Inside the container your input directory is
`/BIO1/MRAG/MRAG_data`. Use `mrag-gpu` for `mrag run`: a default run needs the GPU.

```bash
docker compose run --rm mrag mrag detect --fastq-dir /BIO1/MRAG/MRAG_data/my_study -o /BIO1/MRAG/MRAG_data/my_study/sheet.json
docker compose run --rm mrag mrag confirm --sheet /BIO1/MRAG/MRAG_data/my_study/sheet.json \
    --output-config /BIO1/MRAG/MRAG_data/my_study/run.toml \
    --output-dir /BIO1/MRAG/Agent/orchestrator/webui/runs/my_study/output \
    --treatment-arm ONECUT2-OE --cancer-type "prostate cancer" --cell-line LNCaP \
    --tissue prostate --literature-domains prostate
docker compose run --rm mrag-gpu mrag run --config /BIO1/MRAG/MRAG_data/my_study/run.toml
```

`mrag detect` asks the report LLM to group samples into arms; add `--no-llm-assist` if the LLM
servers are not running yet. Outputs appear on your machine under `mrag-data/work/runs/`. The
report is `output/mrag_report.html`.

**Or use the web UI:**

```bash
docker compose --profile gpu up -d webui-gpu        # http://127.0.0.1:8765
```

The web UI has no authentication. Compose publishes it on the host's loopback interface only
(`MRAG_WEBUI_HOST_PORT`). To reach it from another machine, use an SSH tunnel rather than opening
the port. The `webui` service (profile `cli`) is the same without a GPU, for browsing runs and
reports.

## Reference data

Put the reference data in one directory, `MRAG_REFERENCE_DIR`. It is mounted at `/data/reference`,
and the image links each entry to the path the code reads. Only the human (hg38) entries are needed
for human data.

```
$MRAG_REFERENCE_DIR/
├── ATAC_hg38/            genome, bowtie2 index, blacklist, GTFs, DAStk motif sites
├── RNA_hg38/             STAR index, RSEM reference, GENCODE annotation
├── combined_v12_jaspar.motif
├── cistrome/
│   ├── giggle_index_hg38_tf/
│   └── gsm_factor_map.tsv
├── homer_genomes/
│   └── hg38/             HOMER genome package hg38 v7.0 (data/genomes/hg38)
├── rose_annotation/
│   └── hg38_refseq.ucsc
├── gene_info/
│   └── Homo_sapiens.gene_info.gz
├── corgi/
│   ├── JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt   Section 13, both images
│   └── corgi_model.pt, expr_contexts.txt, expr_vectors.npy, ASSETS.json   Corgi image only
└── mouse runs only: ATAC_mm10/, RNA_mm10/, orthology/, homer_genomes/mm10/,
    rose_annotation/mm10_refseq.ucsc, cistrome/{giggle_index_mm10_tf/, gsm_factor_map_mm10.tsv}
```

| Entry | Files the code reads | On the original host |
|---|---|---|
| `ATAC_hg38/` | `hg38.fa` and `hg38.fa.fai` (pre-built: the AlphaGenome arm does not build it); bowtie2 index `hg38.*.bt2`; `GRCh38_unified_blacklist.bed`; `hg38.refGene.gtf`; `Homo_sapiens.GRCh38.104.gtf`; `chrNameLength.txt`; `grch38_motifs/` and `grch38_motifs_refill/` (DAStk motif-site BEDs, HOCOMOCO v11) | UCSC hg38, ENCODE unified blacklist, UCSC refGene, Ensembl 104 |
| `RNA_hg38/` | STAR 2.7.11b index files (`SA`, `Genome`, ...); RSEM reference `GRCh38.*`; `gene_annotation.tsv`; `tx2gene.v34.tsv`; `gencode.v34.pc_lncRNA.sorted.gtf.gz` with its `.tbi` | GENCODE v34 primary assembly |
| `combined_v12_jaspar.motif` | HOMER motif library (HOCOMOCO v12 + JASPAR 2024, 2,322 motifs) | built for MRAG |
| `cistrome/` | GIGGLE index of Cistrome DB TF ChIP-seq peaks and the GSM-to-factor map | Cistrome DB v3.0 |
| `homer_genomes/hg38` | HOMER genome package | HOMER `hg38` v7.0 |
| `rose_annotation/` | `hg38_refseq.ucsc` (and `mm10_refseq.ucsc`): UCSC RefSeq gene tables with a header line, as ROSE expects | UCSC refGene |
| `gene_info/` | NCBI `Homo_sapiens.gene_info.gz` | NCBI Gene |
| `corgi/` | the JASPAR 2024 vertebrate MEME file (Section 13 motif edits, both images); the Corgi checkpoint and expression contexts (Corgi image) | JASPAR 2024; see [NOTICE.md](NOTICE.md) for Corgi |

The HOMER genome packages can be downloaded from the HOMER site. Each zip holds
`data/genomes/<genome>/`:

```bash
curl -O http://homer.ucsd.edu/homer/data/genomes/hg38.v7.0.zip
unzip -q hg38.v7.0.zip -d homer_tmp && mkdir -p "$MRAG_REFERENCE_DIR/homer_genomes"
mv homer_tmp/data/genomes/hg38 "$MRAG_REFERENCE_DIR/homer_genomes/" && rm -rf homer_tmp hg38.v7.0.zip
```

HOMER writes preparsed background files into `homer_genomes/<genome>/preparsed/`, so keep that
directory writable for the container user. `mrag-doctor` checks the main files of this layout and
reports the ones it cannot find.

## Literature index

Literature-scored target genes need the local literature index: a Qdrant folder of BGE-M3-embedded
paper passages, the parsed papers and the index ledger. Put `qdrant/`, `parsed/`, `chunks/` and
`index_ledger.json` in `MRAG_LITERATURE_DIR`, which is mounted at `/data/literature`. The index is
not distributed with MRAG, because it is built from full-text papers. The retriever opens it as a
local folder; it does not need a Qdrant server.

On first use the BGE-M3 embedding model is downloaded from the Hugging Face Hub into
`mrag-data/work/cache/huggingface`.

## Input data and run.toml

Your input directory (`MRAG_INPUT_DIR`) is mounted at `/BIO1/MRAG/MRAG_data`. Every path in
`run.toml` and in sample sheets must be a container path, under `/BIO1/MRAG/MRAG_data` for inputs.
Put `output_dir` under `/BIO1/MRAG/Agent/orchestrator/webui/runs/`, which is your
`mrag-data/work/runs/`. The web UI lists runs from that directory and lets you browse and upload
files under the input directory. Keep the data physically inside these directories: the web UI
resolves symbolic links and refuses paths outside them.

## LLM servers

The code reaches its two LLM servers at fixed local ports, as on the original host:

| Port in the MRAG container | Role | Compose service | Ollama | Model |
|---|---|---|---|---|
| `127.0.0.1:11500` | report text, `mrag detect` arm grouping | `ollama-report` | 0.19.0 | `batiai/qwen3.6-27b:q6`, 4 parallel; `OLLAMA_CONTEXT_LENGTH` 8,192, but the model file's own `num_ctx` of 131,072 takes precedence, as on the original host |
| `127.0.0.1:11501` | target-gene scoring, evidence audit, enrichment judgement, web UI chat | `ollama-scorer` | 0.34.4 | `qwen3.8:27b-q8_0`, context 32,768, 1 parallel |

The entrypoint forwards the two local ports to the services named by `MRAG_REPORT_LLM` and
`MRAG_SCORER_LLM`, by default `ollama-report:11434` and `ollama-scorer:11434`.

To use Ollama servers you already run elsewhere, point these two variables at them (`host:port`).
For a server on the Docker host itself, use `host.docker.internal:<port>`. That server must listen
on an address the containers can reach, for example `OLLAMA_HOST=172.17.0.1:11501` (the docker0
address), or `0.0.0.0:<port>` behind a firewall.

On the original host the scorer was started by a script that also checked that the model sits
entirely in GPU memory at 32k context. In the containers that script is off. Check with
`docker compose --profile llm exec ollama-scorer ollama ps` that the model shows `100% GPU`.

## GPUs

The GPU of each container is set in `.env` by index, as `nvidia-smi` shows it on the host:

- `MRAG_GPU_DEVICE`, default `0`: `mrag-gpu` and `webui-gpu` (literature retrieval, and Corgi in the
  Corgi image).
- `OLLAMA_REPORT_GPU`, default `1`: the report LLM.
- `OLLAMA_SCORER_GPU`, default `2`: the scorer LLM.

With two GPUs of 48 GB, put the report LLM next to the pipeline: `MRAG_GPU_DEVICE=0`,
`OLLAMA_REPORT_GPU=0`, `OLLAMA_SCORER_GPU=1`. Corgi's own share is small (about 6.4 GB), but the
report LLM already takes 27 to 35 GB of that card, so Corgi next to it is tight and untested; use
the plain image if it does not fit.

## Corgi

Section 13 runs AlphaGenome (through its API) and Corgi (locally on a GPU). In the plain image
`MRAG_GPU_LIST` is empty, which switches the Corgi arm off; Section 13 then reports the
AlphaGenome arm alone. Every image contains the Corgi source
(https://github.com/ekinda/corgi, the commit the original host used), because Section 13 reads its
track list in every run. To run Corgi, build the Corgi image. It adds the Corgi environment
`libs/corgi_client/.venv` with PyTorch 2.6.0 (CUDA 12.4) and flash-attn 2.7.4.post1, which needs an
Ampere or newer GPU. To start from the published image instead of rebuilding it:

```bash
docker build -f docker/Dockerfile --target corgi \
  --build-arg CORGI_BASE=ghcr.io/youlabagent/mrag-agent:0.1.0 -t mrag-agent:0.1.0-corgi .
```

Then set `MRAG_GPU_IMAGE=mrag-agent:0.1.0-corgi` in `.env`, and put the Corgi assets
(`corgi_model.pt` from Zenodo record 18630048, `expr_contexts.txt`, `expr_vectors.npy`,
`ASSETS.json`) in `$MRAG_REFERENCE_DIR/corgi/`.

## Apptainer / Singularity

HPC systems that do not allow Docker can run the same image with Apptainer. The image is read-only
there, so bind every directory the pipeline writes to:

```bash
apptainer pull mrag.sif docker://ghcr.io/youlabagent/mrag-agent:0.1.0
W=$PWD/mrag-data/work
apptainer exec --cleanenv --pwd /BIO1/MRAG/scratch \
  --bind /path/to/mrag-reference:/data/reference \
  --bind $PWD/mrag-data/literature:/data/literature \
  --bind $PWD/mrag-data/input:/BIO1/MRAG/MRAG_data \
  --bind $PWD/mrag-data/secrets:/BIO1/MRAG/secrets \
  --bind $W/runs:/BIO1/MRAG/Agent/orchestrator/webui/runs \
  --bind $W/conversations:/BIO1/MRAG/Agent/orchestrator/webui/conversations \
  --bind $W/cache:/BIO1/MRAG/Agent/cache --bind $W/run:/BIO1/MRAG/Agent/run \
  --bind $W/scratch:/BIO1/MRAG/scratch --bind $W/logs:/BIO1/MRAG/logs \
  --bind $W/alphagenome_cache:/BIO1/MRAG/alphagenome_client/.cache \
  --env MRAG_NCBI_ENV=/BIO1/MRAG/secrets/ncbi.env \
  mrag.sif mrag-doctor
```

- **GPUs:** add `--nv`.
- **LLM servers:** under Apptainer the container shares the node's network. Run the two Ollama
  servers on the node at `127.0.0.1:11500` (report) and `127.0.0.1:11501` (scorer); the code then
  reaches them directly, without the entrypoint's forwarding.
- **Web UI:** `mrag-webui` listens on `127.0.0.1` under Apptainer. Reach it with
  `ssh -L 8765:127.0.0.1:8765 <node>`.

## Building the image

```bash
docker build -f docker/Dockerfile -t ghcr.io/youlabagent/mrag-agent:0.1.0 .
```

The build downloads the tools from their original sources at fixed versions and commits, and
compiles R and Bioconductor packages. Expect one to two hours. The files in `docker/`:

- `Dockerfile`: the image. Targets: `runtime` (the default), `corgi`, and `test` (runs
  `mrag-doctor --software` during the build).
- `requirements/`: the Python environments, pinned to every package version of the original host.
  - `paper_qa.txt`: the main environment.
  - `alphagenome.txt`: the AlphaGenome SDK.
  - `deeptools356.txt`: deepTools 3.5.6.
  - `py38-legacy.txt`: the system Python 3.8 add-ons.
  - `corgi.txt`: Corgi.
- `install_r_packages.R`: R packages from a dated CRAN snapshot and Bioconductor 3.18. It stops if
  any version differs from the host's.
- `entrypoint.sh`, `mrag-webui.sh`, `mrag_doctor.py`: the entrypoint, the web UI launcher and the
  checker.

A GitHub Actions workflow (`.github/workflows/docker.yml`) builds and checks the image (the `test`
target) on pull requests and pushes that change it. It publishes the image to the GitHub Container
Registry when a version tag (`v*`) is pushed.

**For maintainers:** a package's first publish on the GitHub Container Registry is private. After
the first release, set the `mrag-agent` package to Public (organization > Packages > mrag-agent >
Package settings > Change visibility), and check that an anonymous
`docker pull ghcr.io/youlabagent/mrag-agent:0.1.0` works.

## Software versions

| Component | Version |
|---|---|
| Base system | Ubuntu 20.04 |
| R / Bioconductor | 4.3.3 / 3.18 (DESeq2 1.42.1, DiffBind 3.12.0, limma 3.58.1, edgeR 4.0.16) |
| Main Python environment | Python 3.11.15, mcp 1.27.1, fastmcp 3.3.1, pandas 2.3.3, numpy 2.4.6, pydeseq2 0.5.4, gseapy 1.2.1, torch 2.10.0 |
| AlphaGenome | Python 3.11.15, alphagenome 0.6.1 |
| Corgi (Corgi image) | Python 3.11.15, torch 2.6.0 (CUDA 12.4), flash-attn 2.7.4.post1, Corgi commit d84c000 |
| Alignment and quantification | bowtie2 2.3.5.1, STAR 2.7.11b, RSEM 1.3.1, samtools 1.17, Picard 2.27.4 |
| Reads and peaks | Trim Galore 0.6.11, cutadapt 2.8, FastQC 0.11.9, MACS2 2.2.9.1, bedtools 2.27.1, bamtools 2.5.1, SRA toolkit 3.1.1 |
| Signal and tracks | deepTools 3.3.2 (patched plotHeatmap) and 3.5.6, pyGenomeTracks 3.9 |
| Motifs and regulatory elements | HOMER v5.1 (organism data v7.0), DAStk 1.0.1r1 (commit 0570c05), ROSE (Barski-lab e3296fe + MRAG patch, Python 2.7.18), GIGGLE (commit 215bf20) |
| LLM servers | Ollama 0.19.0 (report), 0.34.4 (scorer) |

## Container defaults

Some defaults assume the original shared server, so the image changes them. Each can be
overridden with `-e` or in `.env`.

| Variable | Image default | Original default |
|---|---|---|
| `MRAG_CPU_LIST` | `none` (no CPU pinning). Set e.g. `0-15` to size runs like the original host's 16 CPUs | `32-47` |
| `MRAG_MEM_START_FLOOR_GB` | `0` | `60` |
| `MRAG_MEM_GUARD` | `0`. The memory watcher reads host-wide memory, not the container's limit | `1` |
| `MRAG_SCORE_ENSURE_CMD`, `MRAG_CHAT_ENSURE_CMD` | `off`. The LLM servers are separate containers | the host's start script |
| `MRAG_GPU_LIST` | empty, so Corgi is off (`0` in the Corgi image) | GPUs 0, then 2 |
| `MRAG_WEBUI_HOST` | `0.0.0.0` in Docker (published on the host's loopback only), `127.0.0.1` under Apptainer | `127.0.0.1` |
| `HOMER_HOME` | `/BIO1/MRAG/Agent/bin/tools/homer` | a host install |
| `HF_HOME` | `/BIO1/MRAG/Agent/cache/huggingface` | user cache |
| `TMPDIR` | `/BIO1/MRAG/scratch/tmp` (the mounted scratch directory) | system default |
| `MRAG_NCBI_THROTTLE_FILE` | `/BIO1/MRAG/Agent/run/mrag_ncbi_throttle`, so one NCBI rate limit is shared by all MRAG containers | `/dev/shm/...` |

The other settings in [TUTORIAL.md](TUTORIAL.md#configuration) apply unchanged. The image's run
user is `ai` (uid 1000); compose runs as `MRAG_UID:MRAG_GID`.

## Notes and limitations

- **CPU and memory sizing.** Thread counts and memory budgets come from the code, and some of them
  read the machine rather than the container's limits. HOMER annotation, for example, defaults to a
  160 GB budget (`MRAG_HOMER_TOTAL_GB`). On smaller machines set `MRAG_CPU_LIST` and lower
  `MRAG_HOMER_TOTAL_GB` and `MRAG_PICARD_XMX_MAX_GB`; to cap a container, add `cpuset` and
  `mem_limit` to its service in a compose override file. The original host ran a run in about
  32 GB of memory.
- **Network access.** Runs need the network for NCBI E-utilities, Enrichr, the AlphaGenome API and,
  on first use, the Hugging Face Hub. Reports load their plotting libraries from public CDNs when
  opened.
- **Reproducibility.** LLM scoring and text, and the AlphaGenome API predictions, are not
  bit-for-bit reproducible. A new run gives results that are close to, but not identical with,
  the reports in [`examples/`](examples/).
- **Section 13 scope.** The lineage-foreign control panels and the Corgi expression contexts were
  curated for the paper's prostate datasets (see [TUTORIAL.md](TUTORIAL.md#portability)).
- **Licenses.** The image contains third-party software under its own licenses; see
  [NOTICE.md](NOTICE.md#container-image).
