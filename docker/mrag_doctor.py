"""mrag-doctor: check an MRAG container before a run.

    mrag-doctor                 software, then data and services (data/services only warn)
    mrag-doctor --software      software only (what CI runs after building the image)
    mrag-doctor --require-data  also fail when hg38 reference data or the literature index is missing

Software checks compare each tool and package with the version the paper's analyses used. Data
checks look for the files the code reads under the mount points described in DOCKER.md.
Exit status 1 if any check FAILs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

AGENT = Path("/BIO1/MRAG/Agent")
TOOLS = AGENT / "bin/tools"
PAPER_QA = Path("/BIO1/MRAG/venvs/paper_qa/bin/python")
AG_PY = AGENT / "libs/alphagenome_client/.venv/bin/python"
CORGI_PY = AGENT / "libs/corgi_client/.venv/bin/python"
REF = AGENT / "Reference"

results: list[tuple[str, str, str, str]] = []   # (section, status, item, detail)


def add(section, status, item, detail=""):
    results.append((section, status, item, detail))


def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True,
                           timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError as e:
        return 127, str(e)
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def version_check(item, cmd, pattern, expected):
    rc, out = run(cmd)
    m = re.search(pattern, out)
    got = m.group(1) if m else None
    if got == expected:
        add("software", "OK", item, expected)
    elif got:
        add("software", "FAIL", item, f"{got} (expected {expected})")
    else:
        add("software", "FAIL", item, f"not runnable (exit {rc}): {out.strip()[:160]}")


def exists_check(section, item, path, fail=True, what="missing"):
    p = Path(path)
    if p.exists():
        add(section, "OK", item, str(p))
        return True
    add(section, "FAIL" if fail else "WARN", item, f"{what}: {p}")
    return False


def check_software():
    v = version_check
    v("bowtie2", ["bowtie2", "--version"], r"version (\S+)", "2.3.5.1")
    v("samtools (/usr/local/bin)", ["/usr/local/bin/samtools", "--version"], r"samtools (\S+)", "1.17")
    v("bedtools", ["bedtools", "--version"], r"v(\S+)", "2.27.1")
    v("bamtools", ["bamtools", "--version"], r"bamtools (\d\S*)", "2.5.1")
    v("MACS2", ["macs2", "--version"], r"macs2 (\S+)", "2.2.9.1")
    v("STAR", [str(TOOLS / "bin/STAR"), "--version"], r"(\S+)", "2.7.11b")
    v("RSEM", [str(TOOLS / "bin/rsem-calculate-expression"), "--version"], r"RSEM v(\S+)", "1.3.1")
    v("Trim Galore", [str(TOOLS / "bin/trim_galore"), "--version"], r"version (\S+)", "0.6.11")
    v("FastQC", ["fastqc", "--version"], r"FastQC v(\S+)", "0.11.9")
    v("cutadapt", ["cutadapt", "--version"], r"(?m)^(\d[\d.]*)\s*$", "2.8")
    v("Java", ["java", "-version"], r'version "(\d+)', "17")
    v("deepTools (system, plotHeatmap)", ["/usr/bin/plotHeatmap", "--version"], r"plotHeatmap (\S+)", "3.3.2")
    v("deepTools (/home/ai/miniconda3)", ["/home/ai/miniconda3/bin/bamCoverage", "--version"],
      r"bamCoverage (\S+)", "3.5.6")
    v("pyGenomeTracks", ["/home/ai/.local/bin/pyGenomeTracks", "--version"], r"(?m)^(\d[\d.]*)\s*$", "3.9")
    v("Python 2 (ROSE)", ["/home/ai/miniconda3/envs/rose/bin/python2", "--version"], r"Python (\S+)", "2.7.18")
    v("Python 3 (system)", ["/usr/bin/python3", "--version"], r"Python (\S+)", "3.8.10")
    v("fasterq-dump", ["/BIO1/sratoolkit.3.1.1-ubuntu64/bin/fasterq-dump", "--version"],
      r"fasterq-dump : (\S+)", "3.1.1")
    v("GIGGLE", [str(AGENT / "bin/giggle/bin/giggle")], r"giggle, v(\S+)", "0.6.3")
    v("R", ["Rscript", "--version"], r"version (\S+)", "4.3.3")
    exists_check("software", "Picard jar", "/BIO1/picard.jar")
    exists_check("software", "tabix / bgzip", shutil.which("tabix") or "/usr/bin/tabix")

    # HOMER, GIGGLE, ROSE, DAStk at the host paths
    cfg = TOOLS / "homer/config.txt"
    if cfg.exists() and re.search(r"^homer\tv5\.1\t", cfg.read_text(), re.M):
        add("software", "OK", "HOMER", "v5.1")
    else:
        add("software", "FAIL", "HOMER", f"v5.1 not registered in {cfg}")
    exists_check("software", "HOMER homer2", TOOLS / "homer/bin/homer2")
    for org in ("human", "mouse"):
        ok = cfg.exists() and re.search(r"^%s\tv7\.0\t" % org, cfg.read_text(), re.M) \
            and any((TOOLS / "homer/data/accession").glob(org + "*"))
        add("software", "OK" if ok else "FAIL", f"HOMER organism {org}",
            "v7.0" if ok else "organism package v7.0 not installed")
    rose = TOOLS / "ROSE/ROSE_main.py"
    if rose.exists() and "mapGFFParallel" in rose.read_text(errors="replace"):
        add("software", "OK", "ROSE", "Barski-lab e3296fe + mrag_rose.patch")
    else:
        add("software", "FAIL", "ROSE", f"patched ROSE_main.py not found at {rose}")
    exists_check("software", "ROSE_stitchTable.py", TOOLS / "ROSE/ROSE_stitchTable.py")
    exists_check("software", "DAStk", TOOLS / "DAStk/DAStk/process_atac.py")

    # R packages
    expected = {"DESeq2": "1.42.1", "DiffBind": "3.12.0", "BiocParallel": "1.36.0",
                "limma": "3.58.1", "edgeR": "4.0.16", "org.Hs.eg.db": "3.18.0",
                "rtracklayer": "1.62.0", "GenomicRanges": "1.54.1", "optparse": "1.8.2",
                "pheatmap": "1.0.13", "ggplot2": "4.0.3", "ggrepel": "0.9.8",
                "RColorBrewer": "1.1-3", "gplots": "3.2.0", "dplyr": "1.2.1", "readr": "2.2.0"}
    expr = ("for (p in c(%s)) cat(p, tryCatch(as.character(packageVersion(p)), "
            "error=function(e) 'MISSING'), '\\n')") % ",".join('"%s"' % p for p in expected)
    rc, out = run(["Rscript", "-e", expr], timeout=300)
    got = dict(l.split()[:2] for l in out.splitlines() if len(l.split()) >= 2)
    for p, want in expected.items():
        have = got.get(p, "MISSING")
        same = have.replace("-", ".") == want.replace("-", ".")   # R prints 1.1-3 as 1.1.3
        add("software", "OK" if same else "FAIL", f"R {p}",
            want if same else f"{have} (expected {want})")

    # Python environments
    code = ("import importlib.metadata as m, sys\n"
            "for n in sys.argv[1:]:\n"
            "    try: print(n, m.version(n))\n"
            "    except Exception: print(n, 'MISSING')\n")
    want_main = {"mcp": "1.27.1", "fastmcp": "3.3.1", "pandas": "2.3.3", "numpy": "2.4.6",
                 "pydeseq2": "0.5.4", "gseapy": "1.2.1", "qdrant-client": "1.18.0",
                 "sentence-transformers": "5.5.1", "torch": "2.10.0", "mrag-orchestrator": "0.1.0"}
    rc, out = run([str(PAPER_QA), "-c", code, *want_main])
    have = dict(l.split()[:2] for l in out.splitlines() if len(l.split()) >= 2)
    for n, want in want_main.items():
        h = have.get(n, "MISSING")
        add("software", "OK" if h == want else "FAIL", f"paper_qa {n}",
            want if h == want else f"{h} (expected {want})")
    rc, out = run([str(AG_PY), "-c", code, "alphagenome", "alphagenome-client"])
    h = dict(l.split()[:2] for l in out.splitlines() if len(l.split()) >= 2).get("alphagenome")
    add("software", "OK" if h == "0.6.1" else "FAIL", "AlphaGenome SDK",
        "0.6.1" if h == "0.6.1" else f"{h} (expected 0.6.1)")

    # The MCP layer: the in-memory transport's pinned mcp source, and every stage-tool register
    # function the runner uses, built the way a run builds them.
    probe = (
        "import sys; sys.path.insert(0, '/BIO1/MRAG/Agent/orchestrator/src')\n"
        "from mrag_orchestrator import tool_transport as t\n"
        "assert t.handle_message_source_sha256() == t._HANDLE_MESSAGE_SHA256, 'mcp source hash differs'\n"
        "from mrag_orchestrator.nodes import _stage_tools as s\n"
        "n = 0\n"
        "for k in s.REGISTERS:\n"
        "    n += len(s.tools(k))\n"
        "print('stage tools', len(s.REGISTERS), n)\n")
    rc, out = run([str(PAPER_QA), "-c", probe], timeout=300)
    m = re.search(r"stage tools (\d+) (\d+)", out)
    add("software", "OK" if rc == 0 and m else "FAIL", "MCP transport + stage tools",
        f"{m.group(1)} register functions, {m.group(2)} tools" if m else out.strip()[-300:])
    exists_check("software", "Corgi source (Section 13 track list)",
                 AGENT / "libs/corgi_client/corgi/corgi/constants.py")
    rc, out = run(["mrag", "--help"])
    add("software", "OK" if rc == 0 else "FAIL", "mrag CLI", "mrag --help" if rc == 0 else out[-200:])

    if CORGI_PY.exists():
        rc, out = run([str(CORGI_PY), "-c", code, "torch", "flash_attn", "corgi"])
        have = dict(l.split()[:2] for l in out.splitlines() if len(l.split()) >= 2)
        ok = have.get("torch", "").startswith("2.6.0") and have.get("flash_attn") == "2.7.4.post1" \
            and have.get("corgi", "MISSING") != "MISSING"
        add("software", "OK" if ok else "FAIL", "Corgi environment",
            "torch %s, flash-attn %s, corgi %s" % (have.get("torch"), have.get("flash_attn"),
                                                    have.get("corgi")))


def check_data(require):
    sev = require
    hg38 = [
        ("ATAC_hg38 genome FASTA", REF / "ATAC_hg38/hg38.fa"),
        ("ATAC_hg38 FASTA index (pre-built)", REF / "ATAC_hg38/hg38.fa.fai"),
        ("ATAC_hg38 chrNameLength.txt", REF / "ATAC_hg38/chrNameLength.txt"),
        ("ATAC_hg38 bowtie2 index", REF / "ATAC_hg38/hg38.1.bt2"),
        ("ATAC_hg38 blacklist", REF / "ATAC_hg38/GRCh38_unified_blacklist.bed"),
        ("ATAC_hg38 refGene GTF", REF / "ATAC_hg38/hg38.refGene.gtf"),
        ("ATAC_hg38 Ensembl 104 GTF", REF / "ATAC_hg38/Homo_sapiens.GRCh38.104.gtf"),
        ("ATAC_hg38 DAStk motif BEDs", REF / "ATAC_hg38/grch38_motifs"),
        ("ATAC_hg38 DAStk display motif BEDs", REF / "ATAC_hg38/grch38_motifs_refill"),
        ("RNA_hg38 STAR index", REF / "RNA_hg38/SA"),
        ("RNA_hg38 STAR genome", REF / "RNA_hg38/Genome"),
        ("RNA_hg38 gene annotation", REF / "RNA_hg38/gene_annotation.tsv"),
        ("RNA_hg38 GENCODE GTF (bgzipped)", REF / "RNA_hg38/gencode.v34.pc_lncRNA.sorted.gtf.gz"),
        ("RNA_hg38 RSEM reference", REF / "RNA_hg38/GRCh38.ti"),
        ("RNA_hg38 tx2gene", REF / "RNA_hg38/tx2gene.v34.tsv"),
        ("RNA_hg38 tabix GTF", REF / "RNA_hg38/gencode.v34.pc_lncRNA.sorted.gtf.gz.tbi"),
        ("HOMER motif library", REF / "combined_v12_jaspar.motif"),
        ("HOMER genome hg38", TOOLS / "homer/data/genomes/hg38"),
        ("GIGGLE index hg38", REF / "cistrome/giggle_index_hg38_tf"),
        ("GIGGLE GSM->factor map", REF / "cistrome/gsm_factor_map.tsv"),
        ("ROSE annotation hg38", TOOLS / "ROSE/annotation/hg38_refseq.ucsc"),
        ("NCBI gene_info", Path("/BIO1/MRAG/MD_check/Homo_sapiens.gene_info.gz")),
        ("JASPAR 2024 MEME (Section 13)",
         REF / "corgi/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"),
    ]
    for item, p in hg38:
        exists_check("data", item, p, fail=sev)
    optional = [
        ("mm10 references (mouse runs)", REF / "ATAC_mm10/mm10.fa"),
        ("orthology tables (mouse runs)", REF / "orthology/mouse_human_orthologs.tsv"),
        ("mm10 HOMER genome (mouse runs)", TOOLS / "homer/data/genomes/mm10"),
        ("mm10 GIGGLE index (mouse runs)", REF / "cistrome/giggle_index_mm10_tf"),
        ("ROSE annotation mm10 (mouse runs)", TOOLS / "ROSE/annotation/mm10_refseq.ucsc"),
        ("Corgi checkpoint (Corgi image)", REF / "corgi/corgi_model.pt"),
        ("Corgi expression contexts (Corgi image)", REF / "corgi/expr_vectors.npy"),
    ]
    for item, p in optional:
        exists_check("data", item, p, fail=False, what="not mounted (optional)")
    exists_check("data", "literature index (target evidence)", AGENT / "libs/paperqa/qdrant",
                 fail=sev, what="not mounted")
    hg = TOOLS / "homer/data/genomes/hg38"
    if hg.exists():
        add("data", "OK" if os.access(hg, os.W_OK) else "WARN", "writable HOMER genome hg38",
            "" if os.access(hg, os.W_OK) else "HOMER cannot write preparsed/ files here")
    for d in (AGENT / "orchestrator/webui/runs", AGENT / "cache", AGENT / "run",
              Path("/BIO1/MRAG/scratch"), Path(os.environ.get("TMPDIR", "/tmp"))):
        add("data", "OK" if os.access(d, os.W_OK) else "FAIL", f"writable {d}",
            "" if os.access(d, os.W_OK) else "not writable by this user")


def check_services():
    models = {11500: ("report LLM", os.environ.get("MRAG_MODEL", "batiai/qwen3.6-27b:q6")),
              11501: ("scorer LLM", os.environ.get("MRAG_SCORE_MODEL", "qwen3.8:27b-q8_0"))}
    for port, (role, model) in models.items():
        item = f"{role} 127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=5) as r:
                names = {m.get("name") for m in json.load(r).get("models", [])}
        except Exception as e:   # refused, reset by the forwarder, timeout, bad JSON
            add("services", "WARN", item, "no Ollama server answering (%s); start it with "
                "`docker compose --profile llm up -d` (DOCKER.md)" % type(e).__name__)
            continue
        add("services", "OK" if model in names else "WARN", item,
            f"{model} available" if model in names else f"server up, but {model} is not pulled")
    rc, out = run(["nvidia-smi", "-L"])
    add("services", "OK" if rc == 0 else "WARN", "GPU",
        out.strip().splitlines()[0] if rc == 0 and out.strip() else
        "no GPU visible (literature-scored runs need one: use mrag-gpu)")
    if rc == 0:
        rc2, out2 = run([str(PAPER_QA), "-c", "import torch; print(torch.cuda.is_available())"])
        cuda = rc2 == 0 and out2.strip().endswith("True")
        add("services", "OK" if cuda else "FAIL", "CUDA in the main environment",
            "torch sees the GPU" if cuda else "torch cannot use the GPU: " + out2.strip()[-160:])
    key = os.environ.get("ALPHAGENOME_API_KEY") or Path(
        os.environ.get("ALPHAGENOME_KEY_FILE", "/BIO1/MRAG/secrets/.alphagenome_key")).exists()
    add("services", "OK" if key else "WARN", "AlphaGenome API key",
        "set" if key else "not set (Section 13 AlphaGenome arm needs it)")
    ncbi_env = Path(os.environ.get("MRAG_NCBI_ENV", str(Path.home() / ".config/mrag/ncbi.env")))
    try:
        in_file = "NCBI_API_KEY=" in ncbi_env.read_text()
    except OSError:
        in_file = False
    ncbi = bool(os.environ.get("NCBI_API_KEY")) or in_file
    add("services", "OK" if ncbi else "WARN", "NCBI API key",
        "set" if ncbi else "not set (NCBI allows 3 requests/s without it)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--software", action="store_true", help="check software only")
    ap.add_argument("--require-data", action="store_true",
                    help="fail (not warn) when hg38 data or the literature index is missing")
    a = ap.parse_args()
    check_software()
    if not a.software:
        check_data(a.require_data)
        check_services()
    w = max(len(r[2]) for r in results)
    section = None
    for sec, status, item, detail in results:
        if sec != section:
            print(f"\n[{sec}]")
            section = sec
        print(f"  {status:<4}  {item:<{w}}  {detail}")
    fails = sum(1 for r in results if r[1] == "FAIL")
    warns = sum(1 for r in results if r[1] == "WARN")
    print(f"\n{len(results)} checks: {fails} failed, {warns} warnings")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
