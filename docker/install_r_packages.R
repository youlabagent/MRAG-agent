# R packages for MRAG, at the versions of the original host (R 4.3.3, Bioconductor 3.18).
#
# CRAN packages come from a dated Posit Package Manager snapshot (2026-05-01), whose versions match
# the host for every package MRAG loads except gplots, which is then pinned to the host's 3.2.0.
# Bioconductor 3.18 is a frozen release, so its versions are fixed by the release itself.
# The script stops if any version differs from the expected one.

snapshot <- Sys.getenv("MRAG_CRAN_SNAPSHOT", "https://packagemanager.posit.co/cran/2026-05-01")
options(repos = c(CRAN = snapshot), Ncpus = max(1L, parallel::detectCores() - 1L),
        timeout = 600)
lib <- .libPaths()[1]

install.packages(c("BiocManager", "remotes"), lib = lib)
BiocManager::install(version = "3.18", ask = FALSE, update = FALSE)

cran <- c("optparse", "pheatmap", "ggplot2", "ggrepel", "RColorBrewer", "dplyr", "readr")
install.packages(cran, lib = lib)
remotes::install_version("gplots", version = "3.2.0", repos = snapshot, upgrade = "never",
                         lib = lib)

bioc <- c("DESeq2", "DiffBind", "BiocParallel", "limma", "edgeR", "org.Hs.eg.db",
          "rtracklayer", "GenomicRanges")
BiocManager::install(bioc, ask = FALSE, update = FALSE, lib = lib)

expected <- c(
  DESeq2 = "1.42.1", DiffBind = "3.12.0", BiocParallel = "1.36.0", limma = "3.58.1",
  edgeR = "4.0.16", org.Hs.eg.db = "3.18.0", rtracklayer = "1.62.0", GenomicRanges = "1.54.1",
  optparse = "1.8.2", pheatmap = "1.0.13", ggplot2 = "4.0.3", ggrepel = "0.9.8",
  RColorBrewer = "1.1-3", gplots = "3.2.0", dplyr = "1.2.1", readr = "2.2.0"
)
got <- vapply(names(expected), function(p) {
  v <- tryCatch(as.character(packageVersion(p)), error = function(e) NA_character_)
  if (is.na(v)) "MISSING" else v
}, character(1))
# Compare as package versions: R reports "1.1-3" as "1.1.3".
bad <- vapply(names(expected), function(p) {
  got[[p]] == "MISSING" || package_version(got[[p]]) != package_version(expected[[p]])
}, logical(1))
for (p in names(expected)) cat(sprintf("%-14s %-10s %s\n", p, got[[p]],
                                       if (bad[[p]]) paste("EXPECTED", expected[[p]]) else "ok"))
if (any(bad)) stop("R package versions differ from the original host: ",
                   paste(names(expected)[bad], collapse = ", "))
