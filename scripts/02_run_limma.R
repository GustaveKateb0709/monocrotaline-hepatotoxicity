# Gene-level differential expression with limma after expression-based probe collapsing.
# Usage: Rscript 02_run_limma.R <work_root_containing_matrices_metadata>
args <- commandArgs(trailingOnly = TRUE)
root <- args[1]
suppressPackageStartupMessages({ library(limma) })

rules <- c("maxmean", "maxiqr", "avereps")
datasets <- c("rat_liver_single", "rat_liver_repeat", "rat_kidney_single",
              "rat_kidney_repeat", "rat_invitro", "human_invitro")
invitro <- c("rat_invitro", "human_invitro")

for (rule in rules) {
  out_dir <- file.path(root, "results", paste0("limma_", rule))
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  for (key in datasets) {
    mdir <- file.path(root, "matrices", rule)
    tmp <- read.csv(file.path(mdir, paste0(key, "_gene_expr.csv")), row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
    expr <- data.matrix(tmp)
    rmap <- read.csv(file.path(mdir, paste0(key, "_gene_index_map.csv")), colClasses = "character", check.names = FALSE)
    meta <- read.csv(file.path(root, "metadata", paste0(key, "_sample_metadata.csv")), colClasses = "character", check.names = FALSE)
    idx <- match(colnames(expr), as.character(meta$BARCODE))
    stopifnot(!any(is.na(idx)))
    a <- meta[idx, ]
    sym_map <- setNames(as.character(rmap$symbol), as.character(rmap$row_id))
    probe_map <- setNames(as.character(rmap$selected_probe), as.character(rmap$row_id))
    dose <- trimws(a$DOSE_LEVEL); period <- trimws(a$SACRI_PERIOD); indiv <- trimws(a$INDIVIDUAL_ID)
    dose_rank <- c(Control = 0, Low = 1, Middle = 2, High = 3)
    periods <- unique(period)[order(as.numeric(gsub("[^0-9.]", "", unique(period))))]
    all_res <- list()
    for (per in periods) {
      sel <- period == per
      ctrl <- which(sel & dose == "Control")
      if (length(ctrl) < 2) next
      for (dz in c("Low", "Middle", "High")) {
        trt <- which(sel & dose == dz)
        if (length(trt) < 2) next
        sub <- expr[, c(ctrl, trt), drop = FALSE]
        g <- factor(c(rep("Control", length(ctrl)), rep(dz, length(trt))), levels = c("Control", dz))
        if (key %in% invitro) {
          iv <- factor(c(indiv[ctrl], indiv[trt]))
          design <- model.matrix(~ iv + g)
          fit <- eBayes(lmFit(sub, design))
          tt <- topTable(fit, coef = tail(colnames(design), 1), number = Inf, sort.by = "P")
          an_name <- "dose_vs_control_paired"
        } else {
          design <- model.matrix(~ g)
          fit <- eBayes(lmFit(sub, design))
          tt <- topTable(fit, coef = 2, number = Inf, sort.by = "P")
          an_name <- "dose_vs_control"
        }
        tt$row_id <- rownames(tt); tt$analysis <- an_name; tt$dose <- dz; tt$period <- per
        tt$n_ctrl <- length(ctrl); tt$n_trt <- length(trt)
        all_res[[paste(dz, per, dz)]] <- tt
      }
      trt_all <- which(sel & dose %in% c("Low", "Middle", "High"))
      if (length(trt_all) >= 4 && length(unique(dose_rank[dose[trt_all]])) >= 3) {
        sub <- expr[, trt_all, drop = FALSE]; dr <- as.numeric(dose_rank[dose[trt_all]])
        if (key %in% invitro) {
          iv <- factor(indiv[trt_all]); design <- model.matrix(~ iv + dr)
          fit <- eBayes(lmFit(sub, design)); tt <- topTable(fit, coef = "dr", number = Inf, sort.by = "P")
          an_name <- "dose_trend_paired"
        } else {
          design <- model.matrix(~ dr); fit <- eBayes(lmFit(sub, design)); tt <- topTable(fit, coef = "dr", number = Inf, sort.by = "P")
          an_name <- "dose_trend"
        }
        tt$row_id <- rownames(tt); tt$analysis <- an_name; tt$dose <- "trend"; tt$period <- per
        tt$n_ctrl <- 0; tt$n_trt <- length(trt_all)
        all_res[[paste("trend", per)]] <- tt
      }
    }
    res <- do.call(rbind, all_res)
    res$symbol_original <- sym_map[res$row_id]
    res$symbol_upper <- toupper(res$symbol_original)
    res$selected_probe <- probe_map[res$row_id]
    keep_cols <- c("row_id", "symbol_original", "symbol_upper", "selected_probe", "analysis", "dose", "period",
                   "n_ctrl", "n_trt", "logFC", "AveExpr", "t", "P.Value", "adj.P.Val", "B")
    write.table(res[, keep_cols], file.path(out_dir, paste0(key, "_limma_genes.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
  }
}
