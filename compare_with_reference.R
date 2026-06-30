#!/usr/bin/env Rscript
# ---------------------------------------------------------------------------
# compare_with_reference.R
#
# One-time check: compare the CSVs produced by build_monopsony_datasets.R
# (in output_R/) against the reference copies in Reference_data_temp/.
#
# Value-based and order-independent (rows aligned by group_id). Numeric columns
# compared with tolerance 1e-6; character columns compared exactly, with a
# breakdown of how many diffs are "quote-only" (CSV-escaping, same text).
#
#   Rscript DubeMonopsony_DataPreparation/compare_with_reference.R
# ---------------------------------------------------------------------------

suppressMessages({
  library(readr)
  library(stringr)
})

JEL     <- "/Users/kahrens/MyProjects/JEL"
OUT_DIR <- file.path(JEL, "DubeMonopsony_DataPreparation", "output_R")
REF_DIR <- file.path(JEL, "Reference_data_temp")

msg <- function(...) cat(sprintf(...), "\n")

read_chr <- function(p)
  read_delim(p, delim = ";", col_types = cols(.default = col_character()),
             na = character(), trim_ws = FALSE, show_col_types = FALSE, progress = FALSE)

is_num_col <- function(v) {
  vv <- v[v != ""]
  length(vv) > 0 && !any(is.na(suppressWarnings(as.numeric(vv))))
}

compare_csv <- function(file, key) {
  gen_path <- file.path(OUT_DIR, file); ref_path <- file.path(REF_DIR, file)
  if (!file.exists(gen_path)) { msg("[%s] generated file missing -- run build_monopsony_datasets.R first", file); return(invisible()) }
  if (!file.exists(ref_path)) { msg("[%s] reference missing -- skipped", file); return(invisible()) }
  g <- read_chr(gen_path); r <- read_chr(ref_path)

  msg("\n--- %s ---", file)
  msg("  dim  generated = %d x %d | reference = %d x %d", nrow(g), ncol(g), nrow(r), ncol(r))
  if (identical(names(g), names(r))) msg("  column names + order: IDENTICAL (%d cols)", ncol(g))
  else msg("  COLUMN NAMES DIFFER. only gen: %s | only ref: %s",
           paste(setdiff(names(g), names(r)), collapse = ","),
           paste(setdiff(names(r), names(g)), collapse = ","))

  if (!setequal(g[[key]], r[[key]]) || nrow(g) != nrow(r)) {
    msg("  KEY SET / ROW COUNT differ -- cannot align; stopping value compare."); return(invisible())
  }
  g <- g[match(r[[key]], g[[key]]), , drop = FALSE]      # align gen to ref key order
  msg("  key '%s' sets equal: TRUE", key)

  common <- intersect(names(g), names(r)); mism <- character(0)
  for (col in setdiff(common, key)) {
    a <- g[[col]]; b <- r[[col]]
    if (is_num_col(a) && is_num_col(b)) {
      an <- suppressWarnings(as.numeric(a)); bn <- suppressWarnings(as.numeric(b))
      d  <- abs(an - bn)
      bad <- which((is.na(an) != is.na(bn)) | (is.finite(d) & d > 1e-6 * pmax(1, abs(bn))))
      if (length(bad)) mism <- c(mism, sprintf("%s(%d, maxdiff=%.3g)", col, length(bad), max(d, na.rm = TRUE)))
    } else {
      bad <- which(a != b)
      if (length(bad)) {
        nq <- sum(str_replace_all(a[bad], '"', "") != str_replace_all(b[bad], '"', ""))
        mism <- c(mism, sprintf("%s(%d; %d real, %d quote-only)", col, length(bad), nq, length(bad) - nq))
      }
    }
  }
  if (length(mism) == 0) msg("  VALUES: all %d compared columns match. PASS", length(common) - 1)
  else msg("  VALUES: mismatches in %d column(s): %s", length(mism), paste(mism, collapse = ", "))
}

msg("===== Comparison: %s  vs  %s =====", OUT_DIR, REF_DIR)
compare_csv("Monopsony_cleaned.csv",     key = "group_id")
compare_csv("Monopsony_cleaned_all.csv", key = "group_id")
