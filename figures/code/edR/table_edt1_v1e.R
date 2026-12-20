# Step of the figure replay (figures/README.md).
# Extended Data Table 1: draws a panel.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("A_NAME", "edt1_v1e")
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$ed_table1
DD <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR")
rd <- function(f) { x <- read.csv(file.path(DD, f), stringsAsFactors = FALSE, check.names = FALSE, na.strings = "")
  for (j in names(x)) if (is.character(x[[j]])) x[[j]][is.na(x[[j]])] <- ""; x }
P <- rd("edt1_v1b_pretrain.csv"); EV <- rd("edt1_v1b_eval.csv"); FA <- rd("edt1_v1b_fate.csv")
vv <- function(n) n$value
E <- V$encoder_corpus; Y <- V$dynamics_corpus
# ---------- gates: every printed number against values.json ----------
lab <- function(k) if (k == "tome-mouse") "TOME" else if (k == "eval:Weinreb_2020") "LARRY" else gsub("_", " ", sub("^.*:", "", k))
TR <- E$train_cells_per_leaf; keys <- names(TR); names(keys) <- sapply(keys, lab)
NC <- c("enc_train", "enc_val", "dyn_train", "dyn_val", "time_pairs")
it <- P[P$kind == "item", ]
gate("23 dataset rows", nrow(it), 23)
for (i in seq_len(nrow(it))) { k <- keys[[it$label[i]]]
  ev <- if (!is.null(E$val_cells_per_leaf[[k]])) vv(E$val_cells_per_leaf[[k]]) else if (!is.null(E$valx_cells_per_leaf[[k]])) vv(E$valx_cells_per_leaf[[k]]) else NA
  dy <- Y$leaves[[k]]
  want <- c(vv(TR[[k]]), ev, if (is.null(dy)) rep(NA, 3) else c(vv(dy$train), vv(dy$val), if (!is.null(dy$transitions_kept_by_cap)) vv(dy$transitions_kept_by_cap) else vv(dy$transitions)))
  got <- unlist(it[i, NC]); gate(sprintf("%s = values.json", it$label[i]), identical(unname(is.na(got)), is.na(want)) && all(got[!is.na(got)] == want[!is.na(want)]), TRUE) }
grp <- cumsum(P$kind == "group")
for (gi in 1:3) { g <- P[grp == gi & P$kind == "group", ]; m <- P[grp == gi & P$kind == "item", ]
  for (j in NC) { s <- if (all(is.na(m[[j]]))) NA else sum(m[[j]], na.rm = TRUE); gate(sprintf("%s %s = sum of its rows", g$label, j), identical(is.na(g[[j]]), is.na(s)) && (is.na(s) || g[[j]] == s), TRUE) } }
TT <- P[P$kind == "total", ]
gate("total encoder training cells = train_cells", TT$enc_train, vv(E$train_cells))
gate("total encoder validation cells = val_cells + valx_cells", TT$enc_val, vv(E$val_cells) + vv(E$valx_cells))
gate("total dynamics training cells = sum of leaves", TT$dyn_train, sum(sapply(Y$leaves, function(l) vv(l$train))))
gate("total dynamics validation cells = sum of leaves", TT$dyn_val, sum(sapply(Y$leaves, function(l) vv(l$val))))
gate("total time pairs = transitions_after_cap", TT$time_pairs, vv(Y$transitions_after_cap))
for (j in NC) gate(sprintf("total %s = sum of groups", j), TT[[j]], sum(P[P$kind == "group", j], na.rm = TRUE))
tsplit <- function(node, d) sapply(c("train", "val", "test"), function(s) vv(node[[d]][[s]]))
evrows <- function(title) { i0 <- which(EV$label == title); i1 <- which(EV$kind == "all" & seq_len(nrow(EV)) > i0)[1]; EV[(i0 + 1):i1, ] }
for (st in list(list("LARRY, mouse haematopoietic progenitors in culture", V$weinreb$cells_by_day_and_split),
                list("CellTag-multi, mouse fibroblasts to endoderm progenitors", V$celltag_multi$cells_by_day_and_split))) {
  r <- evrows(st[[1]]); ds <- names(st[[2]])[order(as.numeric(names(st[[2]])))]
  for (q in seq_along(ds)) { x <- tsplit(st[[2]], ds[q]); gate(sprintf("%s day %s = values.json", sub(",.*", "", st[[1]]), ds[q]), unlist(r[q, c("train", "val", "test", "total")]), unname(c(x, sum(x)))) }
  A <- r[nrow(r), ]; gate(sprintf("%s all days = sum of days", sub(",.*", "", st[[1]])), unlist(A[, c("train", "val", "test", "total")]), unname(colSums(r[-nrow(r), c("train", "val", "test", "total")]))) }
for (st in list(list("Veres, human stem-cell-derived islets", V$veres), list("ZESTA, zebrafish embryos, Stereo-seq bins", V$zesta))) {
  r <- evrows(st[[1]]); ts <- names(st[[2]]$cells_by_time)[order(as.numeric(names(st[[2]]$cells_by_time)))]
  for (q in seq_along(ts)) gate(sprintf("%s time %s = values.json", sub(",.*", "", st[[1]]), ts[q]), r$total[q], vv(st[[2]]$cells_by_time[[ts[q]]]))
  sp <- sapply(c("train", "val", "test"), function(s) vv(st[[2]]$cells_by_split[[s]]))
  gate(sprintf("%s all = splits", sub(",.*", "", st[[1]])), unlist(r[nrow(r), c("train", "val", "test", "total")]), unname(c(sp, sum(sp))))
  gate(sprintf("%s times sum to the total", sub(",.*", "", st[[1]])), sum(r$total[-nrow(r)]), sum(sp)) }
WN <- V$weinreb; CM <- V$celltag_multi
gate("fate endpoints = values.json", unlist(t(FA[, -1])), unname(c(vv(WN$test_clones$day6), vv(WN$test_sources$day6), vv(WN$calibration_units$day6),
     vv(WN$test_clones$day4), vv(WN$test_sources$day4), vv(WN$calibration_units$day4), vv(CM$test_clones_day21), vv(CM$test_sources_day21), vv(CM$calibration_units))))
CLS <- list(c("LARRY", "Undifferentiated, neutrophil, monocyte, basophil/mast/eosinophil, megakaryocyte/erythroid, lymphoid/dendritic"),
            c("CellTag-multi", "Dead-end, reprogrammed, transition"))
gate("LARRY fate classes: six, as values.json", length(strsplit(CLS[[1]][2], ", ")[[1]]), length(WN$fate_classes))
gate("CellTag-multi fate classes: three, as values.json", length(strsplit(CLS[[2]][2], ", ")[[1]]), length(CM$fate_classes))
mar <- Y$leaves$`scLTdb:Marsolier_2022`; dd <- E$weinreb_deduplication
NOTES <- list(c("", "–, none. hpf, hours post fertilization."),
  c("a", sprintf("Ordered pairs of observed times of one time series with an interval of at most %g days; the cap keeps %d of the %d pairs of Marsolier 2022, which enters with the cells of the days in its pairs (%s of %s pairs in all).",
                 vv(Y$max_transition_days), vv(mar$transitions_kept_by_cap), vv(mar$transitions), fmt_int(vv(Y$transitions_after_cap)), fmt_int(vv(Y$transitions_total)))),
  c("b", "Without barcodes or fate annotations. No evaluation study contributes time pairs, and Veres and ZESTA enter neither corpus."),
  c("c", sprintf("After removing the %s training cells that are technical duplicates of test-split cells or of cells of clones with a test-split source cell (%s before).",
                 fmt_int(vv(dd$removed)), fmt_int(vv(dd$fit_cells_before)))),
  c("d", "Training and validation cells without the cells of clones that have a test-split source cell and without technical duplicates of test-split cells or of those clones’ cells (Methods)."),
  c("e", "Original splits, cell-level (bin-level within each section for ZESTA), counted for the whole study."),
  c("f", "Disjoint from the test clones: clones with a validation-split source cell (LARRY) or 109 training and 38 validation clones (CellTag-multi)."))
gate("footnote f: 109 + 38 = CellTag-multi's calibration clones in the table", 109L + 38L, as.integer(FA[grepl("CellTag-multi", FA$label), 4]))
gate("footnote a: 19 days, 4 of 15, 1,835 of 1,846", grepl("at most 19 days; the cap keeps 4 of the 15 pairs .* \\(1,835 of 1,846 pairs", NOTES[[2]][2]), TRUE)
gate("footnote c: 4,171 and 88,390", grepl("the 4,171 training cells .*\\(88,390 before\\)", NOTES[[4]][2]), TRUE)
gate("footnote c: 88,390 − 4,171 = LARRY's training cells", vv(dd$fit_cells_before) - vv(dd$removed), P$enc_train[P$label == "LARRY"])
# ---------- drawing ----------
ITAL <- 0.4 * SC                                             # italic overhang before a superscript (v1c)
W <- 180; PITCH <- 2.6 * SC; FS <- FT - 1; SUPDY <- 0.75 * SC; IND <- 2.0; DASH <- "–"; GRP <- 0.5
cell <- function(x) if (is.na(x)) DASH else fmt_int(x)
sup <- function(x, y, s) if (!is.na(s) && nzchar(s)) list(txt(x + 0.15, y + SUPDY, s, size = FS, hjust = 0)) else list()
rule <- function(x0, x1, y, col = INK) annotate("segment", x = x0, xend = x1, y = y, yend = y, linewidth = lw_abs(0.3), colour = col)
g <- ggplot(); y <- 0
title <- function(g, y, s, x0 = 0, x1 = W) { g <- g + txt(x0 + 0.3, y - 1.1 * SC, s, size = FT, hjust = 0, vjust = 1); y <- y - 2.6 * SC - 0.2
  list(g = g + rule(x0, x1, y), y = y) }
# block 1: pretraining corpora
RX <- W - 1.3                                                         # right edge of the last column (room for hanging superscripts)
HD <- c("Training cells", "Validation cells", "Training cells", "Validation cells", "Time pairs")
GAPC <- 3.2
cwid <- pmax(tw(HD), sapply(NC, function(j) max(tw(sapply(P[[j]], cell)))))
right <- numeric(5); right[5] <- RX; for (j in 4:1) right[j] <- right[j + 1] - cwid[j + 1] - GAPC
left <- right - cwid
SYSX <- 0.3 + IND + max(tw(it$label)) + 3.0
gate("system column clear of the first number column (at least 2 mm)", SYSX + max(tw(P$system)) + 2 <= left[1], TRUE)
r <- title(g, y, "Pretraining corpora"); g <- r$g; y <- r$y - 0.8
for (sp in list(list("Encoder corpus", 1:2), list("Dynamics corpus", 3:5))) {
  a <- left[min(sp[[2]])]; b <- right[max(sp[[2]])]
  g <- g + txt((a + b) / 2, y, sp[[1]], size = FT, vjust = 1) + rule(a, b, y - 2.4 * SC) }
y <- y - 2.4 * SC - 0.8
g <- g + txt(0.3, y, "Dataset", size = FT, hjust = 0, vjust = 1) + txt(SYSX, y, "System", size = FT, hjust = 0, vjust = 1)
for (j in 1:5) g <- g + txt(right[j], y, HD[j], size = FT, hjust = 1, vjust = 1)
g <- g + sup(right[5], y - 0.55 * SC, "a")
y <- y - 2.2 * SC; g <- g + rule(0, W, y); y <- y - 0.6 - PITCH / 2
for (i in seq_len(nrow(P))) {
  k <- P$kind[i]
  if (k == "group" && i > 1) y <- y - GRP
  if (k == "total") { y <- y - 0.3; g <- g + rule(0, W, y + PITCH / 2, RULE); y <- y - 0.3 }
  fc <- if (k == "group") "italic" else "plain"; lx <- if (k == "item") 0.3 + IND else 0.3
  g <- g + txt(lx, y, P$label[i], size = FT, hjust = 0, fontface = fc) + sup(lx + tw(P$label[i], FT, fc) + if (fc == "italic") ITAL else 0, y, P$label_sup[i])
  if (nzchar(P$system[i])) g <- g + txt(SYSX, y, P$system[i], size = FT, hjust = 0)
  for (j in 1:5) { s <- cell(P[[NC[j]]][i]); g <- g + txt(right[j], y, s, size = FT, hjust = 1, fontface = fc) + sup(right[j], y, P[[paste0("sup_", NC[j])]][i]) }
  y <- y - PITCH }
y <- y + PITCH / 2 - 0.6; g <- g + rule(0, W, y)
# block 2: evaluation studies, two halves
y <- y - 3.4
r <- title(g, y, "Evaluation studies"); g <- r$g; y0 <- r$y
HW <- 86.5; X0 <- c(L = 0, R = W - HW)
EH <- c("Training", "Validation", "Test", "Total"); EC <- c("train", "val", "test", "total")
ecw <- max(tw(c(EH, "122,408"))); egap <- 4.0
eright <- function(x0) { r <- numeric(4); r[4] <- x0 + HW - 1.3; for (j in 3:1) r[j] <- r[j + 1] - ecw - egap; r }
half <- function(g, h, ytop) {
  x0 <- X0[[h]]; er <- eright(x0); y <- ytop - 0.8
  g <- g + txt(x0 + 0.3, y, "Time", size = FT, hjust = 0, vjust = 1)
  for (j in 1:4) g <- g + txt(er[j], y, EH[j], size = FT, hjust = 1, vjust = 1)
  y <- y - 2.2 * SC; g <- g + rule(x0, x0 + HW, y); y <- y - 0.6 - PITCH / 2
  R <- EV[EV$half == h, ]
  for (i in seq_len(nrow(R))) {
    if (R$kind[i] == "group") { if (i > 1) y <- y - GRP
      g <- g + txt(x0 + 0.3, y, R$label[i], size = FT, hjust = 0, fontface = "italic") + sup(x0 + 0.3 + tw(R$label[i], FT, "italic") + ITAL, y, R$sup[i])
      stopifnot(x0 + 0.3 + tw(R$label[i], FT, "italic") + 1.2 <= x0 + HW) }
    else { g <- g + txt(x0 + 0.3 + IND, y, R$label[i], size = FT, hjust = 0)
      for (j in 1:4) { v <- R[[EC[j]]][i]; if (!is.na(v)) g <- g + txt(er[j], y, fmt_int(v), size = FT, hjust = 1) } }
    y <- y - PITCH }
  y <- y + PITCH / 2 - 0.6; list(g = g + rule(x0, x0 + HW, y), y = y, er = er) }
rl <- half(g, "L", y0); g <- rl$g; rr <- half(g, "R", y0); g <- rr$g
gate("left eval columns clear of the labels", 0.3 + IND + max(tw(EV$label[EV$kind != "group"])) + 2 <= rl$er[1] - ecw, TRUE)
gate("halves 7 mm apart", X0[["R"]] - HW >= 7 - 1e-9, TRUE)
# fate endpoints and classes, under the left half
y <- rl$y - 2.6; er <- rl$er[2:4]; g <- g + rule(0, HW, y); y <- y - 0.8
FH2 <- list(c("Test", "clones"), c("Test", "sources"), c("Calibration", "clones"))
for (j in 1:3) g <- g + txt(er[j], y, FH2[[j]][1], size = FT, hjust = 1, vjust = 1) + txt(er[j], y - 2.2 * SC, FH2[[j]][2], size = FT, hjust = 1, vjust = 1)
g <- g + sup(er[3], y - 2.2 * SC - 0.55 * SC, "f") + txt(0.3, y - 2.2 * SC, "Fate endpoint", size = FT, hjust = 0, vjust = 1)
y <- y - 4.4 * SC; g <- g + rule(0, HW, y); y <- y - 0.6 - PITCH / 2
for (i in seq_len(nrow(FA))) { g <- g + txt(0.3 + IND, y, FA$label[i], size = FT, hjust = 0)
  for (j in 1:3) g <- g + txt(er[j], y, fmt_int(FA[i, j + 1]), size = FT, hjust = 1); y <- y - PITCH }
y <- y - GRP; g <- g + txt(0.3, y, "Fate classes", size = FT, hjust = 0, fontface = "italic"); y <- y - PITCH
wrap <- function(s, width, size = FT) { w <- strsplit(s, " ")[[1]]; out <- character(); cur <- ""
  for (q in w) { t <- if (nzchar(cur)) paste(cur, q) else q; if (tw(t, size) <= width) cur <- t else { out <- c(out, cur); cur <- q } }
  c(out, cur) }
CX <- 0.3 + IND + tw("CellTag-multi") + 2.5
for (cl in CLS) { ln <- wrap(cl[2], HW - 0.3 - CX); g <- g + txt(0.3 + IND, y, cl[1], size = FT, hjust = 0)
  for (q in seq_along(ln)) { g <- g + txt(CX, y, ln[q], size = FT, hjust = 0); y <- y - PITCH } }
y <- y + PITCH / 2 - 0.6; g <- g + rule(0, HW, y); ybot <- min(y, rr$y)
# notes at the table's width
y <- ybot - 2.0; NP <- 2.4 * SC; NX <- 1.3
for (n in NOTES) { x <- if (nzchar(n[1])) NX else 0; ln <- wrap(n[2], W - x - 0.3)
  if (nzchar(n[1])) g <- g + txt(0.05, y + SUPDY, n[1], size = FS, hjust = 0)
  for (q in seq_along(ln)) { g <- g + txt(x, y, ln[q], size = FT, hjust = 0); y <- y - NP } }
H <- -(y + NP / 2) + 0.4
gate("page height at most 230 mm", H <= 230, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, -H, 0)
cat(sprintf("W %.1f H %.1f; left half bottom %.1f, right half bottom %.1f\n", W, H, -rl$y, -rr$y))
