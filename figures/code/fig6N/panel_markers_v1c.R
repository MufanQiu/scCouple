# Step of the figure replay (figures/README.md).
# Fig. 6: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig6N/panels"); NAME <- Sys.getenv("M_NAME", "fig6N_markers_v1c")
M <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig6N_newchain/markers.csv"), stringsAsFactors = FALSE)
CL <- c("Undifferentiated", "Neutrophil", "Monocyte", "Baso/Mast/Eos", "Meg/Erythroid")
GRP <- c(progenitor = "Undifferentiated", neutrophil = "Neutrophil", monocyte = "Monocyte", "basophil and mast" = "Baso/Mast/Eos",
         "megakaryocyte and erythroid" = "Meg/Erythroid")
M$gcls <- GRP[M$group]
genes <- unique(M$gene[order(match(M$gcls, CL))]); gg <- sapply(genes, function(g) M$gcls[M$gene == g][1])
gate("19 genes, 5 fates", c(length(genes), length(unique(M$cls))), c(19, 5))
top <- function(col) sapply(genes, function(g) M$cls[M$gene == g][which.max(M[[col]][M$gene == g])])
gate("every gene peaks in the same fate in observed and generated cells", sum(top("observed") == top("round2")), 19)
gate("log-scale Pearson over gene-fate pairs (2 decimals)", round(cor(log1p(M$observed), log1p(M$round2)), 2), 0.98)

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- 180; FN_R <- 0.3 + max(tw(CL, FM)); X0 <- FN_R + 1.6; GG <- 1.6
ng <- length(genes); gi <- match(gg, CL); CW <- (W - 0.3 - X0 - GG * (length(CL) - 1)) / ng
XC <- X0 + (seq_len(ng) - 0.5) * CW + (gi - 1) * GG
DMAX <- 2.5; dmm <- function(v) 0.35 + (DMAX - 0.35) * sqrt(pmax(v, 0)); SZ <- function(d) d / 0.753
YGL <- -2.2; YBR <- YGL - 0.5; YGN <- YBR - 0.6 - 1.75 * SC; PT <- YGN - 0.6; RP <- 3.5   # text sits above its baseline (vjust 0)
gate("gene names below the bracket ticks", YGN + 1.75 * SC < YBR - 0.45, TRUE)
YR <- PT - (seq_along(CL) - 0.5) * RP; PB <- PT - length(CL) * RP; YK <- PB - 1.6 * SC; Y0 <- YK - 1.3 * SC
gate("two dots per cell clear of the neighbouring column", CW - 2 * 1.45 - DMAX >= 0.6, TRUE)
gate("gene names fit their columns", max(tw(genes, FT, "italic")) <= CW - 0.4, TRUE)
PST <- 0.35 / (ggplot2::.stroke / 2 * 0.75); OB <- COL$ref_line
g <- ggplot()
for (k in seq_len(nrow(M))) {
  i <- match(M$gene[k], genes); j <- match(M$cls[k], CL)
  g <- g + annotate("point", x = XC[i] - 1.45, y = YR[j], shape = 21, size = SZ(dmm(M$observed_scaled[k])), fill = OB, colour = rim62(OB), stroke = PST) +
           annotate("point", x = XC[i] + 1.45, y = YR[j], shape = 21, size = SZ(dmm(M$round2_scaled[k])), fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST)
}
g <- g + txt(FN_R, YR, CL, size = FM, hjust = 1) + txt(XC, YGN, genes, size = FT, vjust = 0, fontface = "italic")
for (c in CL) {                                                                # group brackets with the fate's name, scanpy style
  xs <- XC[gg == c]; x0 <- min(xs) - CW / 2 + 0.3; x1 <- max(xs) + CW / 2 - 0.3
  g <- g + annotate("segment", x = x0, xend = x1, y = YBR, yend = YBR, linewidth = lw(0.4), colour = INK) +
           annotate("segment", x = c(x0, x1), xend = c(x0, x1), y = YBR, yend = YBR - 0.45, linewidth = lw(0.4), colour = INK) +
           txt((x0 + x1) / 2, YGL, c, size = FT, vjust = 0)
}
gl <- sapply(CL, function(c) { xs <- XC[gg == c]; c((min(xs) + max(xs)) / 2 - tw(c, FT) / 2, (min(xs) + max(xs)) / 2 + tw(c, FT) / 2) })
gate("group names do not touch", all(gl[1, -1] - gl[2, -length(CL)] >= 0.8), TRUE)
# key on one line under the plot, centred on the dots: the two kinds of cells, then three sizes
k1 <- "Observed cells"; k2 <- "Chreode (round 2)"; k3 <- "Mean expression, scaled per gene"; lv <- c(0.25, 0.5, 1); GK <- 0.6; GI <- 2.6
parts <- tw(k1, FK) + tw(k2, FK) + tw(k3, FK) + sum(tw(sprintf("%g", lv), FK)) + 2 * (DMAX + GK) + sum(dmm(lv) + GK) + 5 * GI
kx <- (X0 + max(XC) + CW / 2) / 2 - parts / 2
g <- g + annotate("point", x = kx + DMAX / 2, y = YK, shape = 21, size = SZ(DMAX * 0.8), fill = OB, colour = rim62(OB), stroke = PST) +
         txt(kx + DMAX + GK, YK, k1, size = FK, hjust = 0); kx <- kx + DMAX + GK + tw(k1, FK) + GI
g <- g + annotate("point", x = kx + DMAX / 2, y = YK, shape = 21, size = SZ(DMAX * 0.8), fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST) +
         txt(kx + DMAX + GK, YK, k2, size = FK, hjust = 0); kx <- kx + DMAX + GK + tw(k2, FK) + 2 * GI
g <- g + txt(kx, YK, k3, size = FK, hjust = 0); kx <- kx + tw(k3, FK) + GI
for (v in lv) {
  g <- g + annotate("point", x = kx + dmm(v) / 2, y = YK, shape = 21, size = SZ(dmm(v)), fill = "#FFFFFF", colour = rim62(OB), stroke = PST) +
           txt(kx + dmm(v) + GK, YK, sprintf("%g", v), size = FK, hjust = 0)
  kx <- kx + dmm(v) + GK + tw(sprintf("%g", v), FK) + GI
}
gate("key inside the panel", kx - GI <= W - 0.3, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f column %.2f\n", W, -Y0, CW))
