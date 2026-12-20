# Step of the figure replay (figures/README.md).
# Extended Data Fig. 7: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edN/edN_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("D_NAME", "edN7_c_v3")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed8_d.csv"), stringsAsFactors = FALSE)
GR <- c("Round 0", "Round 1", "Round 2", "No rotation term"); TM <- c("Rotation term", "Potential gradient", "Noise term", "Whole step")
SETS <- c("Both", "All")
gate("32 values", nrow(D), 32L)
gate("rotation term, rounds 0-2: AUROC >= 0.985", all(D$auroc[D$term == "Rotation term" & D$row != "No rotation term"] >= 0.985), TRUE)
D <- D[!(D$row == "No rotation term" & D$term == "Rotation term"), ]          # the term is absent from that model
L <- do.call(rbind, lapply(GR, function(gp) data.frame(kind = "row", group = gp, term = if (gp == "No rotation term") TM[-1] else TM)))
blk <- match(L$group, GR); L$y <- rows_y(split(L$term, factor(L$group, levels = GR)), -3.0 * SC, pitch = 2.2 * SC, ggap = 1.4 * SC, pad = 1.2 * SC)
YT <- -3.0 * SC; YB <- min(L$y) - 1.4 * SC
W <- 90; GW <- 0.3 + max(tw(GR, FM)) + 1.6; RN <- GW + max(tw(TM, FM)) + 0.8; GC <- 5.5; PW <- (W - 0.6 - 1.6 - RN - GC) / 2; XP <- c(RN, RN + PW + GC)
FG <- c("Round 0" = COL$chreode_light, "Round 1" = COL$chreode_mid, "Round 2" = COL$chreode, "No rotation term" = "#FFFFFF")
RG <- c("Round 0" = COL$chreode, "Round 1" = COL$chreode, "Round 2" = rim62(COL$chreode), "No rotation term" = INK)
gate("every interval inside 0.4-1.0", all(D$lo >= 0.4 & D$hi <= 1.0), TRUE)
g <- ggplot(); tk <- c(0.4, 0.6, 0.8, 1.0)
for (k in 1:2) {
  xm <- xmap(XP[k], XP[k] + PW, 0.4, 1.0); X <- D[D$set == SETS[k], ]
  X$y <- mapply(function(gp, tm) L$y[L$kind == "row" & L$group == gp & L$term == tm], X$row, X$term)
  g <- g + annotate("segment", x = xm(0.5), xend = xm(0.5), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$ref_line, linetype = "22") +
    annotate("segment", x = xm(X$lo), xend = xm(X$hi), y = X$y, yend = X$y, linewidth = lw(0.35), colour = INK) +
    annotate("point", x = xm(X$auroc), y = X$y, shape = 21, size = DOT(), fill = FG[X$row], colour = RG[X$row], stroke = PST) +
    axis_L(XP[k], XP[k] + PW, YB, YT, xm(tk), tl1(tk)) +
    txt(XP[k] + PW / 2, YT + 1.0, sprintf("%s (%d progenitors)", SETS[k], X$n_progenitors[1]), size = FT, vjust = 0)
  gate(sprintf("column %d: title fits its plot (+2 mm)", k), tw(sprintf("%s (%d progenitors)", SETS[k], X$n_progenitors[1]), FT) <= PW + 2, TRUE)
  gate(sprintf("column %d: adjacent tick labels at least 1 mm apart", k), min(diff(xm(tk)) - (tw(tl1(tk)[-1], FT) + tw(tl1(tk)[-length(tk)], FT)) / 2) >= 1.0, TRUE)
}
gy <- sapply(GR, function(gp) mean(range(L$y[L$group == gp])))
g <- g + txt(0.3, gy, GR, size = FM, hjust = 0) +
  txt(RN - 0.8, L$y[L$kind == "row"], L$term[L$kind == "row"], size = FM, hjust = 1) +
  txt(RN + (W - 0.6 - RN) / 2, YB - 0.65 - 1.75 * SC - 0.4, "AUC, neutrophil- against monocyte-bound samples", size = FT, vjust = 1)
Y0 <- YB - 0.65 - 1.75 * SC - 0.4 - 1.75 * SC - 0.3
gate("tick labels of the two columns at least 1 mm apart (1.0 | 0.4)", XP[2] - (XP[1] + PW) - tw("1.0", FT) / 2 - tw("0.4", FT) / 2 >= 1.0, TRUE)
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
