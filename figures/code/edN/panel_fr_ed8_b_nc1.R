# Step of the figure replay (figures/README.md).
# Extended Data Fig. 8: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edN/edN_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("B_NAME", "fr_ed8_b_nc1")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed7_b.csv"), stringsAsFactors = FALSE)
BLK <- list(c("Chreode (round 2)", "Chreode (round 0)"), c("OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"), c("WOT (default)")); M <- unlist(BLK)
ST <- c("All", "Both", "Neutrophil only", "Monocyte only", "Neither")
LAB <- c("All", "Both", "Neutrophil, no monocyte", "Monocyte, no neutrophil", "Neither")   # printed names (Fig. 6e)
gate("7 rows x 5 columns", nrow(D), 35L)
gate("progenitors 250, 29, 78, 58, 85", sapply(ST, function(s) D$n_progenitors[D$stratum == s][1]), c(All = 250, Both = 29, `Neutrophil only` = 78, `Monocyte only` = 58, Neither = 85))
gate("printed means: all 0.555 (round 2), 0.643 (OT-CFM); both 0.470", round(c(D$mean[D$stratum == "All" & D$name == "Chreode (round 2)"],
     D$mean[D$stratum == "All" & D$name == "OT-CFM"], D$mean[D$stratum == "Both" & D$name == "Chreode (round 2)"]), 3), c(0.555, 0.643, 0.470))
W <- as.numeric(Sys.getenv("B_W", "180")); RN <- 0.3 + max(tw(M, FM)); X0 <- RN + 1.6; GC <- 3.0
CW <- (W - 0.6 - X0 - 4 * GC) / 5; XC0 <- X0 + (0:4) * (CW + GC)
LO <- 0.3; HI <- 0.9
gate("every interval inside 0.3-0.9", all(D$lo > LO & D$hi < HI), TRUE)
YT <- -3.0 * SC; yv <- rows_y(BLK, YT); names(yv) <- M; YB <- min(yv) - 1.5 * SC
g <- ggplot(); tk <- c(0.4, 0.6, 0.8)
for (j in 1:5) {
  xm <- xmap(XC0[j], XC0[j] + CW, LO, HI); X <- D[D$stratum == ST[j], ]; X$y <- yv[X$name]; X$fill <- role_fill(X$name); X$rim <- role_rim(X$fill)
  r2 <- X$mean[X$name == "Chreode (round 2)"]
  g <- g + annotate("segment", x = xm(r2), xend = xm(r2), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$chreode, linetype = "22") +
    annotate("segment", x = xm(X$lo), xend = xm(X$hi), y = X$y, yend = X$y, linewidth = lw(0.35), colour = INK) +
    annotate("point", x = xm(X$mean), y = X$y, shape = 21, size = DOT(), fill = X$fill, colour = X$rim, stroke = PST) +
    axis_L(XC0[j], XC0[j] + CW, YB, YT, xm(tk), tl1(tk)) +
    txt(XC0[j] + CW / 2, YT + 1.0, sprintf("%s (%d)", LAB[j], X$n_progenitors[1]), size = FT, vjust = 0)
}
g <- g + txt(RN, yv, M, size = FM, hjust = 1) +
  txt(X0 + (W - 0.6 - X0) / 2, YB - 0.65 - 1.75 * SC - 0.5, "Total variation distance to the relatives' fates", size = FT, vjust = 1)
Y0 <- YB - 0.65 - 1.75 * SC - 0.5 - 1.75 * SC - 0.3
TL <- sprintf("%s (%d)", LAB, sapply(ST, function(s) D$n_progenitors[D$stratum == s][1]))
gate("printed column names", TL, c("All (250)", "Both (29)", "Neutrophil, no monocyte (78)", "Monocyte, no neutrophil (58)", "Neither (85)"))
gate("column names fit their column plus gap (0.5 mm clear)", all(tw(TL, FT) <= CW + GC - 0.5), TRUE)
cat(sprintf("title widths %s; column %.2f + gap %.1f\n", paste(round(tw(TL, FT), 2), collapse = " "), CW, GC))
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
