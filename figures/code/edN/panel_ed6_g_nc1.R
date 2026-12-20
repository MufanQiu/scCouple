# Step of the figure replay (figures/README.md).
# Extended Data Fig. 6: draws panel h.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/greek_runs.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("G_NAME", "ed6_g_nc1")
F <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_f.csv"), stringsAsFactors = FALSE)
G <- F[F$kind == "gene", ]; K <- F[F$kind == "rank", ]; G$rho <- as.numeric(G$rho); G$rho_truth <- as.numeric(G$rho_truth)
gate("eight genes, every rho negative", nrow(G) == 8 && all(G$rho < 0), TRUE)
W <- as.numeric(Sys.getenv("G_W", "88")); GN <- 0.3 + max(tw(G$name, FM, "italic")); X0 <- GN + 1.4
RW <- max(tw(c("Rank", G$rank_truth), FT)); X1 <- W - 0.9 - RW - 1.6; xm <- xmap(X0, X1, -0.6, 0.05)
YT <- -3.0 * SC; yv <- rows_y(list(G$name), YT); YB <- min(yv) - 1.5 * SC; BH <- 1.5 * SC
g <- ggplot() + annotate("rect", xmin = xm(G$rho), xmax = xm(0), ymin = yv - BH / 2, ymax = yv + BH / 2, fill = tint(COL$chreode, 0.55), colour = NA) +
  annotate("segment", x = xm(G$rho_truth), xend = xm(G$rho_truth), y = yv - BH / 2 - 0.35, yend = yv + BH / 2 + 0.35, linewidth = lw(0.6), colour = INK) +
  txt(GN, yv, G$name, size = FM, hjust = 1, fontface = "italic") + txt(W - 0.9, yv, G$rank_truth, size = FT, hjust = 1) + txt(W - 0.9, YT + 1.0, "Rank", size = FT, hjust = 1, vjust = 0)
tk <- c(-0.6, -0.4, -0.2, 0)
g <- g + axis_L(X0, X1, YB, YT, xm(tk), tl1(tk)) + grk((X0 + X1) / 2, YB - 0.65 - 1.6 * SC - 0.5, "Spearman ρ with predicted fate bias", size = FT, vjust = 1) +
         txt(X0, YT + 1.0, "Monocyte side, Chreode (round 2)", size = FT, hjust = 0, vjust = 0)
xt <- xm(G$rho_truth[1]); gate("title clear of the label (1 mm)", X0 + tw("Monocyte side, Chreode (round 2)", FT) + 1.0 < xt + 1.2, TRUE); g <- g + annotate("segment", x = xt, xend = xt + 1.0, y = yv[1] + BH / 2 + 0.35, yend = yv[1] + BH / 2 + 1.1, linewidth = lw(0.3), colour = INK) +
  txt(xt + 1.2, yv[1] + BH / 2 + 1.1, "Clonal fate bias", size = FT, hjust = 0)
# rank correlations
y2 <- YB - 0.65 - 1.6 * SC - 0.5 - 1.75 * SC - 3.6
MAPK <- c(round2 = "Chreode (round 2)", round0 = "Chreode (round 0)", wot = "WOT (default)"); K$name <- MAPK[K$name]
RN2 <- 0.3 + max(tw(K$name, FM)); Z0 <- RN2 + 1.4; zm <- xmap(Z0, X1, 0, 0.8)
yk <- rows_y(list(K$name), y2); YB2 <- min(yk) - 1.5 * SC; K$fill <- role_fill(K$name)
g <- g + annotate("segment", x = zm(as.numeric(K$lo)), xend = zm(as.numeric(K$hi)), y = yk, yend = yk, linewidth = lw(0.45), colour = INK) +
         annotate("point", x = zm(as.numeric(K$rho)), y = yk, shape = 21, size = DOT(), fill = K$fill, colour = role_rim(K$fill), stroke = PST) +
         txt(RN2, yk, K$name, size = FM, hjust = 1) + grk((Z0 + X1) / 2, y2 + 1.0, "Rank correlation of all 6,452 genes' two ρ", size = FT, vjust = 0)
tk2 <- c(0, 0.4, 0.8); g <- g + axis_L(Z0, X1, YB2, y2, zm(tk2), tl1(tk2))
gate("rank correlations 0.72, 0.46, 0.47", sprintf("%.2f", as.numeric(K$rho)), c("0.72", "0.46", "0.47"))
Y0 <- YB2 - 0.65 - 1.75 * SC - 0.4
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
