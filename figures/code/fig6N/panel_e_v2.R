# Step of the figure replay (figures/README.md).
# Fig. 6: draws a panel that a later step replaces on the page.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("E_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig6N/panels")); NAME <- Sys.getenv("E_NAME", "fig6N_e_v2")
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig6N_newchain")
G <- read.csv(file.path(D, "d.csv"), stringsAsFactors = FALSE); ALL <- read.csv(file.path(D, "d_all.csv"))
CC <- read.csv(file.path(D, "clones.csv"), stringsAsFactors = FALSE)
CC$stratum <- c("Mo only" = "mono_only", "neither" = "neither", "Neu only" = "neu_only", "both Neu and Mo" = "both")[CC$stratum]
gate("per-clone means = the four gains", round(sapply(G$stratum, function(s) mean(CC$gain[CC$stratum == s])), 6), round(G$gain, 6))
LAB <- list(mono_only = c("Monocyte,", "no neutrophil"), neither = "Neither", neu_only = c("Neutrophil,", "no monocyte"), both = "Both")
gate("columns in order of gain", G$stratum, c("mono_only", "neither", "neu_only", "both"))
gate("gains and clones", c(sprintf("%+.3f", G$gain), G$n_clones), c("+0.250", "+0.193", "+0.069", "-0.022", "54", "80", "70", "26"))
gate("the four types sum to the overall gain", round(sum(G$gain * G$n_clones) / sum(G$n_clones), 6), round(ALL$gain, 6))

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("D_W", "56")); LIM <- c(-1.55, 1.5); TK <- c(-1.5, -1, -0.5, 0, 0.5, 1, 1.5)
PT <- -as.numeric(Sys.getenv("ROW_T", "5.4")); PH <- as.numeric(Sys.getenv("ROW_PH", "30")); PB <- PT - PH; YTI <- PT + 1.0
YTK <- PB - 0.65; YTK2 <- YTK - 1.75 * SC - 0.2; Y0 <- YTK2 - 1.75 * SC - 0.3
YTW <- 1.9 * SC; tkl <- sapply(TK, function(v) if (v == 0) "0" else num(v, 1))
X0 <- 0.3 + YTW + 0.4 + max(tw(tkl, FT)) + 0.65; X1 <- W - 0.6
CWD <- (X1 - X0) / 4; G$x <- X0 + (seq_len(4) - 0.5) * CWD; BW <- 0.42 * CWD
ys <- function(v) PB + (v - LIM[1]) / diff(LIM) * PH
gate("every clone and whisker inside the axis", all(c(G$lo, G$hi, CC$gain) > LIM[1] & c(G$lo, G$hi, CC$gain) < LIM[2]), TRUE)
lw1 <- sapply(LAB, function(l) max(tw(l, FT)))
gate("column names at least 1 mm apart", all(diff(G$x) - (lw1[-1] + lw1[-4]) / 2 >= 1.0), TRUE)
gate("column names inside the canvas", c(G$x[1] - lw1[1] / 2 >= 0.2, G$x[4] + lw1[4] / 2 <= W), c(TRUE, TRUE))
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75)
g <- ggplot() + annotate("segment", x = X0, xend = X1, y = ys(0), yend = ys(0), linewidth = lw(0.3), colour = COL$grid)
set.seed(1)
CC$x <- G$x[match(CC$stratum, G$stratum)] + runif(nrow(CC), -0.36, 0.36) * CWD
g <- g + annotate("point", x = CC$x, y = ys(CC$gain), shape = 16, size = 0.75, colour = tint(COL$chreode, 0.45)) +
         annotate("segment", x = G$x, xend = G$x, y = ys(G$lo), yend = ys(G$hi), linewidth = lw(0.8), colour = INK) +
         annotate("point", x = G$x, y = ys(G$gain), shape = 21, size = 1.25 * SC, fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST)
g <- g + annotate("segment", x = X0, xend = X1, y = ys(ALL$gain), yend = ys(ALL$gain), linewidth = lw(0.45), colour = INK, linetype = "22")
g <- g + annotate("segment", x = X0, xend = X1, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X0, xend = X0, y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X0, xend = X0 - 0.3, y = ys(TK), yend = ys(TK), linewidth = lw(0.4), colour = INK) +
         txt(X0 - 0.65, ys(TK), tkl, size = FT, hjust = 1) +
         annotate("text", x = 0.3 + YTW / 2, y = (PT + PB) / 2, label = "Information gain", angle = 90, size = fs(FT), family = FAM, vjust = 0.5) +
         txt((X0 + X1) / 2, YTI, "Chreode (round 2) − Chreode (round 0)", size = FT, vjust = 0)
for (i in seq_len(nrow(G))) {
  l <- LAB[[G$stratum[i]]]
  g <- g + txt(G$x[i], c(YTK, YTK2)[seq_along(l)], l, size = FT, vjust = 1)
}
gate("title fits the panel", tw("Chreode (round 2) − Chreode (round 0)", FT) <= W - 0.6, TRUE)
gate("each interval reaches beyond its mean dot", all(ys(G$hi) - ys(G$gain) > 1.25 * SC * 0.753 / 2 + 0.2), TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f plot %.1f column %.1f PB %.2f\n", W, -Y0, X1 - X0, CWD, PB))
