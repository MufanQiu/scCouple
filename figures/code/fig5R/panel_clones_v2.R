# Step of the figure replay (figures/README.md).
# Fig. 6: draws panel d.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig5R/panels"); NAME <- Sys.getenv("E_NAME", "fig5R_clones_v2")
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5R")
G <- read.csv(file.path(D, "e_levels.csv"), stringsAsFactors = FALSE)
LAB <- list(mono_only = c("Monocyte,", "no neutrophil"), neither = "Neither", neu_only = c("Neutrophil,", "no monocyte"), both = "Both")
gate("columns in the order of v1e", G$stratum, c("mono_only", "neither", "neu_only", "both"))
gate("clones per type", G$n_clones, c(54, 80, 70, 26))
gate("round 0 (3 decimals)", round(G$ig0, 3), c(-0.037, -0.048, 0.027, 0.055))
gate("round 2 (3 decimals)", round(G$ig2, 3), c(0.213, 0.145, 0.096, 0.033))
gate("gain = round 2 minus round 0", max(abs(G$gain - (G$ig2 - G$ig0))) < 1e-9, TRUE)
gate("gains (3 decimals)", round(G$gain, 3), c(0.250, 0.193, 0.069, -0.022))
gate("every interval contains its value", all(G$ig0_lo < G$ig0 & G$ig0 < G$ig0_hi & G$ig2_lo < G$ig2 & G$ig2 < G$ig2_hi & G$gain_lo < G$gain & G$gain < G$gain_hi), TRUE)
DT <- paste0(num(G$gain, 3, TRUE), ifelse(G$gain_lo > 0 | G$gain_hi < 0, "*", ""))
gate("asterisk on the first two types", DT, c("+0.250*", "+0.193*", "+0.069", paste0(MINUS, "0.022")))

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("D_W", "55.5"))                           # 55.5: inside the 56 mm box of panel e on the manuscript's Fig. 6 page
LIM <- c(-0.3, 0.45); TK <- c(-0.2, 0, 0.2, 0.4)
FD <- FT - 1; TH <- 1.75 * SC; THD <- 1.75 * FD / 5
HEAD <- paste("Round 2", MINUS, "round 0")
YL <- -0.3                                                          # legend line (top)
YH <- YL - TH - 0.7; YN <- YH - THD - 0.35                          # header of the small text, the numbers
PT <- YN - THD - 0.9                                               # the plot starts under the numbers and ends where the row band of
PB <- -(as.numeric(Sys.getenv("ROW_T", "5.4")) + as.numeric(Sys.getenv("ROW_PH", "30"))); PH <- PT - PB   # panels c, d and e ends (v1e's band)
YTK <- PB - 0.65; YTK2 <- YTK - TH - 0.2; Y0 <- YTK2 - TH - 0.3
YTW <- 1.9 * SC; tkl <- sapply(TK, function(v) if (v == 0) "0" else num(v, 1))
X0 <- 0.3 + YTW + 0.4 + max(tw(tkl, FT)) + 0.65; X1 <- W - 0.6
CWD <- (X1 - X0) / 4; G$x <- X0 + (seq_len(4) - 0.5) * CWD; DX <- 0.17 * CWD
ys <- function(v) PB + (v - LIM[1]) / diff(LIM) * PH
gate("every interval inside the axis", all(c(G$ig0_lo, G$ig2_lo) > LIM[1] & c(G$ig0_hi, G$ig2_hi) < LIM[2]), TRUE)
lw1 <- sapply(LAB, function(l) max(tw(l, FT)))
gate("column names at least 1 mm apart", all(diff(G$x) - (lw1[-1] + lw1[-4]) / 2 >= 1.0), TRUE)
gate("the numbers at least 1 mm apart", all(diff(G$x) - (tw(DT, FD)[-1] + tw(DT, FD)[-4]) / 2 >= 1.0), TRUE)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); DS <- 1.35 * SC
g <- ggplot() + annotate("segment", x = X0, xend = X1, y = ys(0), yend = ys(0), linewidth = lw(0.3), colour = COL$grid)
g <- g + annotate("segment", x = G$x - DX, xend = G$x - DX, y = ys(G$ig0_lo), yend = ys(G$ig0_hi), linewidth = lw(0.45), colour = INK) +
         annotate("segment", x = G$x + DX, xend = G$x + DX, y = ys(G$ig2_lo), yend = ys(G$ig2_hi), linewidth = lw(0.45), colour = INK) +
         annotate("point", x = G$x - DX, y = ys(G$ig0), shape = 21, size = DS, fill = COL$chreode_light, colour = rim62(COL$chreode_light), stroke = PST) +
         annotate("point", x = G$x + DX, y = ys(G$ig2), shape = 21, size = DS, fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST)
g <- g + annotate("segment", x = X0, xend = X1, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X0, xend = X0, y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X0, xend = X0 - 0.3, y = ys(TK), yend = ys(TK), linewidth = lw(0.4), colour = INK) +
         txt(X0 - 0.65, ys(TK), tkl, size = FT, hjust = 1) +
         annotate("text", x = 0.3 + YTW / 2, y = (PT + PB) / 2, label = "Information gain", angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
for (i in seq_len(nrow(G))) {
  l <- LAB[[G$stratum[i]]]
  g <- g + txt(G$x[i], c(YTK, YTK2)[seq_along(l)], l, size = FT, vjust = 1)
}
# the paired gain above each column, and what the numbers are
g <- g + txt((X0 + X1) / 2, YH, HEAD, size = FD, vjust = 1, colour = COL$ref_line) + txt(G$x, YN, DT, size = FD, vjust = 1, colour = COL$ref_line)
# legend: the two rounds, centred over the plot
LN <- c("Chreode (round 0)", "Chreode (round 2)"); LF <- c(COL$chreode_light, COL$chreode)
DG <- 1.1; SEP <- 3.0; lwid <- 1.6 + DG + tw(LN, FT); LX <- (X0 + X1) / 2 - (sum(lwid) + SEP) / 2
gate("legend fits over the plot", sum(lwid) + SEP <= X1 - X0, TRUE)
for (j in 1:2) {
  g <- g + annotate("point", x = LX + 0.8, y = YL - TH / 2, shape = 21, size = DS, fill = LF[j], colour = rim62(LF[j]), stroke = PST) +
           txt(LX + 1.6 + DG, YL - TH / 2, LN[j], size = FT, hjust = 0)
  LX <- LX + lwid[j] + SEP
}
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f plot %.1f column %.1f PT %.2f PB %.2f\n", W, -Y0, X1 - X0, CWD, PT, PB))
