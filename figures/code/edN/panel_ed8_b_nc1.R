# Step of the figure replay (figures/README.md).
# Extended Data Fig. 7: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("B_NAME", "ed8_b_nc1")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed8_b.csv"), stringsAsFactors = FALSE)
TR <- D[D$series == "trained", ]; EX <- D[D$series == "exact_refit", ]
mt <- aggregate(value ~ round, TR, mean); me <- aggregate(value ~ round, EX, mean)
gate("trained means -0.011, 0.125, 0.133", round(mt$value, 3), c(-0.011, 0.125, 0.133))
gate("exact refits: rounds 1-10, three seeds", c(range(EX$round), length(unique(EX$seed))), c(1, 10, 3))
WOT <- D$value[D$series == "WOT (default)"]
W <- as.numeric(Sys.getenv("B_W", "88")); LAB <- c("WOT (default)")
YL <- c(-0.05, 0.17); X0 <- 0.3 + tw("0.10", FT) + 0.9 + 2.2; X1 <- W - 0.6 - max(tw(LAB, FT)) - 1.2
PH <- 32.4; YT <- -3.0 * SC; YB <- YT - PH
xm <- xmap(X0, X1, -0.4, 10.4); ym <- function(v) YB + (v - YL[1]) / diff(YL) * PH
gate("every value inside the axis", all(c(TR$value, EX$value, WOT) > YL[1] & c(TR$value, EX$value, WOT) < YL[2]), TRUE)
g <- ggplot() + annotate("segment", x = X0, xend = X1, y = ym(0), yend = ym(0), linewidth = lw(0.3), colour = COL$baseline) +
  annotate("segment", x = X0, xend = X1, y = ym(WOT), yend = ym(WOT), linewidth = lw(0.4), colour = COL$wot, linetype = "22") +
  txt(X1 + 0.8, ym(WOT), LAB[1], size = FT, hjust = 0)
for (s in unique(EX$seed)) { e <- EX[EX$seed == s, ]; g <- g + annotate("path", x = xm(e$round), y = ym(e$value), linewidth = lw(0.3), colour = COL$baseline) }
g <- g + annotate("path", x = xm(me$round), y = ym(me$value), linewidth = lw(0.5), colour = INK) +
  annotate("point", x = xm(me$round), y = ym(me$value), shape = 21, size = 1.0 * SC, fill = "#FFFFFF", colour = INK, stroke = PST) +
  annotate("path", x = xm(mt$round), y = ym(mt$value), linewidth = lw(0.6), colour = COL$chreode)
FR <- c(COL$chreode_light, COL$chreode_mid, COL$chreode)
g <- g + annotate("point", x = xm(TR$round) + 0.9, y = ym(TR$value), shape = 21, size = 0.6 * SC, fill = FR[TR$round + 1], colour = COL$chreode, stroke = PST) +
  annotate("point", x = xm(mt$round), y = ym(mt$value), shape = 21, size = DOT(), fill = FR, colour = COL$chreode, stroke = PST) +
  txt(xm(2), ym(max(c(TR$value[TR$round >= 1], me$value[me$round <= 3]))) + 1.0, "Trained generator", size = FT, vjust = 0) +
  txt(xm(7.5), ym(max(EX$value[EX$round >= 6 & EX$round <= 9])) + 0.6, "Exact refits", size = FT, vjust = 0)
TH <- 1.75 * SC                                                    # text height at 6 pt
YLAB <- ym(max(c(TR$value[TR$round >= 1], me$value[me$round <= 3]))) + 1.0
gate("trained-generator label above every point and line of rounds 1-3 (seeds included)", YLAB > ym(max(c(TR$value[TR$round >= 1], EX$value[EX$round <= 3]))) + 0.5, TRUE)
gate("trained-generator label inside the plot", YLAB + TH <= YT, TRUE)
gate("exact-refits label above every refit line of rounds 6-9 and inside the plot", ym(max(EX$value[EX$round >= 6 & EX$round <= 9])) + 0.6 + TH <= YT, TRUE)
tx <- 0:10; ty <- c(-0.05, 0, 0.05, 0.10, 0.15)
g <- g + annotate("segment", x = X0, xend = X1, y = YB, yend = YB, linewidth = lw(0.4), colour = INK, lineend = "square") +
  annotate("segment", x = X0, xend = X0, y = YB, yend = YT, linewidth = lw(0.4), colour = INK, lineend = "square") +
  annotate("segment", x = xm(tx), xend = xm(tx), y = YB, yend = YB - 0.3, linewidth = lw(0.4), colour = INK) +
  txt(xm(tx), YB - 0.65, tx, size = FT, vjust = 1) +
  annotate("segment", x = X0, xend = X0 - 0.3, y = ym(ty), yend = ym(ty), linewidth = lw(0.4), colour = INK) +
  txt(X0 - 0.65, ym(ty), tl1(ty, 2), size = FT, hjust = 1) +
  txt((X0 + X1) / 2, YB - 0.65 - 1.75 * SC - 0.4, "Round", size = FT, vjust = 1) +
  annotate("text", x = 0.9, y = (YT + YB) / 2, label = "Information gain", size = fs(FT), family = FAM, angle = 90, vjust = 1, colour = INK)
Y0 <- YB - 0.65 - 1.75 * SC - 0.4 - 1.75 * SC - 0.3
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
