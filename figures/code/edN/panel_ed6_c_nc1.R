# Step of the figure replay (figures/README.md).
# Extended Data Fig. 6: draws panel d.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("C_NAME", "ed6_c_nc1")
S <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_c.csv"), stringsAsFactors = FALSE)
M <- unique(S$name); BLK <- list(M[1:3], M[4:7], M[8:10])
gate("10 methods", length(M), 10L)
gate("every actual value above its shuffled range", all(S$ig > S$sh_hi), TRUE)
W <- as.numeric(Sys.getenv("C_W", "88")); RN <- 0.3 + max(tw(M, FM)); X0 <- RN + 1.4; X1 <- W - 1.5
XMIN <- -0.62; XMAX <- 0.45; xm <- xmap(X0, X1, XMIN, XMAX)
SUB <- 1.0 * SC; GAPM <- 0.9 * SC; GG <- 1.4 * SC; YT <- -3.0 * SC
y <- YT - 1.2 * SC; S$y <- NA; YM <- c()
for (bi in seq_along(BLK)) { if (bi > 1) y <- y - GG
  for (m in BLK[[bi]]) { idx <- which(S$name == m); hm <- max(length(idx) * SUB, 2.6 * SC - GAPM); y0 <- y - (hm - length(idx) * SUB) / 2
    S$y[idx] <- y0 - (seq_along(idx) - 1) * SUB; YM[m] <- mean(S$y[idx]); y <- y - hm - GAPM } }
YB <- min(S$y) - 1.2 * SC
gate("every value inside the axis", all(c(S$sh_lo, S$ig) > XMIN & c(S$sh_hi, S$ig) < XMAX), TRUE)
S$fill <- role_fill(S$name); S$rim <- role_rim(S$fill)
g <- ggplot() + annotate("segment", x = xm(0), xend = xm(0), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$grid) +
  annotate("rect", xmin = xm(S$sh_lo), xmax = xm(S$sh_hi), ymin = S$y - 0.32 * SC, ymax = S$y + 0.32 * SC, fill = sapply(S$fill, tint, f = 0.55), colour = NA) +
  annotate("segment", x = xm(S$sh_mean), xend = xm(S$sh_mean), y = S$y - 0.45 * SC, yend = S$y + 0.45 * SC, linewidth = lw(0.3), colour = S$rim) +
  annotate("point", x = xm(S$ig), y = S$y, shape = 21, size = 0.95 * SC, fill = S$fill, colour = S$rim, stroke = PST * 0.7)
tk <- c(-0.4, -0.2, 0, 0.2, 0.4)
g <- g + axis_L(X0, X1, YB, YT, xm(tk), tl1(tk)) + txt((X0 + X1) / 2, YT + 1.0, "Information gain for each seed, day 6", size = FT, vjust = 0) +
         txt((X0 + X1) / 2, YB - 0.65 - 1.6 * SC - 0.5, "Nats per clonal relative", size = FT, vjust = 1) + txt(RN, YM, M, size = FM, hjust = 1)
Y0 <- YB - 0.65 - 1.6 * SC - 0.5 - 1.75 * SC - 0.4
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
