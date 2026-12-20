# Step of the figure replay (figures/README.md).
# Extended Data Fig. 6: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("B_NAME", "ed6_b_nc1")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_b.csv"), stringsAsFactors = FALSE)
gate("three differences drawn", nrow(D), 3L)
W <- as.numeric(Sys.getenv("B_W", "88")); RN <- 0.3 + max(tw(D$name, FM)); X0 <- RN + 1.4; X1 <- W - 1.5
XMIN <- -0.15; XMAX <- 0.25; xm <- xmap(X0, X1, XMIN, XMAX)
YT <- -3.0 * SC; D$y <- rows_y(list(seq_len(nrow(D))), YT); YB <- min(D$y) - 1.5 * SC
gate("every interval inside the axis", all(c(D$lo_joint, D$hi_joint) > XMIN & c(D$lo_joint, D$hi_joint) < XMAX), TRUE)
g <- ggplot() + annotate("segment", x = xm(0), xend = xm(0), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$grid) +
  annotate("segment", x = xm(D$lo_joint), xend = xm(D$hi_joint), y = D$y, yend = D$y, linewidth = lw(1.6), colour = tint(COL$reference, 0.45), lineend = "butt")
C <- D[!is.na(D$lo_clone), ]
g <- g + annotate("segment", x = xm(C$lo_clone), xend = xm(C$hi_clone), y = C$y, yend = C$y, linewidth = lw(0.45), colour = INK) +
         annotate("point", x = xm(D$value), y = D$y, shape = 21, size = DOT(), fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST)
tk <- c(-0.1, 0, 0.1, 0.2)
g <- g + axis_L(X0, X1, YB, YT, xm(tk), tl1(tk)) + txt((X0 + X1) / 2, YT + 1.0, "Information gain, day 6", size = FT, vjust = 0) +
         txt((X0 + X1) / 2, YB - 0.65 - 1.6 * SC - 0.5, "Nats per clonal relative", size = FT, vjust = 1) + txt(RN, D$y, D$name, size = FM, hjust = 1)
Y0 <- YB - 0.65 - 1.6 * SC - 0.5 - 1.75 * SC - 0.4
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
