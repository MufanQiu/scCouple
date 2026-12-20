# Step of the figure replay (figures/README.md).
# Extended Data Fig. 6: draws panel g.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("F_NAME", "ed6_f_nc1")
E <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_e.csv"), stringsAsFactors = FALSE)
CL <- c("Undifferentiated" = "Undifferentiated", "Neutrophil" = "Neutrophil", "Monocyte" = "Monocyte", "Baso/Mast/Eos" = "Basophil/mast/eosinophil",
        "Meg/Erythroid" = "Megakaryocyte/erythroid", "Lymphoid/DC" = "Lymphoid/dendritic")
TE <- c("early (low pseudotime)" = "Early", "middle" = "Middle", "late (high pseudotime)" = "Late")
E$name <- ifelse(E$split == "class", CL[E$group], TE[E$group])
gate("six classes and three terciles at two days", c(sum(E$split == "class"), sum(E$split == "tercile")), c(12L, 6L))
W <- as.numeric(Sys.getenv("F_W", "88")); RN <- 0.3 + max(tw(c(CL, TE), FM)); X0 <- RN + 1.4; X1 <- W - 1.5
XMIN <- -0.06; XMAX <- 0.48; xm <- xmap(X0, X1, XMIN, XMAX)
gate("every interval inside the axis", all(E$lo > XMIN & E$hi < XMAX), TRUE)
g <- ggplot(); y <- -3.0 * SC; tops <- c(); bots <- c()
for (blk in list(list("class", unname(CL), "By fate class of the relatives"), list("tercile", unname(TE), "By maturity tercile of the progenitor"))) {
  YT <- y; yv <- rows_y(list(blk[[2]]), YT); names(yv) <- blk[[2]]; YB <- min(yv) - 1.5 * SC
  X <- E[E$split == blk[[1]], ]; X$y <- yv[X$name] + ifelse(X$day == "day6", 0.42 * SC, -0.42 * SC)
  g <- g + annotate("segment", x = xm(0), xend = xm(0), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$grid) +
           annotate("segment", x = xm(X$lo), xend = xm(X$hi), y = X$y, yend = X$y, linewidth = lw(0.35), colour = INK) +
           annotate("point", x = xm(X$value), y = X$y, shape = 21, size = 1.15 * SC, fill = ifelse(X$day == "day6", COL$chreode, "#FFFFFF"), colour = rim62(COL$chreode), stroke = PST) +
           annotate("segment", x = X0, xend = X0, y = YB, yend = YT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           txt((X0 + X1) / 2, YT + 1.0, blk[[3]], size = FT, vjust = 0) + txt(RN, yv, blk[[2]], size = FM, hjust = 1)
  y <- YB - 2.6 * SC - 1.0
}
YB <- y + 2.6 * SC + 1.0; tk <- c(0, 0.1, 0.2, 0.3, 0.4)
g <- g + axis_L(X0, X1, YB, YB, xm(tk), tl1(tk)) + txt((X0 + X1) / 2, YB - 0.65 - 1.6 * SC - 0.5, "Chreode (round 2) − Chreode (round 0), nats per clonal relative", size = FT, vjust = 1)
gate("axis title fits", tw("Chreode (round 2) − Chreode (round 0), nats per clonal relative", FT) <= W - 0.6, TRUE)
Y0 <- YB - 0.65 - 1.6 * SC - 0.5 - 1.75 * SC - 0.4
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
