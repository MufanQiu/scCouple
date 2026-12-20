# Step of the figure replay (figures/README.md).
# Extended Data Fig. 6: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("D_NAME", "ed6_d_nc1")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_d.csv"), stringsAsFactors = FALSE)
MAP <- c("round 2" = "Chreode (round 2)", "round 1" = "Chreode (round 1)", "round 0" = "Chreode (round 0)", "OT-CFM" = "OT-CFM", "PRESCIENT" = "PRESCIENT",
         "PI-SDE" = "PI-SDE", "scDiffEq" = "scDiffEq", "WOT (default)" = "WOT (default)",
         "CoSpar (default)" = "CoSpar (default)", "lineage-supervised" = "Lineage-supervised")
BLK <- list(MAP[1:3], MAP[4:7], MAP[8:10]); M <- unname(unlist(BLK))
X <- D[D$measure == "dominant" & D$row %in% names(MAP), ]; X$name <- MAP[X$row]
gate("10 rows at each day", c(sum(X$day == "day6"), sum(X$day == "day4")), c(10L, 10L))
W <- as.numeric(Sys.getenv("D_W", "88")); RN <- 0.3 + max(tw(M, FM)); X0 <- RN + 1.4; X1 <- W - 1.5
xm <- xmap(X0, X1, 0.2, 0.9); YT <- -3.0 * SC; yv <- rows_y(BLK, YT); names(yv) <- M; YB <- min(yv) - 1.5 * SC
X$y <- yv[X$name] + ifelse(X$day == "day6", 0.45 * SC, -0.45 * SC); X$fill <- role_fill(X$name); X$rim <- role_rim(X$fill)
pr <- D[D$measure == "dominant_prior", ]
gate("every value and interval inside 0.2-0.9", all(c(X$lo, X$hi) > 0.2 & c(X$lo, X$hi) < 0.9), TRUE)
g <- ggplot() + annotate("segment", x = xm(pr$value[pr$day == "day6"]), xend = xm(pr$value[pr$day == "day6"]), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$ref_line, linetype = "22") +
  annotate("segment", x = xm(pr$value[pr$day == "day4"]), xend = xm(pr$value[pr$day == "day4"]), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$ref_line, linetype = "11") +
  annotate("segment", x = xm(X$lo), xend = xm(X$hi), y = X$y, yend = X$y, linewidth = lw(0.35), colour = INK) +
  annotate("point", x = xm(X$value), y = X$y, shape = 21, size = 1.15 * SC, fill = ifelse(X$day == "day6", X$fill, "#FFFFFF"), colour = X$rim, stroke = PST)
tk <- c(0.2, 0.4, 0.6, 0.8)
g <- g + axis_L(X0, X1, YB, YT, xm(tk), tl1(tk)) + txt((X0 + X1) / 2, YT + 1.0, "Dominant-fate accuracy", size = FT, vjust = 0) + txt(RN, yv, M, size = FM, hjust = 1)
# key: filled day 6, open day 4
YK <- YB - 0.65 - 1.75 * SC - 1.6; kx <- X0
g <- g + annotate("point", x = kx + 0.8, y = YK, shape = 21, size = 1.15 * SC, fill = COL$reference, colour = rim62(COL$reference), stroke = PST) + txt(kx + 1.8, YK, "Day 6", size = FK, hjust = 0) +
         annotate("point", x = kx + 3.2 + tw("Day 6", FK), y = YK, shape = 21, size = 1.15 * SC, fill = "#FFFFFF", colour = rim62(COL$reference), stroke = PST) + txt(kx + 4.2 + tw("Day 6", FK), YK, "Day 4", size = FK, hjust = 0)
Y0 <- YK - 1.3 * SC
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
