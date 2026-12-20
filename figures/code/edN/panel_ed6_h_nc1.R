# Step of the figure replay (figures/README.md).
# Extended Data Fig. 6: draws panel f.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/greek_runs.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("H_NAME", "ed6_h_nc1")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_g.csv"), stringsAsFactors = FALSE)
M <- c("Chreode (round 2)", "Chreode (round 1)", "Chreode (round 0)", "WOT (default)")
D <- D[D$name %in% M, ]                                                          # header
gate("three rounds and WOT (default) in the information gain", as.integer(table(D$measure)["ig_mean"]), 4L)
W <- as.numeric(Sys.getenv("H_W", "88")); RN <- 0.3 + max(tw(M, FM)); X0 <- RN + 1.4; GPX <- 5.0; PW1 <- (W - X0 - GPX - 1.5) * 0.6; X1 <- X0 + PW1; Z0 <- X1 + GPX; Z1 <- W - 1.5
xm <- xmap(X0, X1, 0, 0.32); zm <- xmap(Z0, Z1, 0.4, 0.7)
YT <- -3.0 * SC; yv <- rows_y(list(M[1:3], M[4]), YT); names(yv) <- M; YB <- min(yv) - 1.5 * SC
S <- D[D$measure == "ig_seed", ]; MN <- D[D$measure == "ig_mean", ]; SP <- D[D$measure == "spearman_clone_units", ]
S$fill <- role_fill(S$name); MN$y <- yv[MN$name]; S$y <- yv[S$name]; SP$y <- yv[SP$name]; SP$fill <- role_fill(SP$name)
gate("every value inside its axis", all(c(MN$lo, MN$hi, S$value) > 0 & c(MN$lo, MN$hi, S$value) < 0.32), TRUE)
g <- ggplot() + annotate("segment", x = xm(MN$lo), xend = xm(MN$hi), y = MN$y, yend = MN$y, linewidth = lw(0.45), colour = INK) +
  annotate("point", x = xm(S$value), y = S$y, shape = 21, size = 1.05 * SC, fill = S$fill, colour = role_rim(S$fill), stroke = PST) +
  annotate("segment", x = xm(MN$value), xend = xm(MN$value), y = MN$y - 0.9 * SC, yend = MN$y + 0.9 * SC, linewidth = lw(0.45), colour = INK) +
  txt(RN, yv, M, size = FM, hjust = 1)
tk <- c(0, 0.1, 0.2, 0.3); tz <- c(0.4, 0.5, 0.6, 0.7)
g <- g + axis_L(X0, X1, YB, YT, xm(tk), tl1(tk)) + axis_L(Z0, Z1, YB, YT, zm(tz), tl1(tz)) +
         txt((X0 + X1) / 2, YT + 1.0, "CellTag-multi, information gain, day 21", size = FT, vjust = 0) + grk((Z0 + Z1) / 2, YT + 1.0, "Clone-level Spearman ρ", size = FT, vjust = 0) +
         txt((X0 + X1) / 2, YB - 0.65 - 1.6 * SC - 0.5, "Nats per clonal relative", size = FT, vjust = 1)
gate("left title fits", tw("CellTag-multi, information gain, day 21", FT) <= X1 - X0 + 1.0, TRUE)
gate("right title fits", grk_width("Clone-level Spearman ρ", FT) <= Z1 - Z0 + GPX - 0.5, TRUE)
Y0 <- YB - 0.65 - 1.6 * SC - 0.5 - 1.75 * SC - 0.4
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
