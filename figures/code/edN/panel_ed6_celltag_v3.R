# Step of the figure replay (figures/README.md) (test-isolated CellTag-multi lambda=0.3).
# Extended Data Fig. 6: draws panel f.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/greek_runs.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("H_NAME", "ed6_celltag_v3")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_g_v2.csv"), stringsAsFactors = FALSE)
M <- c("Chreode (round 2)", "Chreode (round 1)", "Chreode (round 0)", "WOT (default)")
D <- D[D$name %in% M, ]
gate("three rounds and WOT (default): ig_mean, spearman_mean, spearman_seed rows",
     as.integer(table(D$measure)[c("ig_mean", "spearman_mean", "spearman_seed")]), c(4L, 4L, 10L))
J <- local({
  V0 <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"))$celltag$rows
  K <- c("round 2" = "D1-C-r2", "round 1" = "D1-C", "round 0" = "L-e-C", "WOT (default)" = "WOT")
  lapply(K, function(k) list(calibrated = list(per_seed = V0[[k]]$spearman$per_seed, mean_of_per_seed = V0[[k]]$spearman$value)))
})
JK <- c("Chreode (round 2)" = "round 2", "Chreode (round 1)" = "round 1", "Chreode (round 0)" = "round 0", "WOT (default)" = "WOT (default)")
for (m in M) {
  gate(paste("spearman per seed = JSON:", m), D$value[D$measure == "spearman_seed" & D$name == m], J[[JK[[m]]]]$calibrated$per_seed, 1e-12)
  gate(paste("spearman mean = JSON:", m), D$value[D$measure == "spearman_mean" & D$name == m], J[[JK[[m]]]]$calibrated$mean_of_per_seed, 1e-12)
}
W <- as.numeric(Sys.getenv("H_W", "88")); RN <- 0.3 + max(tw(M, FM)); X0 <- RN + 1.4; GPX <- 5.0; PW1 <- (W - X0 - GPX - 1.5) * 0.6; X1 <- X0 + PW1; Z0 <- X1 + GPX; Z1 <- W - 1.5
xm <- xmap(X0, X1, 0, 0.32); zm <- xmap(Z0, Z1, 0.4, 0.7)
YT <- -3.0 * SC; yv <- rows_y(list(M[1:3], M[4]), YT); names(yv) <- M; YB <- min(yv) - 1.5 * SC
S <- D[D$measure == "ig_seed", ]; MN <- D[D$measure == "ig_mean", ]; SS <- D[D$measure == "spearman_seed", ]; SM <- D[D$measure == "spearman_mean", ]
S$fill <- role_fill(S$name); MN$y <- yv[MN$name]; S$y <- yv[S$name]; SS$y <- yv[SS$name]; SS$fill <- role_fill(SS$name); SM$y <- yv[SM$name]; SM$fill <- role_fill(SM$name)
gate("every value inside its axis", all(c(MN$lo, MN$hi, S$value) > 0 & c(MN$lo, MN$hi, S$value) < 0.32 & c(SS$value, SM$value) > 0.4 & c(SS$value, SM$value) < 0.7), TRUE)
g <- ggplot() + annotate("segment", x = xm(MN$lo), xend = xm(MN$hi), y = MN$y, yend = MN$y, linewidth = lw(0.45), colour = INK) +
  annotate("point", x = xm(S$value), y = S$y, shape = 21, size = 1.05 * SC, fill = S$fill, colour = role_rim(S$fill), stroke = PST) +
  annotate("segment", x = xm(MN$value), xend = xm(MN$value), y = MN$y - 0.9 * SC, yend = MN$y + 0.9 * SC, linewidth = lw(0.45), colour = INK) +
  annotate("point", x = zm(SM$value), y = SM$y, shape = 21, size = DOT(), fill = SM$fill, colour = role_rim(SM$fill), stroke = PST) +
  txt(RN, yv, M, size = FM, hjust = 1)
tk <- c(0, 0.1, 0.2, 0.3); tz <- c(0.4, 0.5, 0.6, 0.7)
g <- g + axis_L(X0, X1, YB, YT, xm(tk), tl1(tk)) + axis_L(Z0, Z1, YB, YT, zm(tz), tl1(tz)) +
         txt((X0 + X1) / 2, YT + 1.0, "CellTag-multi, information gain, day 21", size = FT, vjust = 0) + grk((Z0 + Z1) / 2, YT + 1.0, "Clone-level Spearman ρ", size = FT, vjust = 0) +
         txt((X0 + X1) / 2, YB - 0.65 - 1.6 * SC - 0.5, "Nats per clonal relative", size = FT, vjust = 1)
gate("left title fits", tw("CellTag-multi, information gain, day 21", FT) <= X1 - X0 + 1.0, TRUE)
gate("right title fits", grk_width("Clone-level Spearman ρ", FT) <= Z1 - Z0 + GPX - 0.5, TRUE)
Y0 <- YB - 0.65 - 1.6 * SC - 0.5 - 1.75 * SC - 0.4
if (file.exists(file.path(OUTD, sprintf("%s_geom.json", NAME)))) stop(NAME, "_geom.json exists; never overwrite")
jsonlite::write_json(list(right_axis_x_mm = c(Z0, Z1), axis_y_mm = c(YB, YT), rows_y_mm = as.list(yv), canvas_mm = c(W, -Y0),
  dots = data.frame(name = SM$name, x_mm = zm(SM$value), y_mm = SM$y)),
  file.path(OUTD, sprintf("%s_geom.json", NAME)), auto_unbox = TRUE, digits = 10)
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
