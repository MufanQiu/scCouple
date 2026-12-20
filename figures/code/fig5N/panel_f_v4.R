# Step of the figure replay (figures/README.md).
# Fig. 5: draws panel f.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("F_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig5N/panels")); NAME <- Sys.getenv("F_NAME", "fig5N_f_v4")
F <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5N_newchain/f.csv"), stringsAsFactors = FALSE)
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
R0 <- V$celltag$rows$`L-e-C`$ig$value
gate("CellTag-multi round 0 = 0.136; round-1 targets minus WOT = +0.003 (= values.json celltag contrast T-D1-C - WOT)",
     round(c(R0, F$targets[F$system == "CellTag-multi" & F$round == 1] - F$wot[F$system == "CellTag-multi"][1], V$celltag$contrasts$`T-D1-C - WOT`$value), 3),
     c(0.136, 0.003, 0.003))
gate("models = values.json table1 / table1_day4 D1-r1, D1-r2; celltag D1-C, D1-C-r2 (1e-6)", F$model,
     c(V$table1$rows$`D1-r1`$ig$value, V$table1$rows$`D1-r2`$ig$value, V$table1_day4$rows$`D1-r1`$ig$value, V$table1_day4$rows$`D1-r2`$ig$value,
       V$celltag$rows$`D1-C`$ig$value, V$celltag$rows$`D1-C-r2`$ig$value), tol = 1e-6)
gate("WOT (default) = values.json (LARRY day 6, day 4; CellTag-multi) (1e-6)", F$wot, c(rep(V$table1$rows$WOT$ig$value, 2), rep(V$table1_day4$rows$WOT$ig$value, 2),
     rep(V$celltag$rows$WOT$ig$value, 2)), tol = 1e-6)
gate("differences (legend, not printed on the page)", num(F$diff, 3, sign = TRUE), c("−0.020", "−0.007", "−0.003", "−0.017", "−0.033", "−0.029"))
gate("targets (plotted): LARRY 0.145, 0.141, 0.207, 0.246; CellTag-multi 0.229, 0.198", round(F$targets, 3), c(0.145, 0.141, 0.207, 0.246, 0.229, 0.198))
# columns: LARRY day 6 rounds 1, 2 | LARRY day 4 rounds 1, 2 | CellTag-multi rounds 0, 1, 2
COLS <- data.frame(g = c(1, 1, 2, 2, 3, 3, 3), system = c("LARRY", "LARRY", "LARRY", "LARRY", "CellTag-multi", "CellTag-multi", "CellTag-multi"),
                   day = c(6, 6, 4, 4, 21, 21, 21), round = c(1, 2, 1, 2, 0, 1, 2), stringsAsFactors = FALSE)
GTTL <- c("LARRY, day 6", "LARRY, day 4", "CellTag-multi")
fillr <- function(r) c(COL$chreode_light, COL$chreode_mid, COL$chreode)[r + 1]
rimr <- function(r) ifelse(r == 2, rim62(COL$chreode), COL$chreode)

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("F_W", "61")); LIM <- c(0.06, 0.26); TK <- c(0.1, 0.15, 0.2, 0.25)
YTW <- 1.9 * SC; YTW2 <- 2 * YTW + 0.2; wtk <- max(tw(c("0.1", "0.15", "0.2", "0.25"), FT))
X0 <- 0.3 + YTW2 + 0.5 + wtk + 0.65; X1 <- W - 0.6; GG <- 2.4                 # plot box; gap between groups
CW <- (X1 - X0 - 2 * GG) / 7                                              # column width
COLS$x <- X0 + (seq_len(7) - 0.5) * CW + (COLS$g - 1) * GG
B <- BAND(); PT <- B$PT; PB <- B$PB; PH <- PT - PB
my <- function(v) PB + (v - LIM[1]) / diff(LIM) * PH
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.4 * SC
g <- ggplot()
for (k in 3) {                                                            # CellTag-multi's WOT (default), dashed over its columns
  cx <- COLS$x[COLS$g == k]; w <- if (k == 3) F$wot[F$system == "CellTag-multi"][1] else F$wot[F$system == "LARRY" & F$day == COLS$day[COLS$g == k][1]][1]
  g <- g + annotate("segment", x = min(cx) - CW / 2, xend = max(cx) + CW / 2, y = my(w), yend = my(w), linewidth = lw(0.45), colour = COL$wot, linetype = "22")
}
ct1 <- F$targets[F$system == "CellTag-multi" & F$round == 1]; RD <- (PS * ggplot2::.pt + 0.5) / 2 * 25.4 / 72   # dot radius with its 0.5-pt rim (mm)
YW <- max(my(F$wot[F$system == "CellTag-multi"][1]) + 0.5, my(ct1) + RD + 0.3)  # label baseline-bottom: above the line and the round-1 target
g <- g + txt(COLS$x[5] - CW / 2, YW, "WOT (default)", size = FT, hjust = 0, vjust = 0)
dif <- c()
for (i in seq_len(nrow(COLS))) {
  cc <- COLS[i, ]; x <- cc$x
  if (cc$round == 0) {
    g <- g + annotate("point", x = x, y = my(R0), shape = 21, size = PS, fill = fillr(0), colour = rimr(0), stroke = PST); dif <- c(dif, ""); next
  }
  r <- F[F$system == cc$system & F$day == cc$day & F$round == cc$round, ]
  g <- g + annotate("segment", x = x, xend = x, y = my(r$targets), yend = my(r$model), linewidth = lw(0.45), colour = COL$chreode) +
           annotate("point", x = x, y = my(r$targets), shape = 21, size = PS, fill = "#FFFFFF", colour = rimr(cc$round), stroke = PST) +
           annotate("point", x = x, y = my(r$model), shape = 21, size = PS, fill = fillr(cc$round), colour = rimr(cc$round), stroke = PST)
  dif <- c(dif, num(r$diff, 3, sign = TRUE))
}
gate("every value inside the axis", all(c(F$targets, F$model, F$wot, R0) > LIM[1] & c(F$targets, F$model, F$wot, R0) < LIM[2]), TRUE)
# axes: y with ticks; x carries the round numbers, the group names under them
g <- g + annotate("segment", x = X0, xend = X1, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X0, xend = X0, y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X0, xend = X0 - 0.3, y = my(TK), yend = my(TK), linewidth = lw(0.4), colour = INK) +
         txt(X0 - 0.65, my(TK), c("0.1", "0.15", "0.2", "0.25"), size = FT, hjust = 1) +
         annotate("segment", x = COLS$x, xend = COLS$x, y = PB, yend = PB - 0.3, linewidth = lw(0.4), colour = INK) +
         txt(COLS$x, B$YTK, as.character(COLS$round), size = FT, vjust = 1) + txt(X0 - 0.65, B$YTK, "Round", size = FT, hjust = 1, vjust = 1)
YG <- B$YAX
for (k in 1:3) {
  cx <- COLS$x[COLS$g == k]
  g <- g + txt(mean(range(cx)), YG, GTTL[k], size = FT, vjust = 1)
}
gate("group names fit their columns", sapply(1:3, function(k) tw(GTTL[k], FT) <= sum(COLS$g == k) * CW + GG - 0.2), rep(TRUE, 3))
g <- g + annotate("text", x = 0.3 + YTW / 2, y = (PT + PB) / 2, label = "Information gain", angle = 90, size = fs(FT), family = FAM, vjust = 0.5) +
         annotate("text", x = 0.3 + YTW * 1.5 + 0.2, y = (PT + PB) / 2, label = "(nats per clonal relative)", angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
# key inside the plot's empty top-left (LARRY's points sit below 0.13)
kx <- X0 + 1.2; ky <- PT - 1.4
g <- g + annotate("point", x = kx + 0.8, y = ky, shape = 21, size = PS, fill = "#FFFFFF", colour = COL$chreode, stroke = PST) +
         txt(kx + 2.0, ky, "Targets", size = FK, hjust = 0) +
         annotate("point", x = kx + 0.8, y = ky - 2.4 * SC, shape = 21, size = PS, fill = COL$chreode_mid, colour = COL$chreode, stroke = PST) +
         txt(kx + 2.0, ky - 2.4 * SC, "Trained model", size = FK, hjust = 0)
kxr <- kx + 2.0 + tw("Trained model", FK)
gate("key above the day-6 points under it and left of the day-4 columns", c(ky - 2.4 * SC - 1.2 > my(max(F$targets[F$system == "LARRY" & F$day == 6])) + 1.0,
     kxr + 1.0 < COLS$x[3] - 0.8), c(TRUE, TRUE))
gate("'WOT (default)' clear of the round-1 target dot (radius with rim) and inside the plot", c(YW - (my(ct1) + RD) >= 0.3 - 1e-9, YW + 2.2 <= PT),
     c(TRUE, TRUE))
Y0 <- B$Y0
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f column %.2f\n", W, -Y0, CW))
