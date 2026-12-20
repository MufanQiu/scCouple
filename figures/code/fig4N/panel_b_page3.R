# Step of the figure replay (figures/README.md).
# Fig. 4: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
stopifnot(FT == 6)
VJ <- file.path(Sys.getenv("CW_REPO"), "values.json")
V <- jsonlite::fromJSON(VJ, simplifyVector = FALSE)
OUTD <- Sys.getenv("B_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig4N/panels")); NAME <- Sys.getenv("B_NAME", "fig4N_b_page2")

# ---- categories: printed name, fate_splits label, block, fill (copied from panel_b_v1.R) --------------------------------------------
R <- data.frame(
  name = c("Chreode (round 0)", "Chreode (round 1)", "Chreode (round 2)", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq",
           "WOT (default)", "CoSpar (default)", "Lineage-supervised"),
  fs   = c("round 0", "round 1", "round 2", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "WOT (default)",
           "CoSpar (default)", "lineage-supervised"),
  group = c(rep("Chreode", 3), rep("Snapshot baselines", 4), rep("References", 3)),
  fill = c(COL$chreode_light, COL$chreode_mid, COL$chreode, rep(COL$baseline, 4), COL$wot, rep(COL$reference, 2)),
  stringsAsFactors = FALSE)
gate("10 categories", nrow(R), 10)
COLS <- list(list(path = c("larry", "Cd34+"), label = "Cd34", sup = "+", n = 204),
             list(path = c("larry", "all"), label = "Day 2", sup = NULL, n = 331),
             list(path = "cospar", label = "CoSpar’s cells", sup = NULL, n = 252))   # page3: was "CoSpar"
blk <- function(path) { d <- V$fate_splits; for (p in path) d <- d[[p]]; d }
val <- lo <- hi <- matrix(NA_real_, nrow(R), 3)
for (k in 1:3) {
  B <- blk(COLS[[k]]$path)
  gate(sprintf("%s: cells scored", paste(COLS[[k]]$path, collapse = "/")), B$n_cells, COLS[[k]]$n)
  for (i in seq_len(nrow(R))) {
    x <- B$rows[[R$fs[i]]]
    if (is.null(x)) next
    val[i, k] <- x$value; lo[i, k] <- x$ci95[[1]]; hi[i, k] <- x$ci95[[2]]
  }
}
gate("every one of the 30 cells has a value and an interval in values.json", sum(!is.na(val) & !is.na(lo) & !is.na(hi)), 30)
V2 <- jsonlite::fromJSON(VJ, simplifyVector = TRUE)
for (k in 1:3) for (i in seq_len(nrow(R))) {
  d <- V2$fate_splits; for (p in COLS[[k]]$path) d <- d[[p]]; x <- d$rows[[R$fs[i]]]
  gate(sprintf("fate_splits.%s.rows[\"%s\"] (value, ci95) = plotted bar and error bar", paste(COLS[[k]]$path, collapse = "."), R$fs[i]),
       c(val[i, k], lo[i, k], hi[i, k]), c(x$value, x$ci95), 0)
  gate(sprintf("fate_splits.%s.rows[\"%s\"] status", paste(COLS[[k]]$path, collapse = "."), R$fs[i]), x$status, "measured")
}
f3 <- function(nm) round(val[R$name == nm, ], 3)
gate("expected: round 2 0.526, 0.548, 0.589", f3("Chreode (round 2)"), c(0.526, 0.548, 0.589))
gate("expected: round 0 0.206, 0.292, 0.232", f3("Chreode (round 0)"), c(0.206, 0.292, 0.232))
gate("expected: PRESCIENT 0.290, 0.326, 0.341", f3("PRESCIENT"), c(0.290, 0.326, 0.341))
gate("expected: WOT (default) 0.303, 0.340, 0.377", f3("WOT (default)"), c(0.303, 0.340, 0.377))
gate("expected: lineage-supervised 0.616, 0.629, 0.675", f3("Lineage-supervised"), c(0.616, 0.629, 0.675))
i2 <- which(R$name == "Chreode (round 2)"); i0 <- which(R$name == "Chreode (round 0)")
gate("rounds left to right: round 0, 1, 2", R$name[1:3], c("Chreode (round 0)", "Chreode (round 1)", "Chreode (round 2)"))
gate("highlight (new chain): round 2 within 0.53-0.59 (2 decimals)", range(round(val[i2, ], 2)), c(0.53, 0.59))
iSW <- R$group == "Snapshot baselines" | R$name == "WOT (default)"
gate("highlight: snapshot baselines and WOT (default) within 0.29-0.38 (2 decimals)", range(round(val[iSW, ], 2)), c(0.29, 0.38))
gate("highlight: round 0 within 0.21-0.29 (2 decimals)", range(round(val[i0, ], 2)), c(0.21, 0.29))
for (k in 1:3) gate(sprintf("panel %d: only lineage-supervised above round 2", k), R$name[val[, k] > val[i2, k]], "Lineage-supervised")
gate("every interval contains its value", all(lo < val & val < hi), TRUE)
gate("every interval above 0 (no dashed line at 0)", all(lo > 0), TRUE)

# ---- geometry (mm; x right, y up, the panel hangs below y = 0), Figure 3 c v4's drawing --------------------------------------------
# exemplar: one bar width between categories; bar 1.8 mm so that the tilted names fit the pitch (Figure 3 c v4: 1.3 mm bars, pairs)
BW <- as.numeric(if (nzchar(Sys.getenv("B_BW"))) Sys.getenv("B_BW") else if (file.exists(file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig4N/fig4N_b_bw.json"))) jsonlite::fromJSON(file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig4N/fig4N_b_bw.json"))$value else "1.8"); PC <- 2 * BW; XM <- 0.6; YM <- 0.6; H <- 25
n <- nrow(R); PW <- 2 * XM + n * PC
LP <- 2.15 * SC
YMIN <- 0; YMAX <- 0.8; ticks <- c(0, 0.2, 0.4, 0.6, 0.8); tl <- ifelse(ticks == 0, "0", num(ticks, 1))
TITLE <- c("Correlation with", "clonal fate bias")
YH <- -(1.0 + 1.75 * SC)                                            # bottom of the head line (page1's place)
GLG <- as.numeric(Sys.getenv("B_GLG", "1.0"))                        # gap head -> group labels (first render fig4N_b_page2: 0.5, too tight)
YGL <- YH - GLG - 1.75 * SC; YBR <- YGL - 0.45; BTK <- 0.5           # page2: group label bottom, bracket line, bracket end ticks
YT <- YBR - BTK - 0.5; DT <- YT - YM; DB <- DT - H; YB <- DB - YM    # spine top under the brackets
yv <- function(v) DB + (v - YMIN) / (YMAX - YMIN) * H
TKL <- 0.3
labw <- max(tw(tl, FT))
PG <- 2.0 + TKL + 0.35 + labw                                        # gap between panels: the next panel's tick labels and 2 mm
P0 <- (0:2) * (PW + PG); P1 <- P0 + PW
xc <- function(k) P0[k] + XM + (seq_len(n) - 0.5) * PC
gate("every drawn interval inside the axis", all(lo > YMIN & hi < YMAX), TRUE)
SW_BAR <- 0.3; SW_ERR <- 0.3; SW_AX <- 0.4
gate("strokes at least 0.5 pt", all(c(SW_BAR, SW_ERR, SW_AX) * LSC >= 0.5 - 1e-9), TRUE)
gate("text at least 5 pt", FT >= 5, TRUE)
EDGE <- "#333333"

g <- ggplot()
ANG <- 45; YN <- YB - TKL - 0.45
xmin_all <- Inf; GLB <- list()
for (k in 1:3) {
  x <- xc(k); cw <- 0.55 * BW / 2
  g <- g + annotate("rect", xmin = x - BW / 2, xmax = x + BW / 2, ymin = yv(0), ymax = yv(val[, k]), fill = R$fill, colour = EDGE,
                    linewidth = lw(SW_BAR)) +
           annotate("segment", x = x, xend = x, y = yv(lo[, k]), yend = yv(hi[, k]), linewidth = lw(SW_ERR), colour = INK) +
           annotate("segment", x = x - cw, xend = x + cw, y = yv(lo[, k]), yend = yv(lo[, k]), linewidth = lw(SW_ERR), colour = INK) +
           annotate("segment", x = x - cw, xend = x + cw, y = yv(hi[, k]), yend = yv(hi[, k]), linewidth = lw(SW_ERR), colour = INK)
  xt <- P0[k] - TKL - 0.35
  g <- g + annotate("segment", x = P0[k], xend = P1[k], y = YB, yend = YB, linewidth = lw(SW_AX), colour = INK, lineend = "square") +
           annotate("segment", x = P0[k], xend = P0[k], y = YB, yend = YT, linewidth = lw(SW_AX), colour = INK, lineend = "square") +
           annotate("segment", x = P0[k], xend = P0[k] - TKL, y = yv(ticks), yend = yv(ticks), linewidth = lw(SW_AX), colour = INK) +
           txt(xt, yv(ticks), tl, size = FT, hjust = 1, vjust = 0.5) +
           annotate("segment", x = x, xend = x, y = YB, yend = YB - TKL, linewidth = lw(SW_AX), colour = INK) +
           txt(x - 0.3, YN, R$name, size = FT, hjust = 1, vjust = 0.5, angle = ANG)
  # head above the panel (the exemplar's block title), centred, with a raised "+" after Cd34 as v1
  xh <- (P0[k] + P1[k]) / 2; sup <- COLS[[k]]$sup
  wl <- tw(COLS[[k]]$label, FT); ws <- if (is.null(sup)) 0 else tw(sup, FT) + 0.05; x0l <- xh - (wl + ws) / 2
  g <- g + txt(x0l, YH, COLS[[k]]$label, size = FT, hjust = 0, vjust = 0)
  if (!is.null(sup)) g <- g + txt(x0l + wl + 0.05, YH + 0.75 * SC, sup, size = FT, hjust = 0, vjust = 0)
  # page2: bracketed group labels
  for (gr in c("Snapshot baselines", "References")) {
    ii <- which(R$group == gr); bx0 <- x[min(ii)] - BW / 2; bx1 <- x[max(ii)] + BW / 2
    g <- g + annotate("segment", x = c(bx0, bx0, bx1), xend = c(bx1, bx0, bx1), y = c(YBR, YBR, YBR), yend = c(YBR, YBR - BTK, YBR - BTK),
                      linewidth = lw(SW_ERR), colour = INK, lineend = "butt") +
             txt((bx0 + bx1) / 2, YGL, gr, size = FT, vjust = 0)
    GLB[[length(GLB) + 1]] <- data.frame(k = k, gr = gr, x0 = (bx0 + bx1) / 2 - tw(gr, FT) / 2, x1 = (bx0 + bx1) / 2 + tw(gr, FT) / 2, bx0 = bx0, bx1 = bx1)
  }
  xmin_all <- min(xmin_all, min(x - 0.3 - tw(R$name, FT) * cos(ANG * pi / 180)) - 0.6)
}
xtt <- P0[1] - TKL - 0.35 - labw - 0.8
for (j in 1:2) g <- g + txt(xtt - (2 - j) * LP, (DT + DB) / 2, TITLE[j], size = FT, angle = 90, vjust = 0)
xmin_all <- min(xmin_all, xtt - 2 * LP + 0.2)
GLB <- do.call(rbind, GLB)
gate("group labels: last three bars are the references, OT-CFM..scDiffEq the snapshot baselines",
     c(R$name[R$group == "Snapshot baselines"], "|", R$name[R$group == "References"]),
     c("OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "|", "WOT (default)", "CoSpar (default)", "Lineage-supervised"))
gate("group labels of one plot at least 1 mm apart", all(GLB$x0[GLB$gr == "References"] - GLB$x1[GLB$gr == "Snapshot baselines"] >= 1.0), TRUE)
gate("brackets of one plot at least 1 mm apart", all(GLB$bx0[GLB$gr == "References"] - GLB$bx1[GLB$gr == "Snapshot baselines"] >= 1.0), TRUE)
gate("group labels inside their plot's span (next plot's tick labels clear by 1 mm)", all(GLB$x1 <= c(P0[-1] - TKL - 0.35 - labw - 1.0, P1[3] + 0.6)[GLB$k]), TRUE)
gate("bracket ends at least 1 mm above the highest error bar of their bars", (YBR - BTK) - yv(max(hi[R$group != "Chreode", ])) >= 1.0, TRUE)
gate("page3: heads (with the raised +) inside their plot's width", all(sapply(1:3, function(k)
  tw(COLS[[k]]$label, FT) + (if (is.null(COLS[[k]]$sup)) 0 else tw(COLS[[k]]$sup, FT) + 0.05) <= PW)), TRUE)
gate("page3: third head", COLS[[3]]$label, "CoSpar’s cells")
gate("y title within the plot height", max(tw(TITLE, FT)) <= YT - YB, TRUE)
gate("tilted names clear of each other (pitch across the slant > 1.2 x line height)", PC * sin(ANG * pi / 180) > 1.2 * FT * 0.3528, TRUE)
YNB <- YN - max(tw(R$name, FT)) * sin(ANG * pi / 180) - 0.6
Y0 <- YNB; X0 <- xmin_all; X1 <- P1[3] + 0.6
gate("width within the 180-mm page", X1 - X0 <= 180, TRUE)
dir.create(dirname(OUTD), showWarnings = FALSE, recursive = TRUE)
cat(sprintf("BW %.4f width %.4f height %.4f\n", BW, X1 - X0, -Y0))
if (Sys.getenv("B_DRY") == "1") { df <- do.call(rbind, GATES$rows); print(df[!df$pass, c("item", "got")]); quit(save = "no") }
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, X0, X1, Y0, 0)
cat(sprintf("X0 %.2f P0 %s X1 %.2f YT %.2f YB %.2f Y0 %.2f\n", X0, paste(sprintf("%.2f", P0), collapse = " "), X1, YT, YB, Y0))
