# Step of the figure replay (figures/README.md).
# Fig. 2: writes the data tables that the panel scripts draw; draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
stopifnot(FT == 6)
OUTD <- Sys.getenv("C_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig2N/panels")); NAME <- Sys.getenv("C_NAME", "fig2N_c_v2b")
dir.create(OUTD, recursive = TRUE, showWarnings = FALSE)
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = TRUE)
VR <- V$long_horizon$methods_variance_ratio
SYSK <- c("weinreb", "veres", "zesta"); SYS <- c("LARRY", "Veres", "ZESTA")
M <- data.frame(key = c("pretrained", "pisde", "prescient"), name = c("Chreode (pretrained)", "PI-SDE", "PRESCIENT"),
                fill = c(COL$chreode, COL$baseline, COL$reference), stringsAsFactors = FALSE)
gate("time courses in values.json order", names(VR$pretrained), SYSK)
VAL <- matrix(NA, 3, 3, dimnames = list(M$key, SYSK)); LO <- VAL; HI <- VAL
for (m in M$key) for (s in SYSK) {
  r <- VR[[m]][[s]]
  gate(sprintf("%s %s: three seeds", m, s), length(r$per_seed), 3)
  gate(sprintf("%s %s: bar = methods_variance_ratio value = mean of the seeds (1e-12)", m, s), mean(r$per_seed), r$value, 1e-12)
  VAL[m, s] <- r$value; LO[m, s] <- min(r$per_seed); HI[m, s] <- max(r$per_seed)
}
gate("readings.variance_ratio.pretrained = the Chreode bars", sapply(SYSK, function(s) V$long_horizon$readings[[s]]$variance_ratio$pretrained$value),
     VAL["pretrained", ], 0)
gate("expected: PI-SDE 0.89 / 0.67 / 0.45", sprintf("%.2f", VAL["pisde", ]), c("0.89", "0.67", "0.45"))
gate("expected: PRESCIENT 0.89 / 0.70 / 0.48", sprintf("%.2f", VAL["prescient", ]), c("0.89", "0.70", "0.48"))
gate("expected: Chreode 1.00 / 0.97 / 0.97", sprintf("%.2f", VAL["pretrained", ]), c("1.00", "0.97", "0.97"))
gate("text: published models as low as 45 %, Chreode at least 97 % (rounded)", c(round(100 * min(VAL[2:3, ])), round(100 * min(VAL[1, ]))), c(45, 97))

# ---- geometry (mm), from Figure 3 c v4 ----------------------------------------------------------------------------------------------------
BW <- as.numeric(Sys.getenv("C_BW", "2.05")); PC <- 4 * BW; XM <- 0.6; YM <- 0.6
YT <- -1.2; TKL <- 0.3; NG <- 0.35; LH <- 1.75 * SC; BOT <- 0.3                # v2: level names NG under the ticks, line height LH, margin BOT
H <- as.numeric(if (nzchar(Sys.getenv("C_TH"))) Sys.getenv("C_TH") else if (Sys.getenv("C_DRY") != "1" && file.exists(file.path(OUTD, "fig2N_d_v2b_w.svg"))) { s <- paste(readLines(file.path(OUTD, "fig2N_d_v2b_w.svg"), n = 5, warn = FALSE), collapse = " "); round(as.numeric(gsub("[^0-9.]", "", regmatches(s, regexpr("height='[0-9.]+pt'", s)))) * 25.4 / 72, 2) } else "37.59") - (-YT + 2 * YM + TKL + NG + LH + BOT)   # v2: plot height solved for the panel height C_TH
n <- length(SYS); PW <- 2 * XM + n * PC
AX <- list(min = 0, max = 1.1, ticks = c(0, 0.5, 1), lab = c("0", "0.5", "1"), title = "Variance ratio")
DT <- YT - YM; DB <- DT - H; YB <- DB - YM
yk <- function(v) DB + (v - AX$min) / (AX$max - AX$min) * H
P0 <- 0; P1 <- P0 + PW
xc <- P0 + XM + (seq_len(n) - 0.5) * PC                              # category centres
gate("every seed inside the axis", all(LO > AX$min & HI < AX$max), TRUE)
SW_BAR <- 0.3; SW_ERR <- 0.3; SW_AX <- 0.4; SW_REF <- 0.3
gate("strokes at least 0.5 pt", all(c(SW_BAR, SW_ERR, SW_AX, SW_REF) * LSC >= 0.5 - 1e-9), TRUE)
EDGE <- "#333333"; REF <- "#8C8C8C"
bar <- function(g, x0, x1, y0, y1, fill, edge)
  g + annotate("rect", xmin = x0, xmax = x1, ymin = pmin(y0, y1), ymax = pmax(y0, y1), fill = fill, colour = edge, linewidth = lw(SW_BAR))
err <- function(g, x, lo, hi) { cw <- 0.55 * BW / 2
  g + annotate("segment", x = x, xend = x, y = lo, yend = hi, linewidth = lw(SW_ERR), colour = INK) +
      annotate("segment", x = x - cw, xend = x + cw, y = lo, yend = lo, linewidth = lw(SW_ERR), colour = INK) +
      annotate("segment", x = x - cw, xend = x + cw, y = hi, yend = hi, linewidth = lw(SW_ERR), colour = INK) }
g <- ggplot()
for (q in 1:3) {                                                    # bars of one category touch: offsets -1.5, -0.5, +0.5 bar widths
  x0 <- xc + (q - 2.5) * BW
  g <- bar(g, x0, x0 + BW, rep(yk(0), n), yk(VAL[q, ]), M$fill[q], EDGE)
  g <- err(g, x0 + BW / 2, yk(LO[q, ]), yk(HI[q, ]))
}
# observed variance: grey dashed line at 1 across the plot, drawn over the bars as v4's reference line
g <- g + annotate("segment", x = P0, xend = P1, y = yk(1), yend = yk(1), linewidth = lw(SW_REF), colour = REF, linetype = "42")
# axes
xt <- P0 - TKL - 0.35; YN <- YB - TKL - NG
g <- g + annotate("segment", x = P0, xend = P1, y = YB, yend = YB, linewidth = lw(SW_AX), colour = INK, lineend = "square") +
         annotate("segment", x = P0, xend = P0, y = YB, yend = YT, linewidth = lw(SW_AX), colour = INK, lineend = "square") +
         annotate("segment", x = P0, xend = P0 - TKL, y = yk(AX$ticks), yend = yk(AX$ticks), linewidth = lw(SW_AX), colour = INK) +
         txt(xt, yk(AX$ticks), AX$lab, size = FT, hjust = 1, vjust = 0.5) +
         annotate("segment", x = xc, xend = xc, y = YB, yend = YB - TKL, linewidth = lw(SW_AX), colour = INK) +
         txt(xc, YN, SYS, size = FT, hjust = 0.5, vjust = 1)                  # v2: names level, centred under their categories
gate("level names clear of each other (pitch - widest name >= 1 mm)", PC - max(tw(SYS, FT)) >= 1.0, TRUE)
xtt <- xt - max(tw(AX$lab, FT)) - 0.8
g <- g + txt(xtt, (DT + DB) / 2, AX$title, size = FT, angle = 90, vjust = 0)
gate("y title within the plot height", tw(AX$title, FT) <= YT - YB, TRUE)
X0 <- min(xtt - 2.15 * SC + 0.2, min(xc - tw(SYS, FT) / 2) - 0.6)
# key at the right, top-aligned with the plot: swatch, name, one method a line (v4's swatch drawing)
KW <- 3.2; KH <- 1.3; KG <- 0.8; LP <- 2.15 * SC; KX <- P1 + 2.0; KY <- (DT + DB) / 2 + (1 - 0:2) * LP   # v2b: the three key lines centred on the plot's height
for (q in 1:3) g <- bar(g, KX, KX + KW, KY[q] - KH / 2, KY[q] + KH / 2, M$fill[q], EDGE)
g <- g + txt(KX + KW + KG, KY, M$name, size = FT, hjust = 0, vjust = 0.5)
gate("key clear of the tallest error bar's dashed line region (key starts right of the plot)", KX > P1 + 1.0, TRUE)
X1 <- KX + KW + KG + max(tw(M$name, FT)) + 0.6
Y0 <- YN - LH - BOT
gate("width within the 180-mm page", X1 - X0 <= 180, TRUE)
if (Sys.getenv("C_DRY") == "1") {   # replay: dry mode, nothing drawn: the panel's width (it does not depend on C_TH) for d, which fills row 3
  f <- file.path(dirname(OUTD), paste0(NAME, "_size.json")); if (file.exists(f)) stop(f, " exists; never overwrite")
  writeLines(sprintf('{"width_mm": %.6f, "height_mm": %.6f}', X1 - X0, -Y0), f); quit(save = "no") }
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, X0, X1, Y0, 0)
cat(sprintf("W %.2f H %.2f plot %.1f x %.1f\n", X1 - X0, -Y0, PW, H))
