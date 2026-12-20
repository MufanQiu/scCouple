# Step of the figure replay (figures/README.md).
# Extended Data Fig. 1: draws panel b.
# Extended Data Fig. 1 b, v1b: v1 with the axis title "Distance to empty-cell state",
#   the word the text uses for the encoder's output (Results, Methods); nothing else changed. v1 header follows.
# Extended Data Fig. 1 b, collapse towards an empty cell, sample v1.
# Form: one small plot per study, distance from a cell's code to the code of an empty cell relative to that distance at full
#   depth (1, no collapse; grey line) against molecules per cell (log axis, thinned depths; "Full" after an axis break, 1 by construction),
#   four encoders as lines with points in a's encoding. The page's key (four encoders) stands in the right column; the plots take the rest of
#   the row so the row holds no empty block.
# Names: "Distance to empty-cell code", "Molecules per cell", encoder names
#   "Count splitting", "Gaussian reconstruction", "Masked genes", "Count VAE". Data:
#   data/edR/ed1_curves.csv (export_ed1.py); every plotted value is gated again against values.json encoder_objectives.depth.curves.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("B_NAME", "ed1_b_v1b")
DD <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR")
CU <- read.csv(file.path(DD, "ed1_curves.csv"), stringsAsFactors = FALSE, colClasses = c(depth = "character"))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$encoder_objectives$depth
TGT <- c("W", "C", "M"); STUDY <- c(W = "LARRY", C = "CellTag-multi", M = "Watermelon")
THIN <- c("3000", "1000", "300", "100", "30", "10"); DEP <- c("full", THIN)
EN <- data.frame(key = c("s1xe", "mkxe", "s0rxe", "s2xe"), fill = c("#FFFFFF", COL$reference, COL$ref_line, COL$chreode),
                 rim = c(COL$ref_line, rim62(COL$reference), rim62(COL$ref_line), rim62(COL$chreode)),
                 line = c(COL$ref_line, COL$reference, COL$ref_line, COL$chreode), lt = c("22", "solid", "solid", "solid"),
                 shape = c(22, 24, 22, 21), psf = c(1, 0.85, 1, 1), dodge = c(1.5, 0.5, -0.5, -1.5),
                 name = c("Count VAE", "Masked genes", "Gaussian reconstruction", "Count splitting"), stringsAsFactors = FALSE)
for (t in TGT) for (e in EN$key) for (d in DEP) {
  r <- CU[CU$target == t & CU$encoder == e & CU$depth == d, ]; v <- V$curves[[t]][[e]]$collapse[[d]]
  gate(sprintf("distance to empty-cell state %s %s %s = values.json curves", t, e, d), r$col, v$value)
}
gate("values.json encoder names in key order", sapply(EN$key, function(k) V$encoders[[k]]), c("count VAE", "masked genes", "Gaussian reconstruction", "count splitting"))
# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
B <- BAND(); W <- 180
YLIM <- c(0.2, 1.1); YTK <- c(0.2, 0.4, 0.6, 0.8, 1.0); YTT <- c("Distance to", "empty-cell state")
LP <- 1.9 * SC; YTW <- length(YTT) * LP; GP <- 2.6; PS <- 1.15 * SC; PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75)
wtk <- max(tw(sprintf("%.1f", YTK), FT)) + 0.65 + 0.3
KGW <- 4.0; KW <- 0.6 + KGW + 0.8 + max(tw(EN$name, FK)) + 0.3                # key column
XL0 <- 0.3 + YTW + 0.3 + wtk; PW <- (W - KW - 2.0 - XL0 - 2 * GP) / 3
XP0 <- XL0 + (0:2) * (PW + GP); names(XP0) <- TGT
LD <- log10(c(10, 3000))
xdep <- function(x0, pw, d, f1, ffull) ifelse(d == "full", x0 + ffull * pw,
  x0 + 0.06 * pw + (log10(suppressWarnings(as.numeric(d))) - LD[1]) / diff(LD) * (f1 - 0.10) * pw)
SM <- list(f1 = 0.82, full = 0.92, brk = 0.865)
ys <- function(v) B$PB + (v - YLIM[1]) / diff(YLIM) * (B$PT - B$PB)
gate("every distance inside the axis", all(CU$col > YLIM[1] & CU$col < YLIM[2]), TRUE)
gate("y title lines fit the plot height", max(tw(YTT, FT)) <= B$PT - B$PB, TRUE)
xaxis <- function(x0, pw, brks) {
  cuts <- sort(c(x0, x0 + brks * pw - 0.45, x0 + brks * pw + 0.45, x0 + pw)); segs <- matrix(cuts, ncol = 2, byrow = TRUE)
  out <- list(annotate("segment", x = segs[, 1], xend = segs[, 2], y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "butt"))
  for (b in brks) { xb <- x0 + b * pw
    out[[length(out) + 1]] <- annotate("segment", x = xb + c(-0.75, 0.15), xend = xb + c(-0.15, 0.75), y = B$PB - 0.55, yend = B$PB + 0.55,
                                       linewidth = lw(0.3), colour = INK) }
  out
}
XTK <- c(10, 100, 1000); XTL <- c("10", "100", "1,000")
g <- ggplot()
for (t in TGT) {
  x0 <- XP0[[t]]
  g <- g + annotate("segment", x = x0, xend = x0 + PW, y = ys(1), yend = ys(1), linewidth = lw(0.3), colour = COL$grid)
  for (i in seq_len(nrow(EN))) {
    e <- EN[i, ]; r <- CU[CU$target == t & CU$encoder == e$key, ]; r <- r[match(DEP, r$depth), ]; th <- r[r$depth != "full", ]
    g <- g + annotate("path", x = xdep(x0, PW, th$depth, SM$f1, SM$full), y = ys(th$col), linewidth = lw(0.4), colour = e$line, linetype = e$lt) +
             annotate("point", x = xdep(x0, PW, r$depth, SM$f1, SM$full) + ifelse(r$depth == "full", e$dodge * 0.55, 0), y = ys(r$col),
                      shape = e$shape, size = PS * e$psf, fill = e$fill, colour = e$rim, stroke = PST)
  }
  g <- g + xaxis(x0, PW, SM$brk) +
           annotate("segment", x = x0, xend = x0, y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = x0, xend = x0 - 0.3, y = ys(YTK), yend = ys(YTK), linewidth = lw(0.4), colour = INK) +
           annotate("segment", x = c(xdep(x0, PW, XTK, SM$f1, SM$full), x0 + SM$full * PW), xend = c(xdep(x0, PW, XTK, SM$f1, SM$full), x0 + SM$full * PW),
                    y = B$PB, yend = B$PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(c(xdep(x0, PW, XTK, SM$f1, SM$full), x0 + SM$full * PW), B$YTK, c(XTL, "Full"), size = FT, vjust = 1) +
           txt(x0 + PW / 2, B$YTI, STUDY[[t]], size = FT, vjust = 0)
  if (t == "W") g <- g + txt(x0 - 0.65, ys(YTK), sprintf("%.1f", YTK), size = FT, hjust = 1)
}
g <- g + txt((XP0[["W"]] + XP0[["M"]] + PW) / 2, B$YAX, "Molecules per cell", size = FT, vjust = 1)
for (q in seq_along(YTT)) g <- g + annotate("text", x = 0.3 + (q - 0.5) * LP, y = (B$PT + B$PB) / 2, label = YTT[q], angle = 90, size = fs(FT),
                                            family = FAM, vjust = 0.5)
KO <- c("s2xe", "s0rxe", "mkxe", "s1xe"); KP <- 2.4 * SC; kx <- W - KW + 0.6
ky <- (B$PT + B$PB) / 2 + (length(KO) - 1) * KP / 2
for (q in seq_along(KO)) {
  e <- EN[EN$key == KO[q], ]; yy <- ky - (q - 1) * KP
  g <- g + annotate("segment", x = kx, xend = kx + KGW, y = yy, yend = yy, linewidth = lw(0.4), colour = e$line, linetype = e$lt) +
           annotate("point", x = kx + KGW / 2, y = yy, shape = e$shape, size = PS * e$psf, fill = e$fill, colour = e$rim, stroke = PST) +
           txt(kx + KGW + 0.8, yy, e$name, size = FK, hjust = 0)
}
gate("key inside the canvas", kx + KGW + 0.8 + max(tw(EN$name, FK)) <= W - 0.2, TRUE)
gate("tick labels of neighbouring decades at least 1 mm apart", min(diff(xdep(0, PW, XTK, SM$f1, SM$full))) - max(tw(XTL, FT)) >= 1.0, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, B$Y0, 0)
cat(sprintf("W %.1f H %.1f small plot %.1f key %.1f\n", W, -B$Y0, PW, KW))
