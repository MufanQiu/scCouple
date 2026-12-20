# Step of the figure replay (figures/README.md).
# Extended Data Fig. 3: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("B_NAME", "ed2_b_v2")
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR")
B <- read.csv(file.path(D, "ed2_b.csv"), stringsAsFactors = FALSE); N <- read.csv(file.path(D, "ed2_b_counts.csv"), stringsAsFactors = FALSE)
SYS <- c("LARRY", "Veres", "ZESTA")
gate("81 values (9 scales x 3 scores x 3 systems)", nrow(B), 81L)
MS <- list(list("energy", "Energy distance", c(-0.03, 0.5), c(0, 0.2, 0.4)), list("mmd", "MMD²", c(0, 0.07), c(0, 0.02, 0.04, 0.06)),
           list("w2", "2-Wasserstein distance", c(4, 10), c(4, 6, 8, 10)))
SCOL <- c(INK, COL$reference, COL$baseline); SHP <- c(21, 22, 24)
KL <- sprintf("%s (%s cells)", SYS, sapply(SYS, function(s) { n <- N[N$system == s, ]; if (n$n_min == n$n_max) fmt_int(n$n_min) else paste0(fmt_int(n$n_min), "–", fmt_int(n$n_max)) }))
gate("key text", KL, c("LARRY (5,650 cells)", "Veres (713–1,238 cells)", "ZESTA (113–234 cells)"))
BD <- BAND(); W <- as.numeric(Sys.getenv("B_W", "NA")); stopifnot(is.finite(W))
tkl <- function(v) sapply(v, function(x) format(x, scientific = FALSE, drop0trailing = TRUE))
wtk <- sapply(MS, function(m) max(tw(tkl(m[[4]]), FT))) + 0.65 + 0.3
GP <- 3.0; RM <- 1.8                                               # v2: no key column; right margin for the third title
PW <- (W - RM - sum(wtk) - 2 * GP - 0.3) / 3
XP0 <- c(); x <- 0.3
for (k in 1:3) { x <- x + wtk[k]; XP0 <- c(XP0, x); x <- x + PW + GP }
XR <- c(0.42, 1.58); XS <- function(k, v) XP0[k] + (v - XR[1]) / diff(XR) * PW
YS <- function(k, v) BD$PB + (v - MS[[k]][[3]][1]) / diff(MS[[k]][[3]]) * (BD$PT - BD$PB)
PS <- 1.05 * SC
g <- ggplot()
for (k in 1:3) {
  m <- MS[[k]]; d <- B[B$measure == m[[1]], ]
  gate(sprintf("%s: every value inside the axis", m[[2]]), all(d$value > m[[3]][1] & d$value < m[[3]][2]), TRUE)
  g <- g + annotate("segment", x = XS(k, 1), xend = XS(k, 1), y = BD$PB, yend = BD$PT, linewidth = lw(0.45), colour = INK, linetype = "22")
  for (q in 3:1) {
    e <- d[d$system == SYS[q], ]; e <- e[order(e$scale), ]
    g <- g + annotate("path", x = XS(k, e$scale), y = YS(k, e$value), linewidth = lw(0.6), colour = SCOL[q]) +
             annotate("point", x = XS(k, e$scale), y = YS(k, e$value), shape = SHP[q], size = PS * ifelse(SHP[q] == 24, 0.9, 1), fill = SCOL[q],
                      colour = if (q == 1) INK else rim62(SCOL[q]), stroke = PST)
  }
  tk <- m[[4]]; xt <- c(0.5, 1, 1.5)
  g <- g + annotate("segment", x = XP0[k], xend = XP0[k] + PW, y = BD$PB, yend = BD$PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[k], xend = XP0[k], y = BD$PB, yend = BD$PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[k], xend = XP0[k] - 0.3, y = YS(k, tk), yend = YS(k, tk), linewidth = lw(0.4), colour = INK) +
           txt(XP0[k] - 0.65, YS(k, tk), tkl(tk), size = FT, hjust = 1) +
           annotate("segment", x = XS(k, xt), xend = XS(k, xt), y = BD$PB, yend = BD$PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(XS(k, xt), BD$YTK, tkl(xt), size = FT, vjust = 1) +
           txt(XP0[k] + PW / 2, BD$YTI, m[[2]], size = FT, vjust = 0)
}
# the minimum of each line
amin <- sapply(1:3, function(k) sapply(SYS, function(s) { e <- B[B$measure == MS[[k]][[1]] & B$system == s, ]; e$scale[which.min(e$value)] }))
gate("minima: energy and MMD² at 1, 2-Wasserstein at 0.9, 0.6, 0.5", c(amin), c(1, 1, 1, 1, 1, 1, 0.9, 0.6, 0.5))
g <- g + txt((XP0[1] + XP0[3] + PW) / 2, BD$YAX, "Variance scale", size = FT, vjust = 1)
# v2: the key in two lines under the axis title, the block centred under the plots (v1's glyphs: 4-mm line, mark at its middle, text 0.8 mm after)
KE <- 4.0 + 0.8 + tw(KL, FK); KG <- 2.5
L1W <- KE[1] + KG + KE[2]; kx0 <- (XP0[1] + XP0[3] + PW) / 2 - max(L1W, KE[3]) / 2
KX <- c(kx0, kx0 + KE[1] + KG, kx0); ky1 <- BD$YAX - 1.75 * SC - 1.5; KY <- c(ky1, ky1, ky1 - 2.4 * SC)
for (q in 1:3) {
  kx <- KX[q]; yy <- KY[q]
  g <- g + annotate("segment", x = kx, xend = kx + 4.0, y = yy, yend = yy, linewidth = lw(0.6), colour = SCOL[q]) +
           annotate("point", x = kx + 2.0, y = yy, shape = SHP[q], size = PS * ifelse(SHP[q] == 24, 0.9, 1), fill = SCOL[q], colour = if (q == 1) INK else rim62(SCOL[q]), stroke = PST) +
           txt(kx + 4.8, yy, KL[q], size = FK, hjust = 0)
}
Y0B <- KY[3] - 1.75 * SC / 2 - 0.6
gate("key inside the canvas", kx0 >= 0.3 & kx0 + max(L1W, KE[3]) <= W - 0.3, TRUE)
TT <- sapply(MS, function(m) tw(m[[2]], FT)); TC <- XP0 + PW / 2
gate("plot titles at least 1 mm apart", all(diff(TC) - (TT[-1] + TT[-3]) / 2 >= 1.0), TRUE)
gate("third plot title inside the canvas (0.3 mm margin)", TC[3] + TT[3] / 2 <= W - 0.3, TRUE)
gate("x axes on c's band (BAND_PH set)", Sys.getenv("BAND_PH") != "", TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0B, 0)
cat(sprintf("W %.2f H %.3f plot %.2f x %.2f\n", W, -Y0B, PW, BD$PT - BD$PB))
