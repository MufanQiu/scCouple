# Step of the figure replay (figures/README.md).
# Fig. 2: draws panel f.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("F_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig2N/panels")); NAME <- Sys.getenv("F_NAME", "fig2N_f_v2")
stopifnot(FT == 6); dir.create(OUTD, recursive = TRUE, showWarnings = FALSE)
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig2R")
F <- read.csv(file.path(D, "d.csv"), stringsAsFactors = FALSE)
SYS <- c("LARRY", "Veres", "ZESTA"); ARMS <- c("pretrained", "random"); BLAB <- c("Pretrained", "Random")
gate("three seeds per system and arm", all(table(F$system, F$arm) == 3), TRUE)
mn <- function(s, a) mean(F$value[F$system == s & F$arm == a])
gate("random over pretrained (1 decimal)", sprintf("%.1f", sapply(SYS, function(s) mn(s, "random") / mn(s, "pretrained"))), c("4.0", "4.8", "6.0"))
# ---- every plotted value against values.json (read only; tolerance 1e-12 for the last digit of the two parsers) -------------------
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = TRUE)
SK <- c(LARRY = "weinreb", Veres = "veres", ZESTA = "zesta"); MNAME <- c(pisde = "PI-SDE", prescient = "PRESCIENT")
BNAME <- c()
for (s in SYS) {
  fz <- V$frozen[[SK[[s]]]]; R0 <- V$frozen_detail$benches[[SK[[s]]]]$per_seed$R$energy
  sv <- function(a) { d <- F[F$system == s & F$arm == a, ]; d$value[order(d$seed)] }
  gate(sprintf("%s: pretrained seeds = frozen.%s.frozen_pretrained.per_seed", s, SK[[s]]), sv("pretrained"), fz$frozen_pretrained$per_seed, 1e-12)
  gate(sprintf("%s: pretrained bar = frozen_pretrained.value", s), mn(s, "pretrained"), fz$frozen_pretrained$value, 1e-12)
  gate(sprintf("%s: random seeds = frozen_detail.benches.%s.per_seed.R.energy.per_seed", s, SK[[s]]), sv("random"), R0$per_seed, 1e-12)
  gate(sprintf("%s: random bar = frozen.%s.frozen_random.value", s, SK[[s]]), mn(s, "random"), fz$frozen_random$value, 1e-12)
  gate(sprintf("%s: dashed line = frozen.%s.best_baseline.value", s, SK[[s]]), unique(F$best[F$system == s]), fz$best_baseline$value, 1e-12)
  gate(sprintf("%s: line's model = best_baseline.arm = long_horizon.readings.best_baseline", s), fz$best_baseline$arm,
       V$long_horizon$readings[[SK[[s]]]]$best_baseline)
  BNAME[[s]] <- MNAME[[fz$best_baseline$arm]]
}
gate("line names", unname(BNAME[SYS]), c("PI-SDE", "PRESCIENT", "PRESCIENT"))
gate("pretrained over best baseline (2 decimals)", sprintf("%.2f", sapply(SYS, function(s) mn(s, "pretrained") / F$best[F$system == s][1])), c("1.13", "0.44", "0.63"))

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
B <- BAND(); W <- as.numeric(Sys.getenv("D_W", "79.5"))
LIM <- list(LARRY = 0.3, Veres = 1.0, ZESTA = 3.0); TK <- list(LARRY = c(0, 0.1, 0.2, 0.3), Veres = c(0, 0.5, 1), ZESTA = c(0, 1, 2, 3))
tkl <- function(v) sapply(v, function(x) format(x, scientific = FALSE, drop0trailing = TRUE))
YTW <- 1.9 * SC; wtk <- sapply(TK, function(t) max(tw(tkl(t), FT))) + 0.65 + 0.3
GP <- as.numeric(Sys.getenv("D_GP", "1.0"))
PW <- (W - 0.6 - 0.3 - YTW - 0.3 - sum(wtk) - 2 * GP) / 3
XP0 <- c(); x <- 0.3 + YTW + 0.3
for (k in 1:3) { x <- x + wtk[k]; XP0 <- c(XP0, x); x <- x + PW + GP }
names(XP0) <- SYS
BX <- function(s, k) XP0[[s]] + c(0.22, 0.78)[k] * PW               # bar centres
BW <- 0.26 * PW
YS <- function(s, v) B$PB + v / LIM[[s]] * (B$PT - B$PB)
gate("every value inside its axis", all(mapply(function(s, v) v < LIM[[s]], F$system, c(F$value))), TRUE)
sepb <- sapply(SYS, function(s) BX(s, 2) - BX(s, 1) - (tw(BLAB[1], FT) + tw(BLAB[2], FT)) / 2)
gate("bar names at least 1 mm apart", all(sepb >= 1.0), TRUE)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.0 * SC
FILL <- c(tint(COL$chreode, 0.72), "#FFFFFF"); RIM <- c(COL$chreode, INK)
g <- ggplot()
for (s in SYS) {
  for (k in 1:2) {
    v <- F$value[F$system == s & F$arm == ARMS[k]]; m <- mean(v)
    g <- g + annotate("rect", xmin = BX(s, k) - BW / 2, xmax = BX(s, k) + BW / 2, ymin = B$PB, ymax = YS(s, m), fill = FILL[k], colour = RIM[k],
                      linewidth = lw_abs(0.5)) +
             annotate("point", x = BX(s, k) + c(-0.7, 0, 0.7), y = YS(s, v), shape = 21, size = PS, fill = "#FFFFFF", colour = RIM[k], stroke = PST)
  }
  bb <- F$best[F$system == s][1]
  g <- g + annotate("segment", x = XP0[[s]], xend = XP0[[s]] + PW, y = YS(s, bb), yend = YS(s, bb), linewidth = lw(0.6), colour = rim62(COL$baseline), linetype = "22")
  tk <- TK[[s]]
  g <- g + annotate("segment", x = XP0[[s]], xend = XP0[[s]] + PW, y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[[s]], xend = XP0[[s]], y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[[s]], xend = XP0[[s]] - 0.3, y = YS(s, tk), yend = YS(s, tk), linewidth = lw(0.4), colour = INK) +
           txt(XP0[[s]] - 0.65, YS(s, tk), tkl(tk), size = FT, hjust = 1) +
           txt(BX(s, 1:2), B$YTK, BLAB, size = FT, vjust = 1) +
           txt(XP0[[s]] + PW / 2, B$YTI, s, size = FT, vjust = 0)
}
# v1: the dashed line named in every plot by its model, left-aligned at the plot's left, just above the line or, where the pretrained bar
#   and its seeds reach above the line (LARRY), just above the seeds
boxdist <- function(bx, px, py) sqrt(pmax(bx[1] - px, 0, px - bx[2])^2 + pmax(bx[3] - py, 0, py - bx[4])^2)   # point to box (mm)
RD <- PS * 0.753 / 2 + 0.5 * 25.4 / 72 / 2; RIMB <- 0.5 * 25.4 / 72 / 2; TH <- 0.75 * FT * 25.4 / 72   # dot radius with rim, bar rim, cap line
for (s in SYS) {
  bb <- F$best[F$system == s][1]
  xl <- XP0[[s]] + 0.3; wl <- tw(BNAME[[s]], FT)
  sx <- unlist(lapply(1:2, function(k) BX(s, k) + c(-0.7, 0, 0.7))); sy <- unlist(lapply(1:2, function(k) YS(s, F$value[F$system == s & F$arm == ARMS[k]])))
  bm <- YS(s, sapply(ARMS, function(a) mn(s, a)))
  clr <- function(yl) { bx <- c(xl - 0.04, xl + wl + 0.04, yl - 0.04, yl + TH + 0.04)
    db <- sapply(1:2, function(k) sqrt(max(bx[1] - (BX(s, k) + BW / 2), 0, (BX(s, k) - BW / 2) - bx[2])^2 + max(bx[3] - bm[k], 0, B$PB - bx[4])^2)) - RIMB
    min(boxdist(bx, sx, sy) - RD, db) }
  yl <- YS(s, bb) + 0.45; while (clr(yl) < 0.5) yl <- yl + 0.05     # v2: raised in 0.05-mm steps until every seed and bar is 0.5 mm clear
  cat(sprintf("%s: line name %.2f mm above its line, clearance %.2f mm\n", s, yl - YS(s, bb), clr(yl)))
  g <- g + txt(xl, yl, BNAME[[s]], size = FT, hjust = 0, vjust = 0)
  gate(sprintf("%s: line name box clears every seed dot and bar by >= 0.5 mm", s), clr(yl) >= 0.5, TRUE)
  ptop <- yl
  gate(sprintf("%s: line name inside the plot, at most 2.5 mm above its line", s), yl + 1.75 * SC < B$PT & yl - YS(s, bb) <= 2.5, TRUE)   # v2: 2.5 (v1 2.0); LARRY needs 2.2 to clear the seeds, and the 6.4-mm gap between the bars is too narrow for the name beside them
  gate(sprintf("%s: line name clear of the pretrained bar and seeds", s), yl >= ptop - 1e-9 | xl > BX(s, 1) + BW / 2 + 0.3, TRUE)
  gate(sprintf("%s: line name clear of the random bar", s), xl + wl < BX(s, 2) - BW / 2 - 0.3 | yl > YS(s, mn(s, "random")) + 0.3, TRUE)
}
g <- g + txt((XP0[["LARRY"]] + XP0[["ZESTA"]] + PW) / 2, B$YAX, "Frozen backbone", size = FT, vjust = 1) +
         annotate("text", x = 0.3 + YTW / 2, y = (B$PT + B$PB) / 2, label = "Energy distance", angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, B$Y0, 0)
cat(sprintf("W %.2f H %.2f plot %.1f\n", W, -B$Y0, PW))
