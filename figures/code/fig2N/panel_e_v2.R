# Step of the figure replay (figures/README.md).
# Fig. 2: draws panel e.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig2N/panels"); NAME <- Sys.getenv("C_NAME", "fig2N_e_v2")
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig2R")
C <- read.csv(file.path(D, "c.csv"), stringsAsFactors = FALSE); CP <- read.csv(file.path(D, "c_paired.csv"), stringsAsFactors = FALSE)
SYS <- c("LARRY", "Veres", "ZESTA"); BUD <- c(250, 500, 1000, 2000)
gate("three seeds per system, arm and budget", all(table(C$system, C$arm, C$steps) == 3), TRUE)
gate("printed folds at 250 steps", sprintf("%.1f", CP$ratio[CP$steps == 250][match(SYS, CP$system[CP$steps == 250])]), c("2.6", "2.8", "7.1"))
gate("pretrained mean below from scratch at every budget", all(sapply(SYS, function(s) all(sapply(BUD, function(b)
  mean(C$value[C$system == s & C$steps == b & C$arm == "pretrained"]) < mean(C$value[C$system == s & C$steps == b & C$arm == "scratch"]))))), TRUE)

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
B <- BAND(); W <- as.numeric(Sys.getenv("C_W", "98"))   # e v1: 98 mm, page v2's width (default was 95)
LIM <- list(LARRY = c(0.04, 1), Veres = c(0.15, 5), ZESTA = c(0.3, 25))
TK <- list(LARRY = c(0.05, 0.1, 0.2, 0.5), Veres = c(0.2, 0.5, 1, 2), ZESTA = c(0.5, 1, 2, 5, 10))
tkl <- function(v) sapply(v, function(x) format(x, scientific = FALSE, drop0trailing = TRUE))
YTW <- 1.9 * SC; wtk <- sapply(TK, function(t) max(tw(tkl(t), FT))) + 0.65 + 0.3   # tick-label room left of each plot
GP <- as.numeric(Sys.getenv("C_GP", "1.6"))                                                              # gap between a plot and the next one's tick labels
PW <- (W - 0.6 - 0.3 - YTW - 0.3 - sum(wtk) - 2 * GP) / 3                # plot width
XP0 <- c(); x <- 0.3 + YTW + 0.3
for (k in 1:3) { x <- x + wtk[k]; XP0 <- c(XP0, x); x <- x + PW + GP }
names(XP0) <- SYS
XS <- function(s, b) XP0[[s]] + (log2(b / 250) + 0.5) / 4 * PW          # budgets equally spaced, half a step of padding each side
YS <- function(s, v) B$PB + (log10(v) - log10(LIM[[s]][1])) / diff(log10(LIM[[s]])) * (B$PT - B$PB)
gate("every value inside its axis", all(mapply(function(s, v) v > LIM[[s]][1] & v < LIM[[s]][2], C$system, C$value)), TRUE)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.25 * SC
g <- ggplot()
for (s in SYS) {
  for (arm in c("scratch", "pretrained")) {
    m <- sapply(BUD, function(b) mean(C$value[C$system == s & C$steps == b & C$arm == arm]))
    g <- g + annotate("path", x = XS(s, BUD), y = YS(s, m), linewidth = lw(0.6), colour = COL$chreode, linetype = if (arm == "scratch") "solid" else "22")
    d <- C[C$system == s & C$arm == arm, ]
    g <- g + annotate("point", x = XS(s, d$steps) + (d$seed - 1) * 0.45, y = YS(s, d$value), shape = 21, size = PS,
                      fill = if (arm == "scratch") COL$chreode else "#FFFFFF", colour = if (arm == "scratch") rim62(COL$chreode) else COL$chreode, stroke = PST)
  }
  r <- CP$ratio[CP$system == s & CP$steps == 250]; top <- max(C$value[C$system == s & C$steps == 250])
  m1 <- mean(C$value[C$system == s & C$steps == 250 & C$arm == "scratch"]); m0 <- mean(C$value[C$system == s & C$steps == 250 & C$arm == "pretrained"])
  xb <- XS(s, 250) - 1.5; yt <- max(YS(s, top) + 0.9, YS(s, m1) + 0.6)
  g <- g + annotate("segment", x = xb, xend = xb, y = YS(s, m0), yend = yt - 0.25, linewidth = lw(0.4), colour = INK) +
           annotate("segment", x = xb, xend = xb + 0.35, y = YS(s, c(m0, m1)), yend = YS(s, c(m0, m1)), linewidth = lw(0.4), colour = INK) +
           txt(XP0[[s]] + 0.45, yt, sprintf("%.1f%s", r, TIMES), size = FT, hjust = 0, vjust = 0)
  gate(sprintf("%s fold label inside the plot", s), yt + 1.75 * SC <= B$PT + 0.2, TRUE)
  gate(sprintf("%s bracket clear of the 250-step dots and right of the axis", s), xb + 0.35 < XS(s, 250) - 0.45 - 0.6 & xb > XP0[[s]] + 0.5, TRUE)
  gate(sprintf("%s stem meets its label", s), xb > XP0[[s]] + 0.45 & xb < XP0[[s]] + 0.45 + tw(sprintf("%.1f%s", r, TIMES), FT), TRUE)
  tk <- TK[[s]]
  g <- g + annotate("segment", x = XP0[[s]], xend = XP0[[s]] + PW, y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[[s]], xend = XP0[[s]], y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[[s]], xend = XP0[[s]] - 0.3, y = YS(s, tk), yend = YS(s, tk), linewidth = lw(0.4), colour = INK) +
           txt(XP0[[s]] - 0.65, YS(s, tk), tkl(tk), size = FT, hjust = 1) +
           annotate("segment", x = XS(s, BUD), xend = XS(s, BUD), y = B$PB, yend = B$PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(XS(s, BUD), B$YTK, format(BUD, big.mark = ","), size = FT, vjust = 1) +
           txt(XP0[[s]] + PW / 2, B$YTI, s, size = FT, vjust = 0)
}
sep <- min(diff(XS("LARRY", BUD))) - max(tw(format(BUD, big.mark = ","), FT)); gate("step labels at least 1 mm apart", sep >= 1.0, TRUE)
XT <- "Fine-tuning steps (of 20,000)"; XC <- (XP0[["LARRY"]] + XP0[["ZESTA"]] + PW) / 2; XW <- tw(XT, FT)   # e v2: the title
gate("x title inside the panel width, >= 0.5 mm from both edges", XC - XW / 2 >= 0.5 & XC + XW / 2 <= W - 0.5, TRUE)
gate("x title clears the step labels above by >= 0.5 mm (line boxes)", (B$YTK - 1.75 * SC) - B$YAX >= 0.5 - 1e-9, TRUE)
gate("x title clears the Energy distance title by >= 0.5 mm", XC - XW / 2 - (0.3 + YTW) >= 0.5, TRUE)
cat(sprintf("x title: %.2f to %.2f mm of %.2f (width %.2f)\n", XC - XW / 2, XC + XW / 2, W, XW))
g <- g + txt(XC, B$YAX, XT, size = FT, vjust = 1) +
         annotate("text", x = 0.3 + YTW / 2, y = (B$PT + B$PB) / 2, label = "Energy distance", angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
# key in the first plot's empty upper right: from scratch (filled, solid), pretrained (open, dashed)
kx <- XP0[["LARRY"]] + PW - 0.3 - max(tw(c("From scratch", "Pretrained"), FK)) - 0.6 - 3.6
KLP <- 2.15 * SC; RD <- PS * 0.753 / 2 + 0.5 * 25.4 / 72 / 2; KH2 <- max(0.75 * FK * 25.4 / 72 / 2, RD)   # e v1: key pitch, dot radius, half line height
ky <- B$PT - 0.1 - KH2                                                 # e v1: key box 0.1 mm under the plot top (was ky = PT - 1.2, pitch 2.3 x SC)
for (q in 1:2) {
  yy <- ky - (q - 1) * KLP
  g <- g + annotate("segment", x = kx, xend = kx + 3.6, y = yy, yend = yy, linewidth = lw(0.6), colour = COL$chreode, linetype = c("solid", "22")[q]) +
           annotate("point", x = kx + 1.8, y = yy, shape = 21, size = PS, fill = c(COL$chreode, "#FFFFFF")[q], colour = c(rim62(COL$chreode), COL$chreode)[q], stroke = PST) +
           txt(kx + 3.6 + 0.6, yy, c("From scratch", "Pretrained")[q], size = FK, hjust = 0)
}
lr <- C[C$system == "LARRY" & C$steps >= 1000, ]
gate("key above LARRY's points at 1,000 and 2,000 steps", ky - KLP - 1.0 > max(YS("LARRY", lr$value)), TRUE)
boxdist <- function(bx, px, py) sqrt(pmax(bx[1] - px, 0, px - bx[2])^2 + pmax(bx[3] - py, 0, py - bx[4])^2)   # point to box (mm)
KB <- c(kx - 0.04, kx + 3.6 + 0.6 + max(tw(c("From scratch", "Pretrained"), FK)) + 0.04, ky - KLP - KH2 - 0.04, ky + KH2 + 0.04)
gate("key inside the LARRY plot", KB[1] > XP0[["LARRY"]] & KB[2] <= XP0[["LARRY"]] + PW & KB[4] <= B$PT, TRUE)
dL <- C[C$system == "LARRY", ]
dpt <- min(boxdist(KB, XS("LARRY", dL$steps) + (dL$seed - 1) * 0.45, YS("LARRY", dL$value)) - RD)
dln <- min(sapply(c("scratch", "pretrained"), function(arm) {
  m <- sapply(BUD, function(b) mean(dL$value[dL$steps == b & dL$arm == arm])); xs <- XS("LARRY", BUD); ys <- YS("LARRY", m)
  min(sapply(1:3, function(i) { t <- seq(0, 1, length.out = 400); min(boxdist(KB, xs[i] + t * (xs[i + 1] - xs[i]), ys[i] + t * (ys[i + 1] - ys[i]))) }))
})) - lw(0.6) * ggplot2::.pt * 0.75 * 25.4 / 72 / 2
cat(sprintf("key clearance: points %.2f mm, lines %.2f mm\n", dpt, dln))
gate("key clears every LARRY point by >= 0.5 mm", dpt >= 0.5, TRUE)
gate("key clears both LARRY lines by >= 0.5 mm", dln >= 0.5, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, B$Y0, 0)
cat(sprintf("W %.2f H %.2f plot %.1f\n", W, -B$Y0, PW))
