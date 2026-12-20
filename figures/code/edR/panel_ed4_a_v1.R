# Step of the figure replay (figures/README.md).
# Extended Data Fig. 4: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("A_NAME", "ed4_a_v1")
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR")
T <- read.csv(file.path(D, "ed4_a_target.csv"), stringsAsFactors = FALSE); B <- read.csv(file.path(D, "ed4_a_budget.csv"), stringsAsFactors = FALSE)
SYS <- c("LARRY", "Veres", "ZESTA"); STEPS <- c(6000, 12000, 24000, 48000, 96000)
gate("target-time values: 2 x (2 + 7 + 5)", nrow(T), 28L); gate("budget rows: 3 x 5", nrow(B), 15L)
LIM1 <- list(LARRY = c(0.02, 0.6), Veres = c(0.05, 3), ZESTA = c(0.08, 10))
TK1 <- list(LARRY = c(0.02, 0.05, 0.1, 0.2, 0.5), Veres = c(0.05, 0.1, 0.2, 0.5, 1, 2), ZESTA = c(0.1, 0.3, 1, 3, 10))
LIM2 <- list(LARRY = c(-0.3, 0.02), Veres = c(-1.0, 0.06), ZESTA = c(-2.5, 0.15))
TK2 <- list(LARRY = c(-0.3, -0.2, -0.1, 0), Veres = c(-1, -0.5, 0), ZESTA = c(-2, -1, 0))
XT <- list(LARRY = "Target day", Veres = "Target day", ZESTA = "Target time (hpf)")
W <- 180; YTW <- 1.9 * SC; GP <- 3.0
lab1 <- lapply(TK1, function(t) sapply(t, function(x) format(x, scientific = FALSE, drop0trailing = TRUE)))
lab2 <- lapply(TK2, function(t) tl1(t, if (all(t == round(t))) 0 else 1))
wtk <- sapply(SYS, function(s) max(tw(c(lab1[[s]], lab2[[s]]), FT))) + 0.65 + 0.3
PW <- (W - 0.6 - 0.3 - YTW - 0.3 - sum(wtk) - 2 * GP) / 3
XP0 <- c(); x <- 0.3 + YTW + 0.3
for (k in 1:3) { x <- x + wtk[k]; XP0 <- c(XP0, x); x <- x + PW + GP }
names(XP0) <- SYS
# vertical: top plot (titles above), its tick labels and x title; bottom plot, its tick labels and x title
PT1 <- -3.4; PB1 <- PT1 - 24; YTK1 <- PB1 - 0.65; YAX1 <- YTK1 - 1.75 * SC - 0.5
PT2 <- YAX1 - 1.75 * SC - 2.6; PB2 <- PT2 - 19; YTK2 <- PB2 - 0.65; YAX2 <- YTK2 - 1.75 * SC - 0.5; Y0 <- YAX2 - 1.75 * SC - 0.3
times <- lapply(SYS, function(s) sort(unique(T$time[T$system == s]))); names(times) <- SYS
XS1 <- function(s, t) { i <- match(t, times[[s]]); n <- length(times[[s]]); XP0[[s]] + (i - 0.5) / n * PW }
YS1 <- function(s, v) PB1 + (log10(v) - log10(LIM1[[s]][1])) / diff(log10(LIM1[[s]])) * (PT1 - PB1)
XS2 <- function(s, b) XP0[[s]] + (log2(b / 6000) + 0.5) / 5 * PW
YS2 <- function(s, v) PB2 + (v - LIM2[[s]][1]) / diff(LIM2[[s]]) * (PT2 - PB2)
gate("top values inside their axes", all(mapply(function(s, v) v > LIM1[[s]][1] & v < LIM1[[s]][2], T$system, T$value)), TRUE)
gate("bottom intervals and seeds inside their axes", all(mapply(function(s, a, b) a > LIM2[[s]][1] & b < LIM2[[s]][2], B$system, pmin(B$lo, B$s0, B$s1, B$s2), pmax(B$hi, B$s0, B$s1, B$s2))), TRUE)
FILL <- c(pretrained = tint(COL$chreode, 0.72), random = "#FFFFFF"); RIM <- c(pretrained = COL$chreode, random = INK); LCOL <- c(pretrained = COL$chreode, random = INK)
PS <- 1.25 * SC
axisL <- function(s, PT, PB, ys, tk, labs) list(
  annotate("segment", x = XP0[[s]], xend = XP0[[s]] + PW, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square"),
  annotate("segment", x = XP0[[s]], xend = XP0[[s]], y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square"),
  annotate("segment", x = XP0[[s]], xend = XP0[[s]] - 0.3, y = ys, yend = ys, linewidth = lw(0.4), colour = INK),
  txt(XP0[[s]] - 0.65, ys, labs, size = FT, hjust = 1))
g <- ggplot()
for (s in SYS) {
  for (arm in c("random", "pretrained")) {
    d <- T[T$system == s & T$arm == arm, ]; d <- d[order(d$time), ]
    g <- g + annotate("path", x = XS1(s, d$time), y = YS1(s, d$value), linewidth = lw(0.6), colour = LCOL[[arm]]) +
             annotate("point", x = XS1(s, d$time), y = YS1(s, d$value), shape = 21, size = PS, fill = FILL[[arm]], colour = RIM[[arm]], stroke = PST)
  }
  g <- g + axisL(s, PT1, PB1, YS1(s, TK1[[s]]), TK1[[s]], lab1[[s]]) +
           annotate("segment", x = XS1(s, times[[s]]), xend = XS1(s, times[[s]]), y = PB1, yend = PB1 - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(XS1(s, times[[s]]), YTK1, format(times[[s]], drop0trailing = TRUE), size = FT, vjust = 1) +
           txt(XP0[[s]] + PW / 2, YAX1, XT[[s]], size = FT, vjust = 1) +
           txt(XP0[[s]] + PW / 2, PT1 + 1.0, s, size = FT, vjust = 0)
  e <- B[B$system == s, ]
  g <- g + annotate("segment", x = XP0[[s]], xend = XP0[[s]] + PW, y = YS2(s, 0), yend = YS2(s, 0), linewidth = lw(0.4), colour = COL$baseline) +
           annotate("path", x = XS2(s, e$steps), y = YS2(s, e$value), linewidth = lw(0.45), colour = COL$chreode) +
           annotate("segment", x = XS2(s, e$steps), xend = XS2(s, e$steps), y = YS2(s, e$lo), yend = YS2(s, e$hi), linewidth = lw(0.45), colour = INK) +
           annotate("point", x = XS2(s, e$steps), y = YS2(s, e$value), shape = 21, size = PS, fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST)
  for (q in 0:2) g <- g + annotate("point", x = XS2(s, e$steps) + 1.1, y = YS2(s, e[[paste0("s", q)]]), shape = 21, size = 0.55 * PS,
                                   fill = tint(COL$chreode, 0.45), colour = COL$chreode, stroke = PST)
  g <- g + axisL(s, PT2, PB2, YS2(s, TK2[[s]]), TK2[[s]], lab2[[s]]) +
           annotate("segment", x = XS2(s, STEPS), xend = XS2(s, STEPS), y = PB2, yend = PB2 - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(XS2(s, STEPS), YTK2, fmt_int(STEPS), size = FT, vjust = 1) +
           txt(XP0[[s]] + PW / 2, YAX2, "Adapter training steps", size = FT, vjust = 1)
}
sep <- min(diff(XS2("LARRY", STEPS))) - max(tw(fmt_int(STEPS), FT)); gate("step labels at least 1 mm apart", sep >= 1.0, TRUE)
sep1 <- min(diff(XS1("ZESTA", times$ZESTA))) - max(tw(c("5.25", "24"), FT)); gate("ZESTA time labels at least 1 mm apart", sep1 >= 1.0, TRUE)
g <- g + annotate("text", x = 0.3 + YTW / 2, y = (PT1 + PB1) / 2, label = "Energy distance", angle = 90, size = fs(FT), family = FAM, vjust = 0.5) +
         annotate("text", x = 0.3 + YTW / 2, y = (PT2 + PB2) / 2, label = paste0("Pretrained ", MINUS, " random"), angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
gate("bottom y title fits the plot height", tw(paste0("Pretrained ", MINUS, " random"), FT) <= PT2 - PB2 + 2, TRUE)
# key in LARRY's top plot, upper left (LARRY's day-4 values sit low)
kx <- XP0[["LARRY"]] + 1.0; ky <- PT1 - 1.2
for (q in 1:2) {
  arm <- c("pretrained", "random")[q]; yy <- ky - (q - 1) * 2.3 * SC
  g <- g + annotate("segment", x = kx, xend = kx + 3.6, y = yy, yend = yy, linewidth = lw(0.6), colour = LCOL[[arm]]) +
           annotate("point", x = kx + 1.8, y = yy, shape = 21, size = PS, fill = FILL[[arm]], colour = RIM[[arm]], stroke = PST) +
           txt(kx + 4.2, yy, c("Pretrained", "Random")[q], size = FK, hjust = 0)
}
lt <- T[T$system == "LARRY" & T$time == 4, ]
gate("key above LARRY's day-4 points and left of its day-6 points", ky - 2.3 * SC - 1.0 > max(YS1("LARRY", lt$value)) & kx + 4.2 + tw("Pretrained", FK) < XS1("LARRY", 6) - 1.5, TRUE)
gate("printed 96,000-step differences (legend): −0.072, −0.324, −1.42", c(sprintf("%.3f", B$value[B$steps == 96000][1:2]), sprintf("%.2f", B$value[B$steps == 96000][3])), c("-0.072", "-0.324", "-1.42"))
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f plot %.1f\n", W, -Y0, PW))
