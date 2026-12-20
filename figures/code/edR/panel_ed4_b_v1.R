# Step of the figure replay (figures/README.md).
# Extended Data Fig. 4: draws panel b.
Sys.setenv(BAND_PH = "28")
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("B_NAME", "ed4_b_v1")
P <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed4_b.csv"), stringsAsFactors = FALSE)
SYS <- c("LARRY", "Veres", "ZESTA"); BUD <- c(250, 500, 1000, 2000)
gate("56 differences (14 target times x 4 budgets)", nrow(P), 56L)
LIM <- list(LARRY = c(-0.85, 0.9), Veres = c(-7.3, 1.0), ZESTA = c(-31.5, 3))
TK <- list(LARRY = c(-0.8, -0.4, 0, 0.4, 0.8), Veres = c(-6, -4, -2, 0), ZESTA = c(-30, -20, -10, 0))
XT <- list(LARRY = "Target day", Veres = "Target day", ZESTA = "Target time (hpf)")
BC <- c(INK, COL$ref_line, COL$reference, COL$baseline)
B <- BAND(); W <- as.numeric(Sys.getenv("B_W", "120")); YTW <- 1.9 * SC; GP <- 2.6
labs <- lapply(TK, function(t) tl1(t, if (all(t == round(t))) 0 else 1))
wtk <- sapply(labs, function(l) max(tw(l, FT))) + 0.65 + 0.3
times <- lapply(SYS, function(s) sort(unique(P$time[P$system == s]))); names(times) <- SYS
nt <- sapply(times, length) + 0.6                                   # widths in proportion to target times (+ padding)
PWs <- (W - 0.3 - YTW - 0.3 - sum(wtk) - 2 * GP - 0.3) * nt / sum(nt)
XP0 <- c(); x <- 0.3 + YTW + 0.3
for (k in 1:3) { x <- x + wtk[k]; XP0 <- c(XP0, x); x <- x + PWs[k] + GP }
names(XP0) <- SYS; names(PWs) <- SYS
XC <- function(s, t) { i <- match(t, times[[s]]); XP0[[s]] + (i - 0.5 + 0.3) / nt[[s]] * PWs[[s]] }
DX <- function(s) 0.22 * PWs[[s]] / nt[[s]]                          # dodge step between budgets
XS <- function(s, t, b) XC(s, t) + (match(b, BUD) - 2.5) * DX(s)
YS <- function(s, v) B$PB + (v - LIM[[s]][1]) / diff(LIM[[s]]) * (B$PT - B$PB)
gate("every interval inside its axis", all(mapply(function(s, a, b) a > LIM[[s]][1] & b < LIM[[s]][2], P$system, P$lo, P$hi)), TRUE)
gate("dodged dots at least 1.3 mm apart", min(sapply(SYS, DX)) >= 1.3, TRUE)
PS <- 1.0 * SC
g <- ggplot()
for (s in SYS) {
  g <- g + annotate("segment", x = XP0[[s]], xend = XP0[[s]] + PWs[[s]], y = YS(s, 0), yend = YS(s, 0), linewidth = lw(0.4), colour = COL$baseline)
  for (k in seq_along(BUD)) {
    e <- P[P$system == s & P$steps == BUD[k], ]
    g <- g + annotate("segment", x = XS(s, e$time, BUD[k]), xend = XS(s, e$time, BUD[k]), y = YS(s, e$lo), yend = YS(s, e$hi), linewidth = lw(0.4), colour = BC[k]) +
             annotate("point", x = XS(s, e$time, BUD[k]), y = YS(s, e$value), shape = 21, size = PS, fill = BC[k], colour = if (k == 1) INK else rim62(BC[k]), stroke = PST)
  }
  g <- g + annotate("segment", x = XP0[[s]], xend = XP0[[s]] + PWs[[s]], y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[[s]], xend = XP0[[s]], y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[[s]], xend = XP0[[s]] - 0.3, y = YS(s, TK[[s]]), yend = YS(s, TK[[s]]), linewidth = lw(0.4), colour = INK) +
           txt(XP0[[s]] - 0.65, YS(s, TK[[s]]), labs[[s]], size = FT, hjust = 1) +
           annotate("segment", x = XC(s, times[[s]]), xend = XC(s, times[[s]]), y = B$PB, yend = B$PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(XC(s, times[[s]]), B$YTK, format(times[[s]], drop0trailing = TRUE), size = FT, vjust = 1) +
           txt(XP0[[s]] + PWs[[s]] / 2, B$YAX, XT[[s]], size = FT, vjust = 1) +
           txt(XP0[[s]] + PWs[[s]] / 2, B$YTI, s, size = FT, vjust = 0)
}
gate("LARRY axis title fits its plot", tw(XT$LARRY, FT) <= PWs[["LARRY"]] + 3, TRUE)
g <- g + annotate("text", x = 0.3 + YTW / 2, y = (B$PT + B$PB) / 2, label = paste0("Pretrained ", MINUS, " from scratch"), angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
gate("y title fits the plot height", tw(paste0("Pretrained ", MINUS, " from scratch"), FT) <= B$PT - B$PB + 1, TRUE)
# key: one line under the panel, centred on the plots
YKEY <- B$YAX - 1.75 * SC - 1.4 * SC; kl <- c("250", "500", "1,000", "2,000"); kt <- "Fine-tuning steps"
wk <- tw(kt, FK) + 1.2 + sum(1.2 + 0.6 + tw(kl, FK)) + 3 * 1.8
kx <- (XP0[["LARRY"]] + XP0[["ZESTA"]] + PWs[["ZESTA"]]) / 2 - wk / 2
g <- g + txt(kx, YKEY, kt, size = FK, hjust = 0); x <- kx + tw(kt, FK) + 1.2
for (k in 1:4) {
  g <- g + annotate("point", x = x + 0.6, y = YKEY, shape = 21, size = PS, fill = BC[k], colour = if (k == 1) INK else rim62(BC[k]), stroke = PST) +
           txt(x + 1.8, YKEY, kl[k], size = FK, hjust = 0)
  x <- x + 1.8 + tw(kl[k], FK) + 1.8
}
Y0 <- YKEY - 1.2 * SC
gate("printed extremes (record): Veres day 7 at 250 steps −3.10, ZESTA 24 hpf at 250 steps −17.8",
     c(sprintf("%.2f", P$value[P$system == "Veres" & P$time == 7 & P$steps == 250]), sprintf("%.1f", P$value[P$system == "ZESTA" & P$time == 24 & P$steps == 250])),
     c("-3.10", "-17.8"))
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f plots %s\n", W, -Y0, paste(round(PWs, 1), collapse = " ")))
