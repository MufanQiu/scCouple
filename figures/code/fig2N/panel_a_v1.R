# Step of the figure replay (figures/README.md).
# Fig. 2: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("A_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig2N/panels")); NAME <- Sys.getenv("A_NAME", "fig2N_a_v1")
stopifnot(FT == 6)
dir.create(OUTD, recursive = TRUE, showWarnings = FALSE)
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig2R")
A <- read.csv(file.path(D, "a.csv"), stringsAsFactors = FALSE); RF <- read.csv(file.path(D, "a_refs.csv"), stringsAsFactors = FALSE)
FO <- read.csv(file.path(D, "a_fold.csv"), stringsAsFactors = FALSE)
SYS <- c("LARRY", "Veres", "ZESTA")
ROWS <- data.frame(key = c("pretrained", "scratch", "small", "pisde", "prescient", "wfrmfm", "otmfm", "otcfm"),
                   name = c("Chreode (pretrained)", "Chreode (from scratch)", "Chreode (small)", "PI-SDE", "PRESCIENT",
                            "WFR-MFM", "OT-MFM", "OT-CFM"),
                   block = c(1, 1, 1, 2, 2, 2, 2, 2),
                   shape = c(21, 21, 24, 21, 21, 21, 21, 21),
                   fill = c("#FFFFFF", COL$chreode, COL$chreode, rep(COL$baseline, 5)), stringsAsFactors = FALSE)
A <- A[A$row %in% ROWS$key, ]                                        # v1: only the rows of the row table are kept
ROWS$rim <- ifelse(ROWS$key == "pretrained", COL$chreode, rim62(ROWS$fill))
gate("24 rows of seeds per system (8 methods x 3 seeds)", as.vector(table(A$system)[SYS]), c(24, 24, 24))
# ---- every plotted value against values.json (read only; tolerance 1e-12 for the last digit of the two parsers) ---------------------------------------------------------------------------
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = TRUE)
SK <- c(LARRY = "weinreb", Veres = "veres", ZESTA = "zesta"); LH <- V$long_horizon
for (s in SYS) for (r in ROWS$key) {
  rec <- if (r == "small") V$capacity_control$benches[[SK[[s]]]]$small$energy else LH$methods[[r]][[SK[[s]]]]
  a <- A[A$system == s & A$row == r, ]; a <- a[order(a$seed), ]
  gate(sprintf("%s %s: plotted seeds = %s.per_seed", s, r, if (r == "small") sprintf("capacity_control.benches.%s.small.energy", SK[[s]]) else
       sprintf("long_horizon.methods.%s.%s", r, SK[[s]])), a$value, rec$per_seed, 1e-12)
  if (!is.null(rec$value)) gate(sprintf("%s %s: mean tick = value (1e-12)", s, r), mean(a$value), rec$value, 1e-12)
}
for (s in SYS) {
  gate(sprintf("%s: previous time point line = long_horizon.references.%s.copy-previous", s, SK[[s]]), RF$value[RF$system == s & RF$ref == "previous"],
       LH$references[[SK[[s]]]][["copy-previous"]]$value, 1e-12)
  gate(sprintf("%s: first time point line = long_horizon.references.%s.no-movement", s, SK[[s]]), RF$value[RF$system == s & RF$ref == "first"],
       LH$references[[SK[[s]]]][["no-movement"]]$value, 1e-12)
  rd <- LH$readings[[SK[[s]]]]; fo <- FO[FO$system == s, ]
  gate(sprintf("%s: bracket's best model = readings.best_baseline", s), fo$best, rd$best_baseline)
  gate(sprintf("%s: printed fold = readings.best_over_pretrained", s), fo$fold, rd$best_over_pretrained$value, 1e-9)
  gate(sprintf("%s: bracket ends = methods means", s), c(fo$pretrained_mean, fo$best_mean),
       c(LH$methods$pretrained[[SK[[s]]]]$value, LH$methods[[fo$best]][[SK[[s]]]]$value), 1e-12)
}
gate("printed folds", sprintf("%.1f", FO$fold[match(SYS, FO$system)]), c("16.9", "22.1", "16.3"))
MEAN <- aggregate(value ~ system + row, A, mean)
mval <- function(s, r) MEAN$value[MEAN$system == s & MEAN$row == r]

# ---- geometry (mm; x right, y up, the panel hangs below y = 0) ------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("A_W", "180"))
LIM <- list(LARRY = c(1e-3, 4.5), Veres = c(1e-2, 3.3), ZESTA = c(1e-2, 19))
TK <- list(LARRY = c(1e-3, 1e-2, 0.1, 1), Veres = c(1e-2, 0.1, 1), ZESTA = c(1e-2, 0.1, 1, 10))
RN_R <- 0.3 + max(tw(ROWS$name, FM)); GC <- 4.0                       # row names right-aligned at RN_R; gap between columns
X0 <- RN_R + 1.6; CWD <- (W - 0.6 - X0 - 2 * GC) / 3                 # column width
XC0 <- X0 + (0:2) * (CWD + GC); names(XC0) <- SYS
xs <- function(s, v) XC0[[s]] + (log10(v) - log10(LIM[[s]][1])) / diff(log10(LIM[[s]])) * CWD
PITCH <- 2.6 * SC; GGAP <- 1.4 * SC; PADT <- 3.2 * SC + 1.3; PADB <- 1.2 * SC
PT <- -3.4; YTI <- PT + 1.0
ROWS$y <- PT - PADT - (seq_len(nrow(ROWS)) - 1) * PITCH - (ROWS$block - 1) * GGAP
PB <- min(ROWS$y) - PADB; YTK <- PB - 0.65; YAX <- YTK - 1.75 * SC - 0.5; YKEY <- YAX - 1.75 * SC - 1.4 * SC; Y0 <- YKEY - 1.2 * SC
gate("every value inside its column's axis", all(mapply(function(s, v) v > LIM[[s]][1] & v < LIM[[s]][2], c(A$system, RF$system), c(A$value, RF$value))), TRUE)

g <- ggplot()
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.35 * SC
for (s in SYS) {
  # trivial forecasts: dashed (previous time point), dotted (first time point)
  for (rf in c("previous", "first")) {
    xv <- xs(s, RF$value[RF$system == s & RF$ref == rf])
    g <- g + annotate("segment", x = xv, xend = xv, y = PT, yend = PB, linewidth = lw(0.45), colour = INK, linetype = if (rf == "previous") "22" else "11")
  }
  for (i in seq_len(nrow(ROWS))) {
    v <- A$value[A$system == s & A$row == ROWS$key[i]]; m <- mean(v)
    g <- g + annotate("point", x = xs(s, v), y = ROWS$y[i], shape = ROWS$shape[i], size = PS * ifelse(ROWS$shape[i] == 21, 1, 0.9), fill = ROWS$fill[i], colour = ROWS$rim[i], stroke = PST) +
             annotate("segment", x = xs(s, m), xend = xs(s, m), y = ROWS$y[i] - 0.8 * SC, yend = ROWS$y[i] + 0.8 * SC, linewidth = lw(0.6), colour = INK)
  }
  # bracket: Chreode (pretrained) mean to the best own-loss model's mean, fold above
  fo <- FO[FO$system == s, ]; xa <- xs(s, fo$pretrained_mean); xb <- xs(s, fo$best_mean); yb <- PT - 1.0 * SC - 1.3
  g <- g + annotate("segment", x = xa, xend = xb, y = yb, yend = yb, linewidth = lw(0.4), colour = INK) +
           annotate("segment", x = c(xa, xb), xend = c(xa, xb), y = yb, yend = yb - 0.6 * SC, linewidth = lw(0.4), colour = INK) +
           txt((xa + xb) / 2, yb + 0.35, sprintf("%.1f%s", fo$fold, TIMES), size = FT, vjust = 0)
  # axis
  tk <- TK[[s]]; lab <- sapply(tk, function(v) if (v >= 1) format(v, big.mark = ",") else format(v, scientific = FALSE, drop0trailing = TRUE))
  g <- g + annotate("segment", x = XC0[[s]], xend = XC0[[s]] + CWD, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XC0[[s]], xend = XC0[[s]], y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = xs(s, tk), xend = xs(s, tk), y = PB, yend = PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(xs(s, tk), YTK, lab, size = FT, vjust = 1) +
           txt(XC0[[s]] + CWD / 2, YTI, s, size = FT, vjust = 0)
}
gate("folds at least 1 mm under the column titles", PT - 1.0 * SC - 1.3 + 0.35 + 1.75 * SC <= YTI - 1.0, TRUE)
g <- g + txt(XC0[["Veres"]] + CWD / 2, YAX, "Energy distance", size = FT, vjust = 1) +
         txt(RN_R, ROWS$y, ROWS$name, size = FM, hjust = 1)
# key, one line under the panel, centred on the plot block: the two trivial forecasts
k1 <- "Previous time point"; k2 <- "First time point"; LW <- 4.0; GK <- 0.8; GI <- 3.0
wk <- LW + GK + tw(k1, FK) + GI + LW + GK + tw(k2, FK); kx <- (X0 + XC0[["ZESTA"]] + CWD) / 2 - wk / 2; kx2 <- kx + LW + GK + tw(k1, FK) + GI
g <- g + annotate("segment", x = kx, xend = kx + LW, y = YKEY, yend = YKEY, linewidth = lw(0.45), colour = INK, linetype = "22") +
         txt(kx + LW + GK, YKEY, k1, size = FK, hjust = 0) +
         annotate("segment", x = kx2, xend = kx2 + LW, y = YKEY, yend = YKEY, linewidth = lw(0.45), colour = INK, linetype = "11") +
         txt(kx2 + LW + GK, YKEY, k2, size = FK, hjust = 0)
gate("first-time-point line inside every axis with a margin", all(sapply(SYS, function(s) xs(s, RF$value[RF$system == s & RF$ref == "first"]) <= XC0[[s]] + CWD - 0.8)), TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f column %.1f plot %.1f\n", W, -Y0, CWD, PT - PB))
