# Step of the figure replay (figures/README.md).
# Extended Data Fig. 3: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("A_NAME", "ed2_a_v2c")
A <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed2_a.csv"), stringsAsFactors = FALSE)
KEY_TITLES <- list(c("Ratio to", "training", "cells"), "Rank")          # every key title of the page (one key geometry)
ROWS <- data.frame(key = c("pretrained", "scratch", "small", "pisde", "prescient", "wfrmfm", "otmfm", "otcfm", "real"),
                   name = c("Chreode (pretrained)", "Chreode (from scratch)", "Chreode (small)", "PI-SDE", "PRESCIENT",
                            "WFR-MFM", "OT-MFM", "OT-CFM", "Training cells"), block = c(1, 1, 1, 2, 2, 2, 2, 2, 3), stringsAsFactors = FALSE)
SYS <- c("LARRY", "Veres", "ZESTA")
MEAS <- list(list("mmd", "MMD²", function(v) formatC(v, digits = 3, format = "fg", flag = "#")),
             list("w2", "2-Wasserstein distance", function(v) num(v, 2)), list("variance_ratio", "Variance ratio", function(v) num(v, 2)))
gate("81 values in the export (9 rows x 3 scores x 3 systems)", nrow(A), 81L)
RN <- 0.3 + max(tw(ROWS$name, FM))                                       # v2b's name column (over the names of the rows drawn)
gate("81 values drawn (9 rows x 3 scores x 3 systems)", nrow(A), 81L)
val <- function(s, r, m, col = "value") A[[col]][A$system == s & A$row == r & A$measure == m]
gate("training cells' ratio 1 everywhere", all(abs(A$ratio[A$row == "real"] - 1) < 1e-12), TRUE)
W <- 180; TH <- 2.6 * SC; GG <- 1.6 * SC; HL <- 0.25; GB <- 1.5
X0 <- RN + 1.2
xk <- W - KEY_W(); TW <- (xk - 1.0 - X0 - 2 * GB) / 9
xl <- X0 + (0:8) * TW + rep(0:2, each = 3) * GB                          # tile left edges, column j = (measure, system)
YH1 <- -0.3; YR <- YH1 - 1.75 * SC - 0.4; YH2 <- YR - 0.5 - 1.75 * SC; YT <- YH2 - 0.5   # score titles, their rule, system names, tiles
ROWS$ytop <- YT - (seq_len(nrow(ROWS)) - 1) * TH - (ROWS$block - 1) * GG
RAMP <- COL$fate2[2:6]; ramp <- grDevices::colorRamp(RAMP, space = "rgb"); RG <- c(-2, 2)  # log2 ratio
fillv <- function(r) { u <- (pmin(pmax(log2(r), RG[1]), RG[2]) - RG[1]) / diff(RG); m <- ramp(u); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }
lum <- function(h) { v <- grDevices::col2rgb(h) / 255; 0.2126 * v[1, ] + 0.7152 * v[2, ] + 0.0722 * v[3, ] }
g <- ggplot()
for (k in 1:3) for (q in 1:3) {
  j <- (k - 1) * 3 + q; m <- MEAS[[k]][[1]]
  v <- sapply(ROWS$key, function(r) val(SYS[q], r, m)); rr <- sapply(ROWS$key, function(r) val(SYS[q], r, m, "ratio")); f <- fillv(rr)
  lab <- MEAS[[k]][[3]](v)
  gate(sprintf("%s %s labels fit their tiles", SYS[q], m), max(tw(lab, FT)) <= TW - 0.8, TRUE)
  g <- g + annotate("rect", xmin = xl[j] + HL / 2, xmax = xl[j] + TW - HL / 2, ymin = ROWS$ytop - TH + HL / 2, ymax = ROWS$ytop - HL / 2, fill = f, colour = NA) +
           txt(xl[j] + TW / 2, ROWS$ytop - TH / 2, lab, size = FT, colour = ifelse(lum(f) < 0.45, "#FFFFFF", INK)) +
           txt(xl[j] + TW / 2, YH2, SYS[q], size = FT, vjust = 0)
}
for (k in 1:3) {
  xa <- xl[(k - 1) * 3 + 1]; xb <- xl[k * 3] + TW
  g <- g + txt((xa + xb) / 2, YH1, MEAS[[k]][[2]], size = FT, vjust = 1) +
           annotate("segment", x = xa + 0.3, xend = xb - 0.3, y = YR, yend = YR, linewidth = lw(0.3), colour = RULE)
}
gate("rule between the score titles and the system names", YH1 - 1.75 * SC > YR + 0.2 & YH2 + 1.75 * SC < YR - 0.2, TRUE)
g <- g + txt(RN, ROWS$ytop - TH / 2, ROWS$name, size = FM, hjust = 1)
gate("printed W2, pretrained", sapply(SYS, function(s) num(val(s, "pretrained", "w2"), 2)), c("5.05", "7.85", "8.52"))
gate("printed variance ratio, PI-SDE", sapply(SYS, function(s) num(val(s, "pisde", "variance_ratio"), 2)), c("0.89", "0.67", "0.45"))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE); SK <- c(LARRY = "weinreb", Veres = "veres", ZESTA = "zesta")
recv <- function(s, r, m) if (r == "small") V$capacity_control$benches[[SK[[s]]]]$small[[m]]$value else V$long_horizon[[c(mmd = "methods_mmd", w2 = "methods_w2", variance_ratio = "methods_variance_ratio")[[m]]]][[r]][[SK[[s]]]]$value
for (k in 1:3) gate(sprintf("all 27 printed %s values = values.json", MEAS[[k]][[1]]),
  unlist(lapply(SYS, function(s) MEAS[[k]][[3]](sapply(ROWS$key, function(r) val(s, r, MEAS[[k]][[1]]))))),
  unlist(lapply(SYS, function(s) MEAS[[k]][[3]](sapply(ROWS$key, function(r) recv(s, r, MEAS[[k]][[1]]))))))
YB <- min(ROWS$ytop) - TH
ka <- vkey(xk, YT, KEY_TITLES[[1]], RAMP, RG, log2(c(0.25, 0.5, 1, 2, 4)), labels = c("0.25", "0.5", "1", "2", "4"), bl = min(KEY_BL, YT - YB - 3 * KEY_LP() - KEY_GAP))
g <- g + ka$layers
gate("key inside the tiles' height", YT - ka$h >= YB - 0.01, TRUE)
Y0 <- YB - 0.6
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f names %.1f tile %.2f\n", W, -Y0, RN, TW))
