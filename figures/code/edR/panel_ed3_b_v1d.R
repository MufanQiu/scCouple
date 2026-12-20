# Step of the figure replay (figures/README.md).
# Extended Data Fig. 2: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed3m_common_v2.R"))
NAME <- Sys.getenv("B_NAME", "ed3_b_v1d")
S <- read.csv(file.path(DATA, "ed3m_summary.csv"), stringsAsFactors = FALSE); RF <- read.csv(file.path(DATA, "ed3m_summary_ref.csv"), stringsAsFactors = FALSE)
gate("126 seed values in the export (6 columns x 7 methods x 3 seeds)", nrow(S), 126L)
S <- S[S$name %in% METH$name, ]
gate("126 seed values drawn (6 columns x 7 methods x 3 seeds)", nrow(S), 126L)
BS0 <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "explore/pass2/tables/B_sections.csv"), stringsAsFactors = FALSE)
LB0 <- c("Chreode (pretrained)" = "Chreode pretrained", "Chreode (from scratch)" = "Chreode from scratch")
zb <- function(n, s) { r <- if (n %in% names(LB0)) LB0[[n]] else n; 100 * mean(BS0$share_bins_hit[BS0$row == r & BS0$seed == s & BS0$kind == "matched" & BS0$time < 24]) }
iz <- S$column == "zesta_bins"; S$value[iz] <- mapply(zb, S$name[iz], S$seed[iz])
gate("ZESTA: 21 seed values over the four times 5.25-18 hpf", c(sum(iz), length(unique(BS0$time[BS0$time < 24]))), c(21L, 4L))
COLS <- list(
  list(key = "veres_composition", title = "Veres cell types", lim = c(0, 0.22), tk = c(0, 0.1, 0.2), lab = c("0", "0.1", "0.2")),
  list(key = "veres_density", title = "Veres density", lim = c(0.38, 0.72), tk = c(0.4, 0.5, 0.6, 0.7), lab = c("0.4", "0.5", "0.6", "0.7")),
  list(key = "larry_density", title = "LARRY density", lim = c(0.18, 0.43), tk = c(0.2, 0.3, 0.4), lab = c("0.2", "0.3", "0.4")),
  list(key = "veres_cells", title = "Veres", lim = c(300, 900), tk = c(400, 600, 800), lab = c("400", "600", "800")),
  list(key = "larry_cells", title = "LARRY", lim = c(2800, 4800), tk = c(3000, 4000), lab = c("3,000", "4,000")),
  list(key = "zesta_bins", title = "ZESTA", lim = c(5, 17), tk = c(5, 10, 15), lab = c("5", "10", "15")))
gate("every value and line inside its column's axis", all(sapply(COLS, function(cc) { v <- c(S$value[S$column == cc$key], RF$value[RF$column == cc$key])
  all(v > cc$lim[1] & v < cc$lim[2]) })), TRUE)
# ---- geometry (mm) -----------------------------------------------------------------------------------------------------------------------
WB <- as.numeric(Sys.getenv("ED3_WB", "79")); GC <- 3.5
RN <- 0.3 + max(tw(METH$name, FM)); X0 <- RN + 1.6; CWD <- (WB - 0.5 - X0 - 2 * GC) / 3
xc0 <- X0 + (0:2) * (CWD + GC)
P <- as.numeric(Sys.getenv("ED3_P", "2.15")); GG <- 1.6; PADT <- 1.4; PADB <- 1.4
g <- ggplot(); yb <- 0
for (b in 1:2) {
  PT <- yb - 3.4; YTI <- PT + 1.0
  y <- PT - PADT - (seq_len(nrow(METH)) - 1) * P - (METH$block - 1) * GG
  PB <- min(y) - PADB; YTK <- PB - 0.65; YAX <- YTK - 1.75 * SC - 0.5
  for (q in 1:3) {
    cc <- COLS[[(b - 1) * 3 + q]]; xs <- xmap(xc0[q], xc0[q] + CWD, cc$lim[1], cc$lim[2])
    if (cc$key %in% RF$column) {
      xv <- xs(RF$value[RF$column == cc$key])
      g <- g + annotate("segment", x = xv, xend = xv, y = PT, yend = PB, linewidth = lw(0.45), colour = INK, linetype = "22")
    }
    for (i in seq_len(nrow(METH))) {
      v <- S$value[S$column == cc$key & S$name == METH$name[i]]; m <- mean(v)
      gate(sprintf("%s %s: three seeds", cc$key, METH$name[i]), length(v), 3L)
      g <- g + annotate("point", x = xs(v), y = y[i], shape = METH$shape[i], size = DOT() * ifelse(METH$shape[i] == 21, 1, 0.9), fill = METH$fill[i],
                        colour = METH$rim[i], stroke = PST) +
               annotate("segment", x = xs(m), xend = xs(m), y = y[i] - 0.7 * SC, yend = y[i] + 0.7 * SC, linewidth = lw(0.6), colour = INK)
    }
    g <- g + axis_L(xc0[q], xc0[q] + CWD, PB, PT, xs(cc$tk), cc$lab) + txt(xc0[q] + CWD / 2, YTI, cc$title, size = FT, vjust = 0)
    gate(sprintf("%s: title fits its column", cc$title), tw(cc$title, FT) <= CWD + GC - 0.4, TRUE)
    gate(sprintf("%s: end tick labels clear of the next column and the panel edge", cc$title),
         max(xs(cc$tk) + tw(cc$lab, FT) / 2) <= xc0[q] + CWD + GC / 2 - 0.3 & min(xs(cc$tk) - tw(cc$lab, FT) / 2) >= xc0[q] - GC / 2 + 0.3 & max(xs(cc$tk) + tw(cc$lab, FT) / 2) <= WB, TRUE)
  }
  g <- g + txt(RN, y, METH$name, size = FM, hjust = 1)
  if (b == 1) g <- g + txt(xc0[2] + CWD / 2, YAX, "Total variation distance", size = FT, vjust = 1)
  else g <- g + txt((xc0[1] + xc0[2] + CWD) / 2, YAX, "Cells reached", size = FT, vjust = 1) +
                txt(xc0[3] + CWD - 0.6, YAX, "Bins reached (%)", size = FT, hjust = 1, vjust = 1)
  yb <- YAX - 1.75 * SC - 0.6
}
# key, one line under the panel, centred on the plot block: the training cells' line
YKEY <- yb - 1.0 * SC; LWK <- 4.0; k1 <- "Training cells"; wk <- LWK + 0.8 + tw(k1, FK); kx <- (X0 + xc0[3] + CWD) / 2 - wk / 2
g <- g + annotate("segment", x = kx, xend = kx + LWK, y = YKEY, yend = YKEY, linewidth = lw(0.45), colour = INK, linetype = "22") +
         txt(kx + LWK + 0.8, YKEY, k1, size = FK, hjust = 0)
Y0 <- YKEY - 1.0 * SC - 0.3
# every plotted seed value against the pass 2 tables read here (means over days of the per-day, per-seed rows)
T2 <- file.path(Sys.getenv("CW_FIG_ROOT"), "explore/pass2/tables")
AD <- read.csv(file.path(T2, "A_density.csv"), stringsAsFactors = FALSE); CD <- read.csv(file.path(T2, "C_density.csv"), stringsAsFactors = FALSE)
BS <- read.csv(file.path(T2, "B_sections.csv"), stringsAsFactors = FALSE); AC <- read.csv(file.path(T2, "A_composition.csv"), stringsAsFactors = FALSE)
LBL2 <- c("Chreode (pretrained)" = "Chreode pretrained", "Chreode (from scratch)" = "Chreode from scratch")
src <- function(n) if (n %in% names(LBL2)) LBL2[[n]] else n
tabv <- function(k, n, s) { r <- src(n); switch(k,
  veres_composition = mean(AC$tv_vs_rule_test[AC$row == r & AC$seed == as.character(s)]),
  veres_density = mean(AD$tv_matched[AD$row == r & AD$seed == as.character(s)]), veres_cells = mean(AD$distinct_matched[AD$row == r & AD$seed == as.character(s)]),
  larry_density = mean(CD$tv_matched[CD$row == r & CD$seed == as.character(s)]), larry_cells = mean(CD$distinct_matched[CD$row == r & CD$seed == as.character(s)]),
  zesta_bins = 100 * mean(BS$share_bins_hit[BS$row == r & BS$seed == s & BS$kind == "matched" & BS$time < 24])) }
dev <- max(mapply(function(k, n, s, v) abs(v - tabv(k, n, s)), S$column, S$name, S$seed, S$value))
gate("all 126 plotted seed values = pass 2 tables (within their 4-decimal rounding)", dev < 1e-3, TRUE)
gate("training-cell lines = pass 2 tables", sprintf("%.4f", RF$value), sprintf("%.4f", c(mean(AD$tv_matched[AD$row == "training cells as forecast"]), mean(CD$tv_matched[CD$row == "reference cells as forecast"]))))
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, WB, Y0, 0)
cat(sprintf("W %.2f H %.2f column %.1f\n", WB, -Y0, CWD))
