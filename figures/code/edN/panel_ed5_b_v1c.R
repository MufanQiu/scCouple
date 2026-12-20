# Step of the figure replay (figures/README.md).
# Extended Data Fig. 5: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
tw <- function(s, size = FT, face = "plain") {                     # fullread copy: in-memory device (as edN_common.R), same metrics
  ragg::agg_capture(width = 50, height = 50, units = "mm", res = 72); on.exit(dev.off())
  grid::pushViewport(grid::viewport(gp = grid::gpar(fontfamily = FAM, fontsize = size, fontface = face)))
  unname(sapply(s, function(x) grid::convertWidth(grid::stringWidth(disp(x)), "mm", valueOnly = TRUE)))
}
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("B_NAME", "ed5_b_v1c")
S <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed5_scatter.csv"), check.names = FALSE)
RW <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed5_rows.csv"), stringsAsFactors = FALSE)
KEYS <- list(c("pisde", "scdiffeq", "tigon", "mioflow", "wot"))   # v1c: one row of models
gate("1,000 start cells", nrow(S), 1000L)
gate("five models drawn", length(unlist(KEYS)), 5L)
nm <- function(k) RW$name[RW$key == k]
EDT <- function(k) { v <- RW$ed_mean[RW$key == k]; if (is.na(v)) "–" else paste0(ifelse(v < 0, MINUS, ""), sprintf("%.4f", abs(v))) }
SHT <- function(k) { v <- RW$ig_expl_pct[RW$key == k]; paste0(ifelse(v < 0, MINUS, ""), sprintf("%.1f", abs(v)), "%") }
gate("printed values for PI-SDE: 0.0083 and 80.4 %", c(EDT("pisde"), SHT("pisde")), c("0.0083", "80.4%"))
ramp <- grDevices::colorRamp(COL$fate2, space = "rgb")
fillof <- function(v) { m <- ramp(pmin(pmax(v, 0), 1)); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }
rim80 <- function(fill) { v <- grDevices::col2rgb(fill) * 0.80; grDevices::rgb(v[1, ], v[2, ], v[3, ], maxColorValue = 255) }
PST <- 0.25 / (ggplot2::.stroke / 2 * 0.75)
W <- 180; DM <- c(-0.05, 1.05); TK <- c(0, 0.5, 1); TKL <- c("0", "0.5", "1")
LP <- 2.2 * SC; wtk <- max(tw(TKL, FT)); YTW <- 1.9 * SC
LABL <- list("Energy distance", c("Information gain", "explained")); LBW <- max(tw(unlist(LABL), FT))
PX0_1 <- max(LBW + 0.8, 0.3 + YTW + 0.5 + wtk + 0.65); GP <- 2.2; KWD <- KEY_W()
SZ <- (W - PX0_1 - 4 * GP - 1.8 - KWD) / 5; PX0 <- PX0_1 + (0:4) * (SZ + GP)
g <- ggplot(); set.seed(1); ytop <- 0; ROWB <- c(); ROWT <- c()
for (r in seq_along(KEYS)) {
  YTI <- ytop - 1.2 * SC; y <- YTI - LP; YN <- list(); YV <- c()
  for (q in seq_along(LABL)) { YN[[q]] <- y - (seq_along(LABL[[q]]) - 1) * LP; YV[q] <- mean(YN[[q]]); y <- y - length(LABL[[q]]) * LP }
  PTOP <- min(unlist(YN)) - 1.5 * SC; PBOT <- PTOP - SZ; ROWT <- c(ROWT, PTOP); ROWB <- c(ROWB, PBOT)
  my <- function(v) PBOT + (v - DM[1]) / diff(DM) * SZ
  for (k in seq_along(KEYS[[r]])) {
    key <- KEYS[[r]][k]; x0 <- PX0[k]; fx <- function(v) x0 + (v - DM[1]) / diff(DM) * SZ
    g <- g + annotate("segment", x = fx(0), xend = fx(1), y = my(0), yend = my(1), linewidth = lw(0.3), colour = COL$reference, linetype = "22")
    o <- sample(nrow(S)); yv <- S[[key]][o]; f <- fillof(yv)
    gate(sprintf("%s: every point inside the pane", key), all(yv >= DM[1] & yv <= DM[2]), TRUE)
    g <- g + annotate("point", x = fx(S$p_exact[o]), y = my(yv), shape = 21, size = 0.62, fill = f, colour = rim80(f), stroke = PST) +
             annotate("segment", x = x0, xend = x0 + SZ, y = PBOT, yend = PBOT, linewidth = lw(0.4), colour = INK, lineend = "square") +
             annotate("segment", x = x0, xend = x0, y = PBOT, yend = PTOP, linewidth = lw(0.4), colour = INK, lineend = "square") +
             annotate("segment", x = fx(TK), xend = fx(TK), y = PBOT, yend = PBOT - 0.3, linewidth = lw(0.4), colour = INK) +
             annotate("segment", x = x0, xend = x0 - 0.3, y = my(TK), yend = my(TK), linewidth = lw(0.4), colour = INK) +
             txt(fx(TK), PBOT - 0.65, TKL, size = FT, vjust = 1)
    if (k == 1) g <- g + txt(x0 - 0.65, my(TK), TKL, size = FT, hjust = 1)
    xc <- x0 + SZ / 2
    g <- g + txt(xc, YTI, nm(key), size = FT) + txt(xc, YV[1], EDT(key), size = FT) + txt(xc, YV[2], SHT(key), size = FT)
    gate(sprintf("%s: title fits its pane", key), tw(nm(key), FT) <= SZ + GP - 0.3, TRUE)
  }
  for (q in seq_along(LABL)) g <- g + txt(PX0[1] - 0.8, YN[[q]], LABL[[q]], size = FT, hjust = 1)
  g <- g + annotate("text", x = PX0[1] - 0.65 - wtk - 0.5 - YTW / 2, y = (PTOP + PBOT) / 2, label = "Predicted fate probability", angle = 90,
                    size = fs(FT * 0.92), family = FAM, vjust = 0.5)
  YXT <- PBOT - 0.65 - 1.75 * SC - 0.4
  g <- g + txt((PX0[1] + PX0[length(KEYS[[r]])] + SZ) / 2, YXT, "Fate probability", size = FT, vjust = 1)
  ytop <- YXT - 1.75 * SC - 2.4
}
XK <- W - KWD
k0 <- vkey(XK, 0, c("Predicted", "fate", "probability"), COL$fate2, c(0, 1), c(0, 0.5, 1))
kb <- vkey(XK, (ROWT[1] + ROWB[length(ROWB)]) / 2 + k0$h / 2, c("Predicted", "fate", "probability"), COL$fate2, c(0, 1), c(0, 0.5, 1))
g <- g + kb$layers
Y0 <- ytop + 2.4 - 0.6
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f pane %.1f\n", W, -Y0, SZ))
