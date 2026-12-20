# Step of the figure replay (figures/README.md).
# Extended Data Fig. 2: draws panel e.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed3m_common_v2.R"))
suppressPackageStartupMessages(library(scattermore))
NAME <- Sys.getenv("E_NAME", "ed3_e_v2")
BG <- read.csv(file.path(DATA, "ed3m_zesta_bg.csv")); P <- read.csv(file.path(DATA, "ed3m_zesta_pts.csv"), stringsAsFactors = FALSE)
MT <- read.csv(file.path(DATA, "ed3m_zesta_meta.csv"), stringsAsFactors = FALSE)
TIMES <- c(5.25, 10, 12, 18); MAPS <- c("Test bins", METH$name)
FILL <- c("Test bins" = "#FFFFFF", setNames(METH$fill, METH$name)); RIM <- c("Test bins" = COL$ref_line, setNames(METH$rim, METH$name))
for (t in TIMES) for (m in MAPS) {
  d <- P[P$time == t & P$map == m, ]
  gate(sprintf("%g hpf %s: predictions and bins reached", t, m), c(sum(d$count), nrow(d)),
       c(if (m == "Test bins") MT$n_bins[MT$time == t & MT$map == m] else 234, MT$n_bins[MT$time == t & MT$map == m]))
}
gate("test bins per time: 113, 208, 234, 234", MT$n_bins[MT$map == "Test bins" & MT$time %in% TIMES], c(113, 208, 234, 234))
gate("every prediction on a bin of its time", all(paste(P$time, P$x, P$y) %in% paste(BG$time, BG$x, BG$y)), TRUE)
VMAX <- max(P$count[P$time %in% TIMES]); gate("largest count on one bin (PRESCIENT, 18 hpf)", c(VMAX, P$map[P$time %in% TIMES][which.max(P$count[P$time %in% TIMES])]), c("34", "PRESCIENT"))
D1 <- 0.4; DMAX <- 1.6; PADMM <- DMAX / 2 + 0.1
dmm <- function(n) D1 + (DMAX - D1) * (sqrt(n) - 1) / (sqrt(VMAX) - 1)
SZ <- function(n) dmm(n) / 0.753
PSTE <- 0.3 / (ggplot2::.stroke / 2 * 0.75)
g <- ggplot(); ytop <- MAP_PT; bgl <- list(); lay <- list()
for (t in TIMES) {
  b <- BG[BG$time == t, ]; XR <- range(b$x); YR <- range(b$y)
  unit <- (MW - 2 * PADMM) / diff(XR); mh <- diff(YR) * unit + 2 * PADMM; yb <- ytop - mh
  lx <- function(x) PADMM + (x - XR[1]) * unit; ly <- function(y) PADMM + (y - YR[1]) * unit
  labs <- sprintf("%d bins", sapply(MAPS, function(m) MT$n_bins[MT$time == t & MT$map == m]))
  gate(sprintf("%g hpf: counts fit under their maps", t), max(tw(labs, FT)) <= MW + MG - 0.6, TRUE)
  for (k in seq_along(MAPS)) {
    x0 <- mx0(k)
    bgl[[length(bgl) + 1]] <- data.frame(x = x0 + lx(b$x), y = yb + ly(b$y))
    d <- P[P$time == t & P$map == MAPS[k], ]; d <- d[order(-d$count), ]
    lay[[length(lay) + 1]] <- annotate("point", x = x0 + lx(d$x), y = yb + ly(d$y), shape = 21, size = SZ(d$count), fill = FILL[[MAPS[k]]],
                                       colour = RIM[[MAPS[k]]], stroke = PSTE)
    lay[[length(lay) + 1]] <- txt(x0 + MW / 2, yb - 0.25, labs[k], size = FT, vjust = 1)   # count line under the map, as c and d
  }
  lay[[length(lay) + 1]] <- txt(LBL, yb + mh / 2, sprintf("%g hpf", t), size = FT, hjust = 1)
  ytop <- yb - 0.25 - 1.75 * SC - 0.5
}
# size key in the key column: title, then three dot sizes in the published models' grey, stacked
xc <- XK + 0.3 + key_half(); kl <- KEY_TITLES[[2]]; ky <- MAP_PT - (seq_along(kl) - 1) * LP
lay[[length(lay) + 1]] <- txt(xc, ky, kl, size = FK, hjust = 0.5, vjust = 1)
yk <- min(ky) - 1.75 * SC - 0.6
for (n in c(1, 10, 30)) {
  pk <- max(dmm(n), 1.75 * SC) + 0.3; yk <- yk - pk / 2
  lay[[length(lay) + 1]] <- annotate("point", x = xc - 0.6, y = yk, shape = 21, size = SZ(n), fill = COL$baseline, colour = rim62(COL$baseline), stroke = PSTE)
  lay[[length(lay) + 1]] <- txt(xc - 0.6 + DMAX / 2 + 0.6, yk, as.character(n), size = FK, hjust = 0)
  yk <- yk - pk / 2
}
Y0 <- min(ytop + 0.5, yk) - 0.3
BGall <- do.call(rbind, bgl)
g <- g + geom_scattermore(data = BGall, aes(x, y), colour = COL$map_bg, pointsize = as.numeric(Sys.getenv("ED3_BGPX", "4")),
                          pixels = c(round(W / 25.4 * 600), round(-Y0 / 25.4 * 600)), interpolate = FALSE) + lay
for (k in seq_along(MAPS)) g <- g + txt(mx0(k) + MW / 2, MAP_PT + 0.5, map_title(MAPS[k]), size = FT, vjust = 0, lineheight = 0.95)
gate("map titles fit their columns", all(sapply(strsplit(map_title(MAPS), "\n"), function(l) max(tw(l, FT))) <= MW + MG - 0.4), TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("%s: W %.2f H %.2f map %.2f gap %.2f\n", NAME, W, -Y0, MW, MG))
