# Step of the figure replay (figures/README.md).
# Fig. 2: draws panel d.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
suppressPackageStartupMessages(library(scattermore))
OUTD <- Sys.getenv("D_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig2N/panels")); NAME <- Sys.getenv("D_NAME", "fig2N_d_v2b")
stopifnot(FT == 6); dir.create(OUTD, recursive = TRUE, showWarnings = FALSE)
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig2R")
BG <- read.csv(file.path(D, "b_bg.csv")); P <- read.csv(file.path(D, "b_pts.csv"), stringsAsFactors = FALSE)
gate("source CSV holds the four maps drawn", sort(unique(P$map)), sort(c("test", "pretrained", "pisde", "prescient")))
MAPS <- c("test", "pretrained", "pisde", "prescient")                 # v1: the last map leaves the panel
TITLES <- c("Test bins", "Chreode (pretrained)", "PI-SDE", "PRESCIENT")
P <- P[P$map %in% MAPS, ]
FILL <- c(test = "#FFFFFF", pretrained = "#FFFFFF", pisde = COL$baseline, prescient = COL$baseline)
RIM <- c(test = COL$ref_line, pretrained = COL$chreode, pisde = rim62(COL$baseline), prescient = rim62(COL$baseline))
gate("observed 24-hpf bins", nrow(BG), 5271)
nb <- sapply(MAPS, function(m) sum(P$map == m)); gate("bins reached: 234, 215, 106, 96", unname(nb), c(234, 215, 106, 96))
gate("234 predictions per map", unname(sapply(MAPS, function(m) sum(P$count[P$map == m]))), rep(234, 4))
gate("most on one bin: 1, 3, 17, 22", unname(sapply(MAPS, function(m) max(P$count[P$map == m]))), c(1, 3, 17, 22))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = TRUE)
gate("234 predictions per map = values.json contraction.benches.zesta.counts[\"24.0\"]", 234, V$contraction$benches$zesta$counts[["24.0"]], 0)
gate("234 test bins (map 1) = values.json contraction.benches.zesta.counts[\"24.0\"]", unname(nb[["test"]]), V$contraction$benches$zesta$counts[["24.0"]], 0)
gate("observed 24-hpf bins = values.json ed_table1.zesta.cells_by_time[\"24.0\"].value", nrow(BG), V$ed_table1$zesta$cells_by_time[["24.0"]]$value, 0)
gate("every prediction on an observed bin", all(paste(P$x, P$y) %in% paste(BG$x, BG$y)), TRUE)

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
MG <- 1.2; X0 <- 0.3; W <- as.numeric(if (nzchar(Sys.getenv("D_W"))) Sys.getenv("D_W") else if (file.exists(file.path(dirname(OUTD), "fig2N_c_v2b_size.json"))) round(180 - 2.5 - jsonlite::fromJSON(file.path(dirname(OUTD), "fig2N_c_v2b_size.json"))$width_mm, 2) else "118.64"); MW <- (W - 2 * X0 - 3 * MG) / 4   # v2: four maps in D_W mm
VMAX <- max(P$count); D1 <- 0.7; DMAX <- 3.0
dmm <- function(n) D1 + (DMAX - D1) * (sqrt(n) - 1) / (sqrt(VMAX) - 1)   # dot diameter (mm) by the square root of the count
PADMM <- DMAX / 2 + 0.1
XR <- range(BG$x); YR <- range(BG$y)
unit <- (MW - 2 * PADMM) / diff(XR); MH <- diff(YR) * unit + 2 * PADMM
PT <- -3.4; YTI <- PT + 1.0; PB <- PT - MH
mx <- function(j, x) X0 + (j - 1) * (MW + MG) + PADMM + (x - XR[1]) * unit
my <- function(y) PB + PADMM + (y - YR[1]) * unit
Y0 <- PB - 0.3
BGall <- do.call(rbind, lapply(seq_along(MAPS), function(j) data.frame(x = mx(j, BG$x), y = my(BG$y))))
g <- ggplot() + geom_scattermore(data = BGall, aes(x, y), colour = COL$map_bg, pointsize = 4.2,
                                 pixels = c(round(W / 25.4 * 600), round(-Y0 / 25.4 * 600)), interpolate = FALSE)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75)   # v2b: 0.5 pt (v2 0.4)
SZ <- function(n) dmm(n) / 0.753                                       # ggplot size for a filled circle of that diameter (pch 21)
for (j in seq_along(MAPS)) {
  d <- P[P$map == MAPS[j], ]; d <- d[order(-d$count), ]                # largest first, so the small dots stay visible
  g <- g + annotate("point", x = mx(j, d$x), y = my(d$y), shape = 21, size = SZ(d$count), fill = FILL[[MAPS[j]]], colour = RIM[[MAPS[j]]],
                    stroke = PST)
  xc <- X0 + (j - 1) * (MW + MG) + MW / 2
  xl0 <- X0 + (j - 1) * (MW + MG)
  g <- g + txt(xc, YTI, TITLES[j], size = FT, vjust = 0) + txt(xl0 + 0.4, PB + 0.5, sprintf("%d bins", nb[[j]]), size = FT, hjust = 0, vjust = 0)
}
gate("map titles fit their maps", all(tw(TITLES, FT) <= MW + MG - 0.4), TRUE)
# key in the last section's empty lower left, above its bin count: title, then three dot sizes in the published models' grey
# v1: key in the last remaining map (PRESCIENT)
xk <- X0 + 3 * (MW + MG) + 0.4; ydot <- PB + 0.5 + 1.75 * SC + 1.0 + DMAX / 2; ytt <- ydot + DMAX / 2 + 0.7 + 1.75 * SC   # v2: top line of the two-line title
labs <- c("1", "5", "20"); GK <- 0.5; GI <- 1.6
g <- g + txt(xk, c(ytt, ytt - 1.75 * SC), c("Predictions", "per bin"), size = FK, hjust = 0, vjust = 0); kx <- xk
for (q in seq_along(labs)) {
  n <- as.numeric(labs[q])
  g <- g + annotate("point", x = kx + dmm(n) / 2, y = ydot, shape = 21, size = SZ(n), fill = COL$baseline, colour = rim62(COL$baseline), stroke = PST) +
           txt(kx + dmm(n) + GK, ydot, labs[q], size = FK, hjust = 0)
  kx <- kx + dmm(n) + GK + tw(labs[q], FK) + GI
}
# the empty lower left: no observed bin (nor dot, radius DMAX / 2) inside the box the count and key take, in every map
boxw <- max(tw(c("Predictions", "per bin"), FK), kx - GI - xk) + 0.4; boxh <- ytt + 1.75 * SC - PB
xlim <- XR[1] + (boxw + 0.4 - PADMM) / unit; ylim <- YR[1] + (boxh - PADMM) / unit
gate("count and key clear of every bin (with the largest dot's radius)", sum(BG$x <= xlim + DMAX / 2 / unit & BG$y <= ylim + DMAX / 2 / unit), 0)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f map %.1f x %.1f\n", W, -Y0, MW, MH))
