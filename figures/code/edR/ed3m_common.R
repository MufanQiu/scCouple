# Part of the figure replay; see figures/README.md.
# Extended Data Fig. 3 (population forecasts drawn as cells) shared settings:
#   the page's one ramp, the page's key titles, method rows
#   and marks as Fig. 2a (scripts/fig2R/panel_a_v2b.R, without Chreode (small)), and the map grid geometry shared by c, d and e so their
#   columns line up. Sources ed_common.R (cw_common.R).
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
DATA <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR")
OUTD <- Sys.getenv("ED3_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"))
PURPLE <- c("#F2F1F7", "#C8C5E2", "#8880BB", "#444194")
KEY_TITLES <- list(c("Share", "of cells"), c("Predictions", "per bin"))
KEY_W <- function() 0.3 + key_half() + max(key_half(), KEY_BW / 2 + 0.6 + tw("0.0001", FK)) + 0.3   # key column wide enough for this page's widest tick label
ramp_hex <- function(u) { m <- grDevices::colorRamp(PURPLE, space = "rgb")(pmin(pmax(u, 0), 1)); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }
lum <- function(h) { v <- grDevices::col2rgb(h) / 255; 0.2126 * v[1, ] + 0.7152 * v[2, ] + 0.0722 * v[3, ] }
METH <- data.frame(name = c("Chreode (pretrained)", "Chreode (from scratch)", "PI-SDE", "PRESCIENT", "WFR-MFM", "OT-MFM", "OT-CFM"),
                   block = c(1, 1, 2, 2, 2, 2, 2), shape = c(21, 21, 21, 21, 21, 21, 21),
                   fill = c("#FFFFFF", COL$chreode, rep(COL$baseline, 5)), stringsAsFactors = FALSE)
METH$rim <- ifelse(METH$name == "Chreode (pretrained)", COL$chreode, rim62(METH$fill))
# map titles: names wider than a map on two lines
TITLE2 <- c("Chreode (pretrained)" = "Chreode\n(pretrained)", "Chreode (from scratch)" = "Chreode\n(from scratch)")
map_title <- function(n) ifelse(n %in% names(TITLE2), TITLE2[n], n)
# map grid (mm): row labels right-aligned at LBL, nine map columns from MX0, key column at the page's right edge
W <- 180; MW <- as.numeric(Sys.getenv("ED3_MW", "12.3")); LBL <- 0.3 + tw("5.25 hpf", FT); MX0 <- LBL + 1.5
XK <- W - KEY_W(); MG <- (XK - 1.2 - MX0 - 9 * MW) / 8
mx0 <- function(j) MX0 + (j - 1) * (MW + MG)                      # left edge of map column j (1 = observed or test bins)
LP <- 2.15 * SC                                                    # title line pitch
MAP_PT <- -0.4 - 2 * LP - 0.5                                      # top of the first map row under two-line titles
# density maps of c (Veres, tSNE) and d (LARRY, SPRING): rows days, columns observed cells then the eight methods (seed 0); each map the
# 60 x 60 grid over the day's extent at one unit per row (equal x and y scale), light grey where any cell of the day lies, tiles coloured
# by log10 share on the page ramp; "<n> cells" on a line under each map (no corner of these layouts is free of cells)
density_panel <- function(bench, days, lims, ticks, ticklabs, name) {
  TL <- read.csv(file.path(DATA, sprintf("ed3m_%s_tiles.csv", bench)), stringsAsFactors = FALSE)
  BG <- read.csv(file.path(DATA, sprintf("ed3m_%s_bg.csv", bench)), stringsAsFactors = FALSE)
  MT <- read.csv(file.path(DATA, sprintf("ed3m_%s_meta.csv", bench)), stringsAsFactors = FALSE)
  MAPS <- c("Observed cells", METH$name)
  gate("days drawn", sort(unique(MT$day)), sort(days))
  gate("every share inside the key's range", all(log10(TL$share) > lims[1] & log10(TL$share) < lims[2]), TRUE)
  gate("shares of each map sum to 1", all(abs(tapply(TL$share, paste(TL$day, TL$map), sum) - 1) < 1e-9), TRUE)
  gate("every tile on an occupied grid cell", all(paste(TL$day, TL$i, TL$j) %in% paste(BG$day, BG$i, BG$j)), TRUE)
  g <- ggplot(); ytop <- MAP_PT; rects <- list(); texts <- list()
  for (d in days) {
    m0 <- MT[MT$day == d, ][1, ]; mh <- MW * (m0$y1 - m0$y0) / (m0$x1 - m0$x0); cw <- MW / 60; ch <- mh / 60; yb <- ytop - mh
    gate(sprintf("day %s: one extent for the row", d), nrow(unique(MT[MT$day == d, c("x0", "x1", "y0", "y1")])), 1L)
    bg <- BG[BG$day == d, ]
    labs <- sapply(MAPS, function(mp) sprintf("%s cells", fmt_int(MT$n[MT$day == d & MT$map == mp])))
    gate(sprintf("day %s: counts fit under their maps", d), max(tw(labs, FT)) <= MW + MG - 0.6, TRUE)
    for (k in seq_along(MAPS)) {
      x0 <- mx0(k)
      rects[[length(rects) + 1]] <- data.frame(xmin = x0 + bg$i * cw, xmax = x0 + (bg$i + 1) * cw, ymin = yb + bg$j * ch, ymax = yb + (bg$j + 1) * ch, fill = COL$map_bg)
      t <- TL[TL$day == d & TL$map == MAPS[k], ]
      u <- (log10(t$share) - lims[1]) / diff(lims)
      rects[[length(rects) + 1]] <- data.frame(xmin = x0 + t$i * cw, xmax = x0 + (t$i + 1) * cw, ymin = yb + t$j * ch, ymax = yb + (t$j + 1) * ch, fill = ramp_hex(u))
      texts[[length(texts) + 1]] <- txt(x0 + MW / 2, yb - 0.25, labs[[k]], size = FT, vjust = 1)   # count line under the map
    }
    texts[[length(texts) + 1]] <- txt(LBL, yb + mh / 2, sprintf("Day %s", d), size = FT, hjust = 1)
    ytop <- yb - 0.25 - 1.75 * SC - 0.5
  }
  R <- do.call(rbind, rects)
  g <- g + geom_rect(data = R, aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax), fill = R$fill, colour = NA) + texts
  for (k in seq_along(MAPS)) g <- g + txt(mx0(k) + MW / 2, MAP_PT + 0.5, map_title(MAPS[k]), size = FT, vjust = 0, lineheight = 0.95)
  gate("map titles fit their columns", all(sapply(strsplit(map_title(MAPS), "\n"), function(l) max(tw(l, FT))) <= MW + MG - 0.4), TRUE)
  ka <- vkey(XK, MAP_PT, KEY_TITLES[[1]], PURPLE, lims, ticks, labels = ticklabs)
  g <- g + ka$layers
  Y0 <- min(ytop + 0.5, MAP_PT - ka$h) - 0.3
  write_gates(dirname(OUTD), name)
  save_panel(g, OUTD, name, 0, W, Y0, 0)
  cat(sprintf("%s: W %.2f H %.2f map %.2f gap %.2f\n", name, W, -Y0, MW, MG))
}
