# Step of the figure replay (figures/README.md).
# Fig. 3: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
suppressPackageStartupMessages(library(scattermore))
OUTD <- Sys.getenv("A_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig3N/panels")); NAME <- Sys.getenv("A_NAME", "fig3N_a_page1")
stopifnot(FT == 6)
LAY <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig3R/layers/fig3R_a_surface_r1b")
P <- jsonlite::fromJSON(paste0(LAY, ".json")); IMG <- png::readPNG(paste0(LAY, ".png"))
S <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig3R/toy_a_strip.csv"))
gate("start cell 567 (exact P closest to 0.5)", P$start_index, 567)
gate("simulated paths' share of fate X within the exact probability's tolerance (Python gate)", abs(P$simulated_share_x - P$exact_p_x) < 0.1, TRUE)
FX <- "#DF3D23"; FY <- "#3F69AD"
sets <- c("exact", "otcfm", "prescient"); titles <- c("Exact process", "OT-CFM", "PRESCIENT")
shareX <- sapply(sets, function(s) mean(S$x[S$set == s] < 0))
uniq <- sapply(sets, function(s) nrow(unique(round(S[S$set == s, c("x", "y")], 6))))
gate("shares of fate X (per_start.npz s0: 0.473, 1.000, 0.523)", round(shareX, 3), c(0.473, 1.000, 0.523))
gate("unique endpoints", unname(uniq), c(256, 1, 256))

# the start cell: a filled five-point star as the surface layer's matplotlib "*" (inner radius 0.382 of the outer)
star_xy <- function(cx, cy, r, inner = 0.381966) {
  a <- pi / 2 + (0:9) * pi / 5; rr <- ifelse((0:9) %% 2 == 0, r, r * inner); data.frame(x = cx + rr * cos(a), y = cy + rr * sin(a))
}
# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
SW <- as.numeric(Sys.getenv("A_SW", "44")); W <- SW + 0.6; sc <- SW / P$w; SH <- P$h * sc                 # surface image scaled to SW wide, centred
sx0 <- (W - SW) / 2; sy0 <- -0.3                                   # image top-left at (sx0, sy0)
tomm <- function(p) c(sx0 + p[1] * sc, sy0 - p[2] * sc)              # image mm (from its top-left) -> canvas mm
XR <- c(-2.25, 2.25); YRg <- c(-0.85, 0.85)
PG <- 2.0; PW <- (W - 2 * PG - 0.6) / 3; PH <- PW * diff(YRg) / diff(XR)
ytitle <- sy0 - SH - 1.0; ytop <- ytitle - 2.0; ybot <- ytop - PH; Y0 <- ybot - 0.8 - 2.0 - 1.9
BGd <- S[S$set == "background", ]; st <- S[S$set == "start", ]
paneX <- function(k) 0.3 + (k - 1) * (PW + PG)
BGall <- do.call(rbind, lapply(1:3, function(k) data.frame(x = paneX(k) + (BGd$x - XR[1]) / diff(XR) * PW, y = ybot + (BGd$y - YRg[1]) / diff(YRg) * PH)))
g <- ggplot() + geom_scattermore(data = BGall, aes(x, y), colour = COL$map_bg, pointsize = 2.0,
                                 pixels = c(round(W / 25.4 * 600), round(-Y0 / 25.4 * 600)), interpolate = FALSE) +   # first layer: the panes' grey cells
  annotation_raster(IMG, xmin = sx0, xmax = sx0 + SW, ymin = sy0 - SH, ymax = sy0, interpolate = TRUE)
wx <- tomm(P$well_X); wy <- tomm(P$well_Y); oc <- tomm(P$otcfm)
g <- g + txt(wx[1], wx[2], "X", size = FT, fontface = "bold") + txt(wy[1], wy[2], "Y", size = FT, fontface = "bold")   # on the wells (v9b)
lab <- "OT-CFM"; ly <- oc[2] + 5.0
g <- g + annotate("segment", x = oc[1], xend = oc[1], y = oc[2] + 0.9, yend = ly - 0.9, linewidth = lw(0.3), colour = INK) +
         txt(oc[1], ly, lab, size = FT)
gate("OT-CFM label inside the canvas", oc[1] - tw(lab, FT) / 2 >= 0.3 & oc[1] + tw(lab, FT) / 2 <= W - 0.3, TRUE)
Y0 <- sy0 - SH - 0.3
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f surface %.1f x %.1f\n", W, -Y0, SW, SH))
