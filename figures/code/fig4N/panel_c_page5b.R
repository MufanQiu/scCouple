# Step of the figure replay (figures/README.md).
# Fig. 4: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
suppressPackageStartupMessages(library(scattermore))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
DD <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig3R")
OUTD <- Sys.getenv("D_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig4N/panels")); NAME <- Sys.getenv("D_NAME", "fig4N_c_page4")
stopifnot(FT == 6)
DN <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig4N_newchain")
gate("new-chain export md5 (data/fig4N_newchain/fig3a-cells.csv)", unname(tools::md5sum(file.path(DN, "fig3a-cells.csv"))),
     "765b92d1bc19a2d5119ffdedf869d548")
C <- read.csv(file.path(DN, "fig3a-cells.csv")); B <- read.csv(file.path(DD, "fig3a-background-day2.csv"))
CO <- read.csv(file.path(DD, "fig3a-cells.csv"))                                            # the old copy, for the unchanged maps
gate("new export: same columns as the old copy", names(C), names(CO))
for (cn in c("source_pos", "spring_x", "spring_y", "in_paper168", "truth_neu_share", grep("^(L.e|WOT|PRESCIENT)_neu", names(C), value = TRUE)))
  gate(sprintf("new export column %s = old copy (unchanged map)", cn), identical(C[[cn]], CO[[cn]]), TRUE)
gate("new export: round 2's predictions = data/fig3R/fig3a-cells.csv (the repository's copy is the new chain's export)", identical(C$D1.r2_neu, CO$D1.r2_neu), TRUE)
gate("939 day-2 test progenitors", nrow(C), 939)
gate("28,249 day-2 background cells", nrow(B), 28249)
i168 <- C$in_paper168 == 1
gate("168 scored progenitors, each with a clonal fate bias", c(sum(i168), sum(!is.na(C$truth_neu_share[i168]))), c(168, 168))
FSA <- V$fate_splits$larry$all                                       # page5: the 331 day-2 progenitors
iS <- C$in_all == 1
gate("page5: 331 day-2 progenitors (in_all) = fate_splits.larry.all.n_cells", c(sum(iS), FSA$n_cells), c(331, 331))
gate("page5: every in_paper168 row is in in_all", all(iS[i168]), TRUE)
gate("page5: no missing clonal fate bias among the 331", sum(is.na(C$truth_neu_share[iS])), 0)

MAPS <- data.frame(key = c(NA, "L-e", "D1-r2", "WOT", "PRESCIENT"), col = c("truth_neu_share", "L-e_neu", "D1-r2_neu", "WOT_neu", "PRESCIENT_neu"),
                   title = c("Clonal fate bias", "Chreode (round 0)", "Chreode (round 2)", "WOT (default)", "PRESCIENT"),
                   label = c(NA, "Chreode round 0", "Chreode round 2", "WOT (default)", "PRESCIENT"), stringsAsFactors = FALSE)
cc <- function(nm) C[[make.names(nm)]]
MAPS$fs <- c(NA, "round 0", "round 2", "WOT (default)", "PRESCIENT")    # page5: rows of fate_splits.larry.all
MAPS$r <- NA_real_
for (j in 2:5) {
  k <- MAPS$key[j]; b <- V$bias[[k]]; gate(sprintf("%s: values.json label", k), b$label, MAPS$label[j])
  x <- FSA$rows[[MAPS$fs[j]]]; MAPS$r[j] <- x$value
  sc <- grep(sprintf("^%s_s[0-9]$", make.names(MAPS$col[j])), names(C), value = TRUE)
  if (length(sc)) {
    gate(sprintf("%s: drawn prediction = mean of the seeds", k), max(abs(cc(MAPS$col[j]) - rowMeans(C[, sc]))), 0, 2e-6)
    rr <- mean(sapply(sc, function(s) cor(C[[s]][iS], C$truth_neu_share[iS])))      # page4's recomputation: mean over seeds of each seed's r
  } else rr <- cor(cc(MAPS$col[j])[iS], C$truth_neu_share[iS])
  gate(sprintf("page5: %s: r over the 331 (mean over seeds of each seed's r) = fate_splits.larry.all \"%s\" %.4f", k, MAPS$fs[j], x$value),
       rr, x$value, 2e-3)
  gate(sprintf("%s: predictions within [0, 1]", k), all(cc(MAPS$col[j]) >= 0 & cc(MAPS$col[j]) <= 1), TRUE)
}
gate("page5: printed r (fate_splits.larry.all)", sprintf("%.2f", MAPS$r[2:5]), c("0.29", "0.55", "0.34", "0.33"))

# ---- colours ---------------------------------------------------------------------------------------------------------------------------
ramp <- grDevices::colorRamp(COL[[Sys.getenv("D_RAMP", "fate2")]], space = "rgb")
fillof <- function(v) { m <- ramp(pmin(pmax(v, 0), 1)); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }

# ---- geometry (mm): 3 + 2 grid ----------------------------------------------------------------------------------------------------------
MW <- as.numeric(Sys.getenv("D_MW", "26.63")); MG <- as.numeric(Sys.getenv("D_MG", "1.5")); X0 <- 0.3   # map side, map gap, left margin
TWS <- tw(MAPS$title, FT)                                             # page3: titles are the names only
W <- X0 + 3 * MW + 2 * MG + max(0.3, TWS[3] / 2 - MW / 2 + 0.1)        # right margin: the third column's title inside the canvas
XF <- range(B$spring_x); YF <- range(B$spring_y)                   # the full layout, for its aspect
ASP <- diff(XF) / diff(YF)                                          # width / height of the published layout
BOX <- Sys.getenv("D_BOX", "page4")                                  # page5: the map box as a parameter
if (BOX == "page4") {
  cx <- median(C$spring_x[i168]); cy <- median(C$spring_y[i168]); HB <- 2300
} else if (BOX == "median331") {
  cx <- median(C$spring_x[iS]); cy <- median(C$spring_y[iS]); HB <- as.numeric(Sys.getenv("D_HB", "2900"))
} else if (BOX == "all331") {                                         # smallest box of the layout's aspect holding every dot centre
  rx <- range(C$spring_x[iS]); ry <- range(C$spring_y[iS]); cx <- mean(rx); cy <- mean(ry); HB <- max(diff(ry), diff(rx) / ASP)
} else if (BOX == "all331m") {                                       # page5b: every dot wholly inside, its edge D_EDGE mm from the frame
  MW0 <- as.numeric(Sys.getenv("D_MW", "26.63")); MH0 <- MW0 / ASP
  dE <- 0.95 / 2 + 0.25 * 25.4 / 72 + as.numeric(Sys.getenv("D_EDGE", "0.3"))   # centre-to-frame distance needed (mm)
  rx <- range(C$spring_x[iS]); ry <- range(C$spring_y[iS]); cx <- mean(rx); cy <- mean(ry)
  HB <- max(diff(ry) / (1 - 2 * dE / MH0), diff(rx) / (1 - 2 * dE / MW0) / ASP)    # box side s.t. range + 2 dE (in units) fits
} else stop("D_BOX must be page4, median331, all331 or all331m")
if (nzchar(Sys.getenv("D_CX"))) cx <- as.numeric(Sys.getenv("D_CX"))
if (nzchar(Sys.getenv("D_CY"))) cy <- as.numeric(Sys.getenv("D_CY"))
if (nzchar(Sys.getenv("D_HB"))) HB <- as.numeric(Sys.getenv("D_HB"))
WB <- HB * ASP
XR <- cx + c(-WB, WB) / 2; YR <- cy + c(-HB, HB) / 2
inbox <- function(x, y) x >= XR[1] & x <= XR[2] & y >= YR[1] & y <= YR[2]
C <- C[inbox(C$spring_x, C$spring_y), ]; B <- B[inbox(B$spring_x, B$spring_y), ]; i168 <- C$in_all == 1   # page5: i168 is the 331 from here on
NIN <- sum(i168)
cat(sprintf("box %s: centre %.1f, %.1f, height %.1f, width %.1f SPRING units\n", BOX, cx, cy, HB, WB))
cat(sprintf("in the box: %d of 939 progenitors, %d of 331 scored, %d background cells\n", nrow(C), NIN, nrow(B)))
MH <- MW * diff(YR) / diff(XR)
YT1 <- -3.0 * SC; YB1 <- YT1 - MH                                      # row 1: titles start at the canvas top (v1j)
YT2 <- YB1 - 1.0 - 3.0 * SC; YB2 <- YT2 - MH                           # row 2: 1 mm under row 1's maps, then v1j's title band
Y0 <- YB2 - 0.3; HC <- -Y0
cat(sprintf("W %.3f H %.3f MW %.3f MH %.3f\n", W, HC, MW, MH))
REDGE <- 0.95 / 2 + 0.25 * 25.4 / 72                                  # page5b: dot edge (radius plus full rim), mm
sx <- MW / diff(XR); sy <- MH / diff(YR)
EDGE_MIN <- min(c((C$spring_x[i168] - XR[1]) * sx, (XR[2] - C$spring_x[i168]) * sx, (C$spring_y[i168] - YR[1]) * sy,
                  (YR[2] - C$spring_y[i168]) * sy)) - REDGE
cat(sprintf("smallest dot-edge-to-frame distance %.4f mm\n", EDGE_MIN))
if (BOX == "all331m") {
  gate("page5b: 331 of 331 day-2 progenitors in view", NIN, 331)
  gate("page5b: smallest dot-edge-to-frame distance at least 0.3 mm", EDGE_MIN >= 0.3 - 1e-9, TRUE)
}
CELL <- data.frame(row = c(1, 1, 1, 2, 2), col = c(1, 2, 3, 1, 2))
YTk <- c(YT1, YT2)[CELL$row]; YBk <- c(YB1, YB2)[CELL$row]
mx <- function(j, x) X0 + (CELL$col[j] - 1) * (MW + MG) + (x - XR[1]) / diff(XR) * MW
my <- function(j, y) YBk[j] + (y - YR[1]) / diff(YR) * MH
# ---- page3: r inside the map at a corner, clear of every drawn point --------------------------------------------------------------------
RLAB <- lapply(2:5, function(j) c("r", sprintf(" = %.2f", MAPS$r[j]))); RFACE <- c("italic", "plain")
RW <- sapply(RLAB, function(p) sum(mapply(function(a, f) tw(a, FT, f), p, RFACE))); RH <- 0.75 * FT * 25.4 / 72   # label box: width, height (digit height + margin)
INS <- 0.3                                                             # inset of the label box from the map's edges
PSR <- 0.95 / 2; BGR <- 2.2 / 600 * 25.4 / 2                           # radii (mm): scored dots, grey background cells
lab_box <- function(j, corner) {                                       # x0, x1, y0, y1 (mm) of map j's label
  xl <- X0 + (CELL$col[j] - 1) * (MW + MG); w <- RW[j - 1]
  x0 <- if (substr(corner, 2, 2) == "l") xl + INS else xl + MW - INS - w
  y0 <- if (substr(corner, 1, 1) == "b") YBk[j] + INS else YBk[j] + MH - INS - RH
  c(x0, x0 + w, y0, y0 + RH) }
clear <- function(j, corner) {                                         # smallest gap (mm) between the label box and any drawn point's edge
  b <- lab_box(j, corner); v <- cc(MAPS$col[j]); k <- i168 & !is.na(v)
  d <- function(x, y, r) { dx <- pmax(b[1] - x, 0, x - b[2]); dy <- pmax(b[3] - y, 0, y - b[4]); sqrt(dx^2 + dy^2) - r }
  min(d(mx(j, C$spring_x[k]), my(j, C$spring_y[k]), PSR), d(mx(j, B$spring_x), my(j, B$spring_y), BGR)) }
CORNERS <- c("bl", "br", "tl", "tr")
CLR <- sapply(CORNERS, function(cn) sapply(2:5, function(j) clear(j, cn)))
cat("clearance (mm) of the r label, rows = maps 2-5, columns = corners\n"); print(round(CLR, 2))
if (Sys.getenv("D_DRY") == "1") quit(save = "no")
CORNER <- Sys.getenv("D_CORNER", "")                                 # page5: default = first of tl, tr, bl, br that passes
if (!nzchar(CORNER)) { okc <- c("tl", "tr", "bl", "br")[sapply(c("tl", "tr", "bl", "br"), function(cn) all(CLR[, cn] >= 0.5))]
  CORNER <- if (length(okc)) okc[1] else "tl" }
cat(sprintf("r-label corner: %s\n", CORNER))
gate(sprintf("r labels (corner %s) at least 0.5 mm from every drawn point in maps 2-5", CORNER), all(CLR[, CORNER] >= 0.5), TRUE)
gate("titles clear of each other (adjacent title gap at least 1 mm)", {
  tws <- TWS
  all((MW + MG) - (tws[1:2] + tws[2:3]) / 2 >= 1.0) && (MW + MG) - (tws[4] + tws[5]) / 2 >= 1.0 }, TRUE)
gate("titles inside the canvas", {
  tws <- TWS
  xc <- X0 + (CELL$col - 1) * (MW + MG) + MW / 2; all(xc - tws / 2 >= 0 & xc + tws / 2 <= W) }, TRUE)

g <- ggplot()
# grey day-2 cells of all five maps as one raster layer at 600 dpi over the whole canvas (the first layer drawn)
BG <- do.call(rbind, lapply(1:5, function(j) data.frame(x = mx(j, B$spring_x), y = my(j, B$spring_y))))
g <- g + geom_scattermore(data = BG, aes(x, y), colour = COL$map_bg, pointsize = 2.2,
                          pixels = c(round(W / 25.4 * 600), round(HC / 25.4 * 600)), interpolate = FALSE)
set.seed(1)
PS <- 0.95; PST <- 0.25 / (ggplot2::.stroke / 2 * 0.75)            # dot size (mm) and 0.25-pt rims (v1j)
for (j in 1:5) {
  v <- cc(MAPS$col[j]); keep <- i168 & !is.na(v)                      # page5: the same 331 day-2 progenitors (those in the box) in every map
  o <- sample(which(keep))
  f <- fillof(v[o])
  g <- g + annotate("point", x = mx(j, C$spring_x[o]), y = my(j, C$spring_y[o]), shape = 21, size = PS, fill = f, colour = rim62(f), stroke = PST)
  xc <- X0 + (CELL$col[j] - 1) * (MW + MG) + MW / 2
  g <- g + txt(xc, YTk[j] + 1.0, MAPS$title[j], size = FT, vjust = 0)                     # page3: the name only, as map 1's title
  if (j > 1) { b <- lab_box(j, CORNER); g <- g + piece(b[1], (b[3] + b[4]) / 2, RLAB[[j - 1]], RFACE, size = FT, hjust = 0)$layers }
}
gate("page5: each map draws every one of the 331 inside its frame (no missing value)", all(sapply(1:5, function(j) sum(i168 & !is.na(cc(MAPS$col[j])))) == NIN), TRUE)
gate("page5: canvas = page4's (70.635 x 45.323 mm)", round(c(W, HC), 3), c(70.635, 45.323), 2e-3)
cat(sprintf("count in view: %d of 331 (box %s)\n", NIN, BOX))
# the fate-bias key in the sixth cell (row 2, column 3), centred on that cell's map box (cw_common vkey)
RAMP <- COL[[Sys.getenv("D_RAMP", "fate2")]]
k0 <- vkey(0, 0, KEY_TITLES[[4]], RAMP, c(0, 1), c(0, 0.5, 1))
xcell <- X0 + 2 * (MW + MG) + MW / 2
ke <- vkey(xcell - k0$xc, (YT2 + YB2) / 2 + k0$h / 2, KEY_TITLES[[4]], RAMP, c(0, 1), c(0, 0.5, 1))
g <- g + ke$layers
# page5: the two ends named at the bar's left, right-aligned 0.8 mm from its left edge, level with the ticks 1 and 0; 6 pt, regular, ink
xb0 <- ke$xc - KEY_BW / 2; xe <- xb0 - 0.8; ENDS <- c("neutrophil", "monocyte")
g <- g + txt(xe, c(ke$ybar1, ke$ybar0), ENDS, size = 6, hjust = 1, vjust = 0.5)
x5r <- X0 + 1 * (MW + MG) + MW                                        # right edge of map 5 (PRESCIENT), left of the key's cell
gate("page5: key end names at least 1 mm right of map 5", xe - max(tw(ENDS, 6)) - x5r >= 1.0, TRUE)
gate("page5: key end names", ENDS, c("neutrophil", "monocyte"))
gate("page5: key bar 12 mm as page4 (FIG_KEY_BL=12)", KEY_BL, 12)
gate("page5: \"monocyte\" (descender included, half a 6-pt line under its centre) inside the canvas, at least 0.2 mm", ke$ybar0 - 0.5 * 6 * 25.4 / 72 - Y0 >= 0.2, TRUE)
gate("key centred on the sixth cell (mm)", round(ke$xc - xcell, 3), 0)
gate("key block within the map height", k0$h <= MH, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("MW %.2f MH %.2f YT %.2f %.2f YB %.2f %.2f Y0 %.2f\n", MW, MH, YT1, YT2, YB1, YB2, Y0))
