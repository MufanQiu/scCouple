# Step of the figure replay (figures/README.md).
# Fig. 4: draws a panel that a later step replaces on the page.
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

MAPS <- data.frame(key = c(NA, "L-e", "D1-r2", "WOT", "PRESCIENT"), col = c("truth_neu_share", "L-e_neu", "D1-r2_neu", "WOT_neu", "PRESCIENT_neu"),
                   title = c("Clonal fate bias", "Chreode (round 0)", "Chreode (round 2)", "WOT (default)", "PRESCIENT"),
                   label = c(NA, "Chreode round 0", "Chreode round 2", "WOT (default)", "PRESCIENT"), stringsAsFactors = FALSE)
cc <- function(nm) C[[make.names(nm)]]
MAPS$r <- NA_real_
for (j in 2:5) {
  k <- MAPS$key[j]; b <- V$bias[[k]]; gate(sprintf("%s: values.json label", k), b$label, MAPS$label[j])
  MAPS$r[j] <- b$r$value
  sc <- grep(sprintf("^%s_s[0-9]$", make.names(MAPS$col[j])), names(C), value = TRUE)
  if (length(sc)) {
    gate(sprintf("%s: drawn prediction = mean of the seeds", k), max(abs(cc(MAPS$col[j]) - rowMeans(C[, sc]))), 0, 2e-6)
    rr <- mean(sapply(sc, function(s) cor(C[[s]][i168], C$truth_neu_share[i168])))
  } else rr <- cor(cc(MAPS$col[j])[i168], C$truth_neu_share[i168])
  gate(sprintf("%s: r over the 168 recomputed = values.json %.3f", k, b$r$value), rr, b$r$value, 2e-3)
  gate(sprintf("%s: predictions within [0, 1]", k), all(cc(MAPS$col[j]) >= 0 & cc(MAPS$col[j]) <= 1), TRUE)
}
gate("printed r (new chain)", sprintf("%.2f", MAPS$r[2:5]), c("0.23", "0.51", "0.40", "0.36"))

# ---- colours ---------------------------------------------------------------------------------------------------------------------------
ramp <- grDevices::colorRamp(COL[[Sys.getenv("D_RAMP", "fate2")]], space = "rgb")
fillof <- function(v) { m <- ramp(pmin(pmax(v, 0), 1)); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }

# ---- geometry (mm): 3 + 2 grid ----------------------------------------------------------------------------------------------------------
MW <- as.numeric(Sys.getenv("D_MW", "26.63")); MG <- as.numeric(Sys.getenv("D_MG", "1.5")); X0 <- 0.3   # map side, map gap, left margin
TWS <- tw(MAPS$title, FT)                                             # page3: titles are the names only
W <- X0 + 3 * MW + 2 * MG + max(0.3, TWS[3] / 2 - MW / 2 + 0.1)        # right margin: the third column's title inside the canvas
XF <- range(B$spring_x); YF <- range(B$spring_y)                   # the full layout, for its aspect
cx <- median(C$spring_x[i168]); cy <- median(C$spring_y[i168]); HB <- 2300; WB <- HB * diff(XF) / diff(YF)
XR <- cx + c(-WB, WB) / 2; YR <- cy + c(-HB, HB) / 2
inbox <- function(x, y) x >= XR[1] & x <= XR[2] & y >= YR[1] & y <= YR[2]
C <- C[inbox(C$spring_x, C$spring_y), ]; B <- B[inbox(B$spring_x, B$spring_y), ]; i168 <- C$in_paper168 == 1
cat(sprintf("in the box: %d of 939 progenitors, %d of 168 scored, %d background cells\n", nrow(C), sum(i168), nrow(B)))
MH <- MW * diff(YR) / diff(XR)
YT1 <- -3.0 * SC; YB1 <- YT1 - MH                                      # row 1: titles start at the canvas top (v1j)
YT2 <- YB1 - 1.0 - 3.0 * SC; YB2 <- YT2 - MH                           # row 2: 1 mm under row 1's maps, then v1j's title band
Y0 <- YB2 - 0.3; HC <- -Y0
cat(sprintf("W %.3f H %.3f MW %.3f MH %.3f\n", W, HC, MW, MH))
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
CORNER <- Sys.getenv("D_CORNER", "bl")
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
  v <- cc(MAPS$col[j]); keep <- i168 & !is.na(v)                      # the same 168 scored progenitors in every map
  o <- sample(which(keep))
  f <- fillof(v[o])
  g <- g + annotate("point", x = mx(j, C$spring_x[o]), y = my(j, C$spring_y[o]), shape = 21, size = PS, fill = f, colour = rim62(f), stroke = PST)
  xc <- X0 + (CELL$col[j] - 1) * (MW + MG) + MW / 2
  g <- g + txt(xc, YTk[j] + 1.0, MAPS$title[j], size = FT, vjust = 0)                     # page3: the name only, as map 1's title
  if (j > 1) { b <- lab_box(j, CORNER); g <- g + piece(b[1], (b[3] + b[4]) / 2, RLAB[[j - 1]], RFACE, size = FT, hjust = 0)$layers }
}
gate("scored progenitors drawn per map (inside the frame) and outside", c(sum(i168), 168 - sum(i168)), c(166, 2))
# the fate-bias key in the sixth cell (row 2, column 3), centred on that cell's map box (cw_common vkey)
RAMP <- COL[[Sys.getenv("D_RAMP", "fate2")]]
k0 <- vkey(0, 0, KEY_TITLES[[4]], RAMP, c(0, 1), c(0, 0.5, 1))
xcell <- X0 + 2 * (MW + MG) + MW / 2
ke <- vkey(xcell - k0$xc, (YT2 + YB2) / 2 + k0$h / 2, KEY_TITLES[[4]], RAMP, c(0, 1), c(0, 0.5, 1))
g <- g + ke$layers
gate("key centred on the sixth cell (mm)", round(ke$xc - xcell, 3), 0)
gate("key block within the map height", k0$h <= MH, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("MW %.2f MH %.2f YT %.2f %.2f YB %.2f %.2f Y0 %.2f\n", MW, MH, YT1, YT2, YB1, YB2, Y0))
