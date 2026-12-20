# Step of the figure replay (figures/README.md).
# Extended Data Fig. 8: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
suppressPackageStartupMessages(library(scattermore))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("A_NAME", "ed7_a_nc1")
A <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed7_a.csv"), stringsAsFactors = FALSE)
BG <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5N_newchain/d_bg.csv"))
CLONES <- c(4141, 2224, 1219)
SETS <- c("Clonal relatives", "Chreode (round 2)", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "WOT (default)")
GRP <- c("Neutrophil", "Monocyte", "Undifferentiated", "Other"); GCOL <- c(COL$neu, COL$mo, "#A7A6A8", "#5E5D61")
gate("64 samples per method and clone", all(sapply(CLONES, function(k) sapply(SETS[-1], function(s) sum(A$clone == k & A$set == s))) == 64), TRUE)
gate("relatives per clone 26, 17, 28", sapply(CLONES, function(k) sum(A$clone == k & A$set == SETS[1])), c(26, 17, 28))
cnt41 <- table(factor(A$group[A$clone == 4141 & A$set == SETS[1]], levels = GRP))
gate("clone 4141 relatives 18/5/3/0 (Fig. 4d)", as.vector(cnt41), c(18, 5, 3, 0))
XR <- c(-2000, 3060); YR <- c(-2270, 1700)
gate("every point inside the frame", all(A$x > XR[1] & A$x < XR[2] & A$y > YR[1] & A$y < YR[2]), TRUE)
LBW <- 0.3 + max(tw(paste("Clone", CLONES), FT)) + 1.2
W <- 180; MG <- 1.2; X0 <- LBW; MW <- (W - X0 - 0.3 - 6 * MG) / 7; MH <- MW * diff(YR) / diff(XR)
BH <- 0.9; RG <- 2.2 * SC                                                   # bar height; gap between rows
YT0 <- -3.0 * SC
rowtop <- function(i) YT0 - (i - 1) * (MH + 0.5 + BH + 0.6 + 1.75 * SC + RG)
mx <- function(j, x) X0 + (j - 1) * (MW + MG) + (x - XR[1]) / diff(XR) * MW
my <- function(i, y) rowtop(i) - MH + (y - YR[1]) / diff(YR) * MH
inb <- BG$x > XR[1] & BG$x < XR[2] & BG$y > YR[1] & BG$y < YR[2]
BGall <- do.call(rbind, lapply(1:3, function(i) do.call(rbind, lapply(1:7, function(j) data.frame(x = mx(j, BG$x[inb]), y = my(i, BG$y[inb]))))))
YLAST <- rowtop(3) - MH - 0.5 - BH - 0.6 - 1.75 * SC
YK <- YLAST - 1.4 - 0.9 * SC; Y0 <- YK - 1.6 * SC
g <- ggplot() + geom_scattermore(data = BGall, aes(x, y), colour = COL$map_bg, pointsize = 2.2,
                                 pixels = c(round(W / 25.4 * 600), round(-Y0 / 25.4 * 600)), interpolate = FALSE)
PSTt <- 0.25 / (ggplot2::.stroke / 2 * 0.75); PS <- 0.95
set.seed(1); uniq <- list()
for (i in 1:3) {
  k <- CLONES[i]; PROG <- A[A$clone == k & A$set == "Progenitor", ]
  g <- g + txt(0.3, rowtop(i) - MH / 2, paste("Clone", k), size = FT, hjust = 0)
  for (j in 1:7) {
    d <- A[A$clone == k & A$set == SETS[j], ]; d <- d[sample(nrow(d)), ]
    f <- GCOL[match(d$group, GRP)]
    g <- g + annotate("point", x = mx(j, d$x), y = my(i, d$y), shape = 21, size = PS, fill = f, colour = rim62(f), stroke = PSTt) +
             annotate("point", x = mx(j, PROG$x), y = my(i, PROG$y), shape = 21, size = 1.9, fill = NA, colour = INK, stroke = 0.5 / (ggplot2::.stroke / 2 * 0.75))
    x0 <- X0 + (j - 1) * (MW + MG); xc <- x0 + MW / 2
    sh <- as.vector(table(factor(d$group, levels = GRP))) / nrow(d); cx <- c(0, cumsum(sh)) * MW + x0
    yb <- rowtop(i) - MH - 0.5
    for (q in 1:4) if (sh[q] > 0) g <- g + annotate("rect", xmin = cx[q], xmax = cx[q + 1], ymin = yb - BH, ymax = yb, fill = GCOL[q], colour = NA)
    u <- nrow(unique(d[, c("x", "y")])); uniq[[paste(k, SETS[j])]] <- u
    g <- g + txt(xc, yb - BH - 0.6, if (j == 1) sprintf("%d relatives", u) else sprintf("%d unique", u), size = FT, vjust = 1)
    if (i == 1) g <- g + txt(xc, YT0 + 1.0, SETS[j], size = FT, vjust = 0)
  }
}
gate("clone 4141 OT-CFM on one cell (Fig. 4d)", uniq[["4141 OT-CFM"]], 1)
labs <- c(GRP, "Progenitor"); GK <- 0.6; GI <- 2.6; DW <- 1.4
wk <- sum(DW + GK + tw(labs, FK)) + GI * (length(labs) - 1); kx <- X0 + (W - X0) / 2 - wk / 2
for (q in seq_along(labs)) {
  if (q <= 4) g <- g + annotate("point", x = kx + DW / 2, y = YK, shape = 21, size = PS * 1.3, fill = GCOL[q], colour = rim62(GCOL[q]), stroke = PSTt)
  else g <- g + annotate("point", x = kx + DW / 2, y = YK, shape = 21, size = 1.9, fill = NA, colour = INK, stroke = 0.5 / (ggplot2::.stroke / 2 * 0.75))
  g <- g + txt(kx + DW + GK, YK, labs[q], size = FK, hjust = 0); kx <- kx + DW + GK + tw(labs[q], FK) + GI
}
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f map %.1f x %.1f\n", W, -Y0, MW, MH)); print(unlist(uniq))
