# Step of the figure replay (figures/README.md).
# Extended Data Fig. 6: draws a panel that a later step replaces on the page.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("A_NAME", "ed6_a_nc1")
A <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_a.csv"), stringsAsFactors = FALSE)
gate("17 rows exported", nrow(A), 17L)
gate("17 rows drawn", nrow(A), 17L)
T1 <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/table1.csv"), stringsAsFactors = FALSE)
both <- A$name %in% T1$name & !is.na(suppressWarnings(as.numeric(A$auc)))
gate("AUC equal in values.json bias and table1 for every row in both", max(abs(as.numeric(A$auc[both]) - T1$d6_auroc[match(A$name[both], T1$name)])) < 1e-9, TRUE)
cs <- A$name %in% c("CoSpar (default)"); A$auc[cs] <- T1$d6_auroc[match(A$name[cs], T1$name)]
gate("CoSpar AUC as Fig. 3d prints it", sprintf("%.2f", as.numeric(A$auc[cs])), "0.73")
BLK <- list(1:3, 4:6, 7:10, 11:14, 15:17)
gate("blocks start at round 2, the pretrained start, OT-CFM, WOT (default), the targets", A$name[sapply(BLK, `[`, 1)],
     c("Chreode (round 2)", "Chreode (round 2, pretrained start)", "OT-CFM", "WOT (default)", "Targets (round 1)"))
W <- as.numeric(Sys.getenv("A_W", "88")); TH <- 2.6 * SC; GG <- 1.6 * SC; TW <- 8.6; HL <- 0.25; GB <- 1.5
RN <- 0.3 + max(tw(A$name, FM)); X0 <- RN + 1.2
xl <- c(X0, X0 + TW + GB, X0 + 2 * TW + GB, X0 + 3 * TW + GB)
YT <- -0.3; gi <- rep(seq_along(BLK), lengths(BLK)); A$ytop <- YT - (seq_len(nrow(A)) - 1) * TH - (gi - 1) * GG
ramp <- grDevices::colorRamp(COL$fate2, space = "rgb")
fillv <- function(v, rg) { m <- ramp(pmin(pmax((v - rg[1]) / diff(rg), 0), 1)); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }
lum <- function(h) { v <- grDevices::col2rgb(h) / 255; 0.2126 * v[1, ] + 0.7152 * v[2, ] + 0.0722 * v[3, ] }
COLS <- list(list("auc", "AUC", c(0.5, 0.9)), list("cd34", "Cd34", c(0, 0.7)), list("day2", "Day 2", c(0, 0.7)), list("cospar", "CoSpar", c(0, 0.7)))
g <- ggplot()
for (k in 1:4) {
  v <- suppressWarnings(as.numeric(A[[COLS[[k]][[1]]]])); has <- !is.na(v); f <- ifelse(has, fillv(ifelse(has, v, 0), COLS[[k]][[3]]), "#FFFFFF")
  g <- g + annotate("rect", xmin = xl[k] + HL / 2, xmax = xl[k] + TW - HL / 2, ymin = A$ytop - TH + HL / 2, ymax = A$ytop - HL / 2, fill = f, colour = NA) +
           txt(xl[k] + TW / 2, A$ytop - TH / 2, ifelse(has, num(ifelse(has, v, 0), 2), "–"), size = FT, colour = ifelse(has & lum(f) < 0.45, "#FFFFFF", INK))
}
YB <- min(A$ytop) - TH
for (k in 1:4) g <- g + txt(xl[k] + TW / 2, YB - 0.65, COLS[[k]][[2]], size = FT, vjust = 1)
g <- g + txt(xl[2] + TW / 2 + tw("Cd34", FT) / 2 + 0.05, YB - 0.65 + 0.75 * SC, "+", size = FT, hjust = 0, vjust = 1)
g <- g + txt(RN, A$ytop - TH / 2, A$name, size = FM, hjust = 1)
gate("Fig. 3d's round 2 values", sprintf("%.2f", c(A$auc[1], A$cd34[1], A$day2[1], A$cospar[1])), c("0.77", "0.53", "0.55", "0.59"))
xk <- W - KEY_W(); gate("keys right of the tiles", xk >= xl[4] + TW + 1.0, TRUE)
ka <- vkey(xk, A$ytop[1], KEY_TITLES[[2]], COL$fate2, c(0.5, 0.9), c(0.5, 0.7, 0.9))
k0 <- vkey(xk, 0, KEY_TITLES[[3]], COL$fate2, c(0, 0.7), c(0, 0.35, 0.7))
kc <- vkey(xk, YB + k0$h, KEY_TITLES[[3]], COL$fate2, c(0, 0.7), c(0, 0.35, 0.7))
g <- g + ka$layers + kc$layers
gate("the two keys apart", A$ytop[1] - ka$h > YB + k0$h + 1.0, TRUE)
Y0 <- YB - 0.65 - 1.75 * SC - 0.5
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f names %.1f\n", W, -Y0, RN))
