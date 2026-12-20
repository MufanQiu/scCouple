# Step of the figure replay (figures/README.md).
# Fig. 6: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
suppressPackageStartupMessages(library(scattermore))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig6N/panels"); NAME <- Sys.getenv("A_NAME", "fig6N_a_v3")
dir.create(OUTD, recursive = TRUE, showWarnings = FALSE)
A <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig6N_newchain/a.csv"), stringsAsFactors = FALSE)
gate("drawn cells and days", c(nrow(A), sum(A$day == 2), sum(A$day == 4), sum(A$day == 6)), c(46178, 9920, 17127, 19131))
gate("median U by day", round(sapply(c(2, 4, 6), function(d) median(A$U[A$day == d])), 3), c(19.045, 0.406, -5.534))
R4 <- c("#CCC9E4", "#BCB8D9", "#AAA1CC", "#968FC3", "#857BB8", "#775AA3", "#673B90", "#51257F")
VR <- quantile(A$U, c(0.01, 0.99), names = FALSE)
ramp <- grDevices::colorRamp(R4, space = "rgb")
colof <- function(u) { m <- ramp(pmin(pmax((u - VR[1]) / diff(VR), 0), 1)); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- 180; X0 <- 0.3; KW <- KEY_W()
XR <- range(A$x) + c(-1, 1) * 40; YR <- range(A$y) + c(-1, 1) * 40
MW <- as.numeric(Sys.getenv("A_MW", "51")); MG <- (W - X0 - KW - 1.5 - 3 * MW) / 2; MH <- MW * diff(YR) / diff(XR)
gate("gaps between maps 2-8 mm", MG >= 2 & MG <= 8, TRUE)
PT <- -3.4; YTI <- PT + 1.0; PB <- PT - MH; Y0 <- PB - 0.3
mx <- function(j, x) X0 + (j - 1) * (MW + MG) + (x - XR[1]) / diff(XR) * MW
my <- function(y) PB + (y - YR[1]) / diff(YR) * MH
set.seed(1)
L <- list()
for (j in 1:3) {
  d <- A[A$day == c(2, 4, 6)[j], ]; d <- d[sample(nrow(d)), ]
  L[[length(L) + 1]] <- data.frame(x = mx(j, d$x), y = my(d$y), col = colof(d$U))               # that day's cells by U, seeded order
}
P <- do.call(rbind, L)
g <- ggplot() + geom_scattermore(data = P, aes(x, y, colour = col), pointsize = 2.6, interpolate = FALSE,
                                 pixels = c(round(W / 25.4 * 600), round(-Y0 / 25.4 * 600))) + scale_colour_identity()
for (j in 1:3) g <- g + txt(X0 + (j - 1) * (MW + MG) + MW / 2, YTI, sprintf("Day %d", c(2, 4, 6)[j]), size = FT, vjust = 0)
ARMS <- data.frame(cls = c("Neutrophil", "Monocyte", "Undifferentiated"),
                   lx = as.numeric(strsplit(Sys.getenv("A_LX", "2150,2600,1250"), ",")[[1]]),
                   ly = as.numeric(strsplit(Sys.getenv("A_LY", "-2150,1100,-650"), ",")[[1]]),
                   hj = as.numeric(strsplit(Sys.getenv("A_HJ", "0,0.5,0"), ",")[[1]]), stringsAsFactors = FALSE)
for (i in seq_len(nrow(ARMS))) {
  m <- A$day == 6 & A$cls == ARMS$cls[i]; cx <- median(A$x[m]); cy <- median(A$y[m])
  tx <- mx(3, ARMS$lx[i]); ty <- my(ARMS$ly[i])
  g <- g + annotate("segment", x = mx(3, cx), xend = tx, y = my(cy), yend = ty, linewidth = lw(0.3), colour = INK) +
           annotate("point", x = mx(3, cx), y = my(cy), shape = 21, size = 0.6, fill = INK, colour = INK, stroke = 0) +
           txt(tx + ifelse(ARMS$hj[i] == 0, 0.4, 0), ty + ifelse(ARMS$hj[i] == 0.5, 0.9, 0), ARMS$cls[i], size = FT, hjust = ARMS$hj[i],
               vjust = ifelse(ARMS$hj[i] == 0.5, 0, 0.5))
}
xk <- W - KW
k0 <- vkey(xk, 0, "Potential", R4, c(0, 1), c(0, 1), labels = c("Low", "High"))
ke <- vkey(xk, (PT + PB) / 2 + k0$h / 2, "Potential", R4, c(0, 1), c(0, 1), labels = c("Low", "High"))
g <- g + ke$layers
gate("colour scale: the 1st and 99th percentiles of U", round(VR, 3), round(quantile(A$U, c(0.01, 0.99), names = FALSE), 3))
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f map %.1f x %.1f\n", W, -Y0, MW, MH))
