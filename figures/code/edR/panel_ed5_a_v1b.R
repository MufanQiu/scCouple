# Step of the figure replay (figures/README.md).
# Extended Data Fig. 5: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("A_NAME", "ed5_a_v1b")
I <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed5_inputs.csv"))
gate("3,000 training cells at each of t = 0, 1, 2, 4", as.integer(table(I$t[I$set == "train"])), c(3000L, 3000L, 3000L, 3000L))
gate("1,000 test start cells", sum(I$set == "test_start"), 1000L)
W <- 180; XL <- c(-1.6, 1.6); YL <- c(-0.95, 0.95)
GP <- 2.0; KW <- KEY_W(); PW <- (W - 0.3 - 4 * GP - 1.5 - KW) / 5; PH <- PW * diff(YL) / diff(XL)
YTI <- -1.0 * SC - 2.2; PTOP <- YTI - 1.6 * SC; PBOT <- PTOP - PH; PX0 <- 0.3 + (0:4) * (PW + GP)
U <- function(x, y) (x^2 - 1)^2 - 0.15 * x + 2 * y^2
gx <- seq(XL[1], XL[2], length.out = 241); gy <- seq(YL[1], YL[2], length.out = 161); Z <- outer(gx, gy, U)
CL <- grDevices::contourLines(gx, gy, Z, levels = c(-0.1, 0.1, 0.4, 0.8, 1.3, 1.9))
PUR <- c("#CCC9E4", "#AAA1CC", "#857BB8", "#673B90", "#51257F")
ramp <- grDevices::colorRamp(COL$fate2, space = "rgb")
fillof <- function(v) { m <- ramp(pmin(pmax(v, 0), 1)); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }
rim80 <- function(fill) { v <- grDevices::col2rgb(fill) * 0.80; grDevices::rgb(v[1, ], v[2, ], v[3, ], maxColorValue = 255) }
PST <- 0.25 / (ggplot2::.stroke / 2 * 0.75)
TT <- c("t = 0", "t = 1", "t = 2", "t = 4", "Test start cells"); TSET <- c("0", "1", "2", "4")
g <- ggplot(); set.seed(2)
for (k in 1:5) {
  x0 <- PX0[k]; mx <- function(v) x0 + (v - XL[1]) / diff(XL) * PW; my <- function(v) PBOT + (v - YL[1]) / diff(YL) * PH
  for (cl in CL) g <- g + annotate("path", x = mx(cl$x), y = my(cl$y), linewidth = lw(0.3), colour = PUR[2])
  if (k <= 4) { d <- I[I$set == "train" & I$t == as.integer(TSET[k]), ]
    g <- g + annotate("point", x = mx(d$x), y = my(d$y), shape = 16, size = 0.18, colour = "#858482", alpha = 0.55)
  } else { d <- I[I$set == "test_start", ]; d <- d[sample(nrow(d)), ]; f <- fillof(d$p_exact)
    g <- g + annotate("point", x = mx(d$x), y = my(d$y), shape = 21, size = 0.62, fill = f, colour = rim80(f), stroke = PST) +
             txt(mx(-1.0), my(-0.78), "X", size = FT) + txt(mx(1.0), my(-0.78), "Y", size = FT) }
  g <- g + annotate("rect", xmin = x0, xmax = x0 + PW, ymin = PBOT, ymax = PTOP, fill = NA, colour = INK, linewidth = lw(0.3)) +
           (if (k <= 4) piece(x0 + PW / 2, YTI, c("t", paste0(" = ", TSET[k])), c("italic", "plain"), hjust = 0.5)$layers
            else list(txt(x0 + PW / 2, YTI, TT[k], size = FT)))
}
gate("every training and test cell inside the map", all(I$x > XL[1] & I$x < XL[2] & I$y > YL[1] & I$y < YL[2]), TRUE)
XK <- W - KW
kb <- vkey(XK, (PTOP + PBOT) / 2 + 0, c("Fate", "probability"), COL$fate2, c(0, 1), c(0, 0.5, 1), bl = min(KEY_BL, PH - 7))
kb <- vkey(XK, (PTOP + PBOT) / 2 + kb$h / 2, c("Fate", "probability"), COL$fate2, c(0, 1), c(0, 0.5, 1), bl = min(KEY_BL, PH - 7))
g <- g + kb$layers
gate("key inside the maps' height", kb$h <= PTOP - PBOT + 4, TRUE)
Y0 <- PBOT - 0.6
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f map %.1f x %.1f\n", W, -Y0, PW, PH))
