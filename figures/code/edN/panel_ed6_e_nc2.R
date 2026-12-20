# Step of the figure replay (figures/README.md).
# Extended Data Fig. 6: draws panel e.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("E_NAME", "ed6_e_nc2")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed6_d.csv"), stringsAsFactors = FALSE)
X <- D[D$measure == "ece", ]; MAP <- c(round2 = "Chreode (round 2)", round0 = "Chreode (round 0)", wot = "WOT (default)"); X$name <- MAP[X$row]
M <- unname(MAP); W <- as.numeric(Sys.getenv("E_W", "88")); RN <- 0.3 + max(tw(M, FM)); X0 <- RN + 1.4; X1 <- W - 1.5
xm <- xmap(X0, X1, 0, 0.12); YT <- -3.0 * SC; yv <- rows_y(list(M), YT); names(yv) <- M; YB <- min(yv) - 1.5 * SC
X$y <- yv[X$name]; X$fill <- role_fill(X$name); X$rim <- role_rim(X$fill)
gate("six values inside 0-0.12", nrow(X) == 6 && all(X$value > 0 & X$value < 0.12), TRUE)
ece <- function(r, d) X$value[X$row == r & X$day == d]
gate("ECE day 6 round 0, round 2, WOT; day 4 the same (values.json calibration.ece)", sprintf("%.3f", c(ece("round0", "day6"), ece("round2", "day6"),
     ece("wot", "day6"), ece("round0", "day4"), ece("round2", "day4"), ece("wot", "day4"))), c("0.091", "0.083", "0.078", "0.075", "0.045", "0.059"))
g <- ggplot() + annotate("point", x = xm(X$value), y = X$y, shape = 21, size = 1.15 * SC, fill = ifelse(X$day == "day6", X$fill, "#FFFFFF"), colour = X$rim, stroke = PST)
tk <- c(0, 0.05, 0.1)
g <- g + axis_L(X0, X1, YB, YT, xm(tk), c("0", "0.05", "0.1")) + txt((X0 + X1) / 2, YT + 1.0, "Expected calibration error", size = FT, vjust = 0) + txt(RN, yv, M, size = FM, hjust = 1)
Y0 <- YB - 0.65 - 1.75 * SC - 0.4
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
