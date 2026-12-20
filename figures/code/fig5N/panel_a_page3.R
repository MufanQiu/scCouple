# Step of the figure replay (figures/README.md).
# Fig. 5: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("A_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig5N/panels")); NAME <- Sys.getenv("A_NAME", "fig5N_a_page3")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5N_newchain/a.csv"))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$two_by_two
val <- function(g, o) D$ig[D$generator == g & D$objective == o]
gate("values = values.json two_by_two", round(c(val("Stochastic", "Population"), val("Stochastic", "Per-cell"), val("Deterministic", "Population"),
                                                val("Deterministic", "Per-cell")), 6),
     round(c(V$`branching|population`$value, V$`branching|per-cell`$value, V$`deterministic|population`$value, V$`deterministic|per-cell`$value), 6))
gate("information gain printed −0.011, 0.125, −0.034, 0.020", sapply(c(val("Stochastic", "Population"), val("Stochastic", "Per-cell"),
     val("Deterministic", "Population"), val("Deterministic", "Per-cell")), num, 3), c("−0.011", "0.125", "−0.034", "0.020"))
gate("stochastic + per-cell is the highest information gain", D$generator[which.max(D$ig)] == "Stochastic" && D$objective[which.max(D$ig)] == "Per-cell", TRUE)
# correlation with clonal fate bias: values.json two_by_two.r_larry_all
RJ <- V$r_larry_all; KEYS <- c("branching|population", "branching|per-cell", "deterministic|population", "deterministic|per-cell")
RK <- c("L-e", "D1-r1-L3", "L-e-det", "D1-r1-det-L3")
gate("correlation rows: score rows L-e, D1-r1-L3, L-e-det, D1-r1-det-L3", unname(sapply(KEYS, function(k) RJ[[k]]$score_row)), RK)
gate("correlation: 331 day-2 progenitors in every cell", unname(sapply(KEYS, function(k) RJ[[k]]$n_cells)), rep(331, 4))
rm_ <- unname(sapply(KEYS, function(k) RJ[[k]]$value))
gate("correlation printed 0.292, 0.519, 0.320, 0.467", round(rm_, 3), c(0.292, 0.519, 0.320, 0.467))
RV <- data.frame(generator = c("Stochastic", "Stochastic", "Deterministic", "Deterministic"), objective = c("Population", "Per-cell", "Population", "Per-cell"),
                 r = rm_)
rval <- function(g, o) RV$r[RV$generator == g & RV$objective == o]
gate("stochastic + per-cell is the highest correlation", which.max(RV$r), 2)
B <- BAND(); ROWS <- c("Stochastic", "Deterministic"); COLS <- c("Population", "Per-cell"); GAPT <- 0.8; GT <- 3.0
TTL <- c("Information gain", "Correlation with clonal fate bias")
THT <- (B$PT - B$PB - GAPT) / 2; TWD <- max(as.numeric(Sys.getenv("A_TW", "13.5")), (tw(TTL[2], FT) + 0.4 - GAPT) / 2)
YTW <- 1.9 * SC; RLW <- max(tw(ROWS, FT)); X0 <- 0.3 + YTW + 0.6 + RLW + 1.0
RL <- c("Population" = "round 0", "Per-cell" = "round 1")                # names of the stochastic cells
DY <- c(1.2, -1.3)                                                       # value and name centres from the tile centre (mm)
HL <- tint(COL$chreode, 0.72)                                            # light tint of Chreode's orange for the stochastic + per-cell cell
g <- ggplot()
for (k in 1:2) {
  xk <- X0 + (k - 1) * (2 * TWD + GAPT + GT)
  for (i in 1:2) for (j in 1:2) {
    x0 <- xk + (j - 1) * (TWD + GAPT); y1 <- B$PT - (i - 1) * (THT + GAPT); y0 <- y1 - THT
    v <- if (k == 1) val(ROWS[i], COLS[j]) else rval(ROWS[i], COLS[j]); hl <- ROWS[i] == "Stochastic" && COLS[j] == "Per-cell"
    g <- g + annotate("rect", xmin = x0, xmax = x0 + TWD, ymin = y0, ymax = y1, fill = if (hl) HL else "#FFFFFF", colour = "#A7A6A8",
                      linewidth = lw_abs(0.5))
    if (ROWS[i] == "Stochastic") g <- g + txt(x0 + TWD / 2, (y0 + y1) / 2 + DY[1], num(v, 3), size = FTTL) +
                                       txt(x0 + TWD / 2, (y0 + y1) / 2 + DY[2], RL[[COLS[j]]], size = FT)
    else g <- g + txt(x0 + TWD / 2, (y0 + y1) / 2, num(v, 3), size = FTTL)
  }
  xc <- xk + (0:1) * (TWD + GAPT) + TWD / 2
  g <- g + txt(xc, B$YTK, COLS, size = FT, vjust = 1) + txt(mean(xc), B$YAX, "Objective", size = FT, vjust = 1) +
           txt(mean(xc), B$YTI, TTL[k], size = FT, vjust = 0)
}
gate("round names fit their tiles and sit 0.8 mm or more below the value (cap heights)", c(tw(RL, FT) <= TWD - 1.0,
     (DY[1] - 0.716 * FTTL * 25.4 / 72 / 2) - (DY[2] + 0.716 * FT * 25.4 / 72 / 2) >= 0.8), c(TRUE, TRUE, TRUE))
gate("titles fit over their tiles", tw(TTL, FT) <= 2 * TWD + GAPT, c(TRUE, TRUE))
yc <- B$PT - (0:1) * (THT + GAPT) - THT / 2
g <- g + txt(X0 - 1.0, yc, ROWS, size = FT, hjust = 1) +
         annotate("text", x = 0.3 + YTW / 2, y = (B$PT + B$PB) / 2, label = "Generator", angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
W <- X0 + 4 * TWD + 2 * GAPT + GT + 0.3
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, B$Y0, 0)
cat(sprintf("W %.2f H %.2f tile %.1f x %.1f\n", W, -B$Y0, TWD, THT))
