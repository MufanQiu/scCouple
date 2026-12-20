# Step of the figure replay (figures/README.md).
# Fig. 5: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("B_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig5N/panels")); NAME <- Sys.getenv("B_NAME", "fig5N_b_page2")
Bd <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5N_newchain/b.csv"))
DF <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5N_newchain/b_diffs.csv"))
dif <- function(day, k) DF$value[DF$day == day & DF$contrast == k]
DIFK <- c("PT-r0 - L-e", "PT-r1 - D1-r1-L3", "PT-r2 - D1-r2-L3")
gate("day 6 paired differences (legend)", round(sapply(DIFK, function(k) dif(6, k)), 3), c(0.062, 0.005, -0.002))
gate("day 4 paired differences (legend)", round(sapply(DIFK, function(k) dif(4, k)), 3), c(0.066, 0.005, 0.003))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
# information gain: b.csv = values.json
ig_want <- unlist(lapply(c(6, 4), function(day) { tab <- if (day == 6) V$table1 else V$table1_day4; P <- V$pretrained_start[[sprintf("day%d", day)]]$rows
  unlist(lapply(0:2, function(r) c(tab$rows[[c("L-e", "D1-r1", "D1-r2")[r + 1]]]$ig$value, P[[sprintf("PT-r%d", r)]]$value))) }))
gate("information gain = values.json (1e-6)", Bd$ig, ig_want, tol = 1e-6)
gate("differences = values.json pretrained_start (1e-6)", c(sapply(DIFK, function(k) dif(6, k)), sapply(DIFK, function(k) dif(4, k))),
     c(sapply(DIFK, function(k) V$pretrained_start$day6$differences[[k]]$calibrated_ig$value), sapply(DIFK, function(k) V$pretrained_start$day4$differences[[k]]$calibrated_ig$value)), tol = 1e-6)
gate("information gain (plotted, not printed), day 6 rounds 1, 2: from scratch 0.125, 0.133; pretrained 0.130, 0.131", round(Bd$ig[Bd$day == 6 & Bd$round > 0], 3),
     c(0.125, 0.130, 0.133, 0.131))
# AUC at day 6: values.json bias.<row>.auroc; from scratch asserted equal to table1
auc_s <- sapply(c("L-e", "D1-r1", "D1-r2"), function(k) V$bias[[k]]$auroc$value)
auc_p <- sapply(c("PT-r0", "PT-r1", "PT-r2"), function(k) V$bias[[k]]$auroc$value)
gate("from-scratch AUC: bias = table1 (1e-12)", unname(auc_s), unname(sapply(c("L-e", "D1-r1", "D1-r2"), function(k) V$table1$rows[[k]]$auroc$value)), tol = 1e-12)
gate("AUC: from scratch 0.633, 0.747, 0.773", round(unname(auc_s), 3), c(0.633, 0.747, 0.773))
gate("AUC: pretrained 0.687, 0.777, 0.760", round(unname(auc_p), 3), c(0.687, 0.777, 0.760))
AU <- data.frame(chain = rep(c("From scratch", "Pretrained"), each = 3), round = rep(0:2, 2), v = c(unname(auc_s), unname(auc_p)))
B <- BAND(); YL <- c(-0.03, 0.25); YTK <- c(0, 0.1, 0.2)
PW <- as.numeric(Sys.getenv("B_PW", "22")); PG <- 2.5
YTW <- 1.9 * SC; YTW2 <- 2 * YTW + 0.2; wtk <- max(tw(c("0", "0.1", "0.2"), FT))
X0 <- 0.3 + YTW2 + 0.5 + wtk + 0.65
xr <- function(k, r) X0 + (k - 1) * (PW + PG) + (r + 0.5) / 3 * PW
yv <- function(v) B$PB + (v - YL[1]) / diff(YL) * (B$PT - B$PB)
gate("every value inside the axis", all(Bd$ig > YL[1] & Bd$ig < YL[2]), TRUE)
YL3 <- c(0.58, 0.82); YTK3 <- c(0.6, 0.7, 0.8); wtk3 <- max(tw(c("0.6", "0.7", "0.8"), FT))
PG3 <- 2.5 + YTW + 0.4 + wtk3 + 0.65                                   # gap before the AUC pane: its own axis title and tick labels
X3 <- X0 + 2 * PW + PG + PG3
yv3 <- function(v) B$PB + (v - YL3[1]) / diff(YL3) * (B$PT - B$PB)
xr3 <- function(r) X3 + (r + 0.5) / 3 * PW
gate("every AUC inside its axis", all(AU$v > YL3[1] & AU$v < YL3[2]), TRUE)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.3 * SC
g <- ggplot()
for (k in 1:2) {
  day <- c(6, 4)[k]; x0 <- X0 + (k - 1) * (PW + PG)
  g <- g + annotate("segment", x = x0, xend = x0 + PW, y = yv(0), yend = yv(0), linewidth = lw(0.3), colour = COL$grid)
  for (ch in c("Pretrained", "From scratch")) {
    d <- Bd[Bd$day == day & Bd$chain == ch, ]; d <- d[order(d$round), ]
    g <- g + annotate("path", x = xr(k, d$round), y = yv(d$ig), linewidth = lw(0.45), colour = COL$chreode, linetype = if (ch == "Pretrained") "22" else "solid") +
             annotate("point", x = xr(k, d$round), y = yv(d$ig), shape = 21, size = PS, fill = if (ch == "Pretrained") "#FFFFFF" else COL$chreode,
                      colour = if (ch == "Pretrained") COL$chreode else rim62(COL$chreode), stroke = PST)
  }
  g <- g + annotate("segment", x = x0, xend = x0 + PW, y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = x0, xend = x0, y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = xr(k, 0:2), xend = xr(k, 0:2), y = B$PB, yend = B$PB - 0.3, linewidth = lw(0.4), colour = INK) +
           annotate("segment", x = x0, xend = x0 - 0.3, y = yv(YTK), yend = yv(YTK), linewidth = lw(0.4), colour = INK) +
           txt(xr(k, 0:2), B$YTK, c("0", "1", "2"), size = FT, vjust = 1) +
           txt(x0 + PW / 2, B$YTI, sprintf("Day %d", day), size = FT, vjust = 0)
  if (k == 1) g <- g + txt(x0 - 0.65, yv(YTK), c("0", "0.1", "0.2"), size = FT, hjust = 1)
}
g <- g + txt(X0 + PW + PG / 2, B$YAX, "Round", size = FT, vjust = 1) +
         annotate("text", x = 0.3 + YTW / 2, y = (B$PT + B$PB) / 2, label = "Information gain", angle = 90, size = fs(FT), family = FAM, vjust = 0.5) +
         annotate("text", x = 0.3 + YTW * 1.5 + 0.2, y = (B$PT + B$PB) / 2, label = "(nats per clonal relative)", angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
# third pane: AUC at day 6, same drawing as the information-gain panes (no zero line: the axis starts at 0.58)
for (ch in c("Pretrained", "From scratch")) {
  d <- AU[AU$chain == ch, ]
  g <- g + annotate("path", x = xr3(d$round), y = yv3(d$v), linewidth = lw(0.45), colour = COL$chreode, linetype = if (ch == "Pretrained") "22" else "solid") +
           annotate("point", x = xr3(d$round), y = yv3(d$v), shape = 21, size = PS, fill = if (ch == "Pretrained") "#FFFFFF" else COL$chreode,
                    colour = if (ch == "Pretrained") COL$chreode else rim62(COL$chreode), stroke = PST)
}
g <- g + annotate("segment", x = X3, xend = X3 + PW, y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X3, xend = X3, y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = xr3(0:2), xend = xr3(0:2), y = B$PB, yend = B$PB - 0.3, linewidth = lw(0.4), colour = INK) +
         annotate("segment", x = X3, xend = X3 - 0.3, y = yv3(YTK3), yend = yv3(YTK3), linewidth = lw(0.4), colour = INK) +
         txt(xr3(0:2), B$YTK, c("0", "1", "2"), size = FT, vjust = 1) + txt(X3 - 0.65, yv3(YTK3), c("0.6", "0.7", "0.8"), size = FT, hjust = 1) +
         txt(X3 + PW / 2, B$YTI, "Day 6", size = FT, vjust = 0) + txt(X3 + PW / 2, B$YAX, "Round", size = FT, vjust = 1) +
         annotate("text", x = X3 - 0.65 - wtk3 - 0.4 - YTW / 2, y = (B$PT + B$PB) / 2, label = "AUC", angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
# key inside the Day 6 pane's empty top-left (no data there: round 0 points sit at -0.011 and 0.051)
kx <- X0 + 1.0; ky <- B$PT - 1.6; GW <- 3.6
for (q in 1:2) {
  yy <- ky - (q - 1) * 2.4 * SC; pre <- q == 2
  g <- g + annotate("segment", x = kx, xend = kx + GW, y = yy, yend = yy, linewidth = lw(0.45), colour = COL$chreode, linetype = if (pre) "22" else "solid") +
           annotate("point", x = kx + GW / 2, y = yy, shape = 21, size = PS, fill = if (pre) "#FFFFFF" else COL$chreode, colour = if (pre) COL$chreode else rim62(COL$chreode), stroke = PST) +
           txt(kx + GW + 0.6, yy, c("From scratch", "Pretrained")[q], size = FK, hjust = 0)
}
kxr <- kx + GW + 0.6 + max(tw(c("From scratch", "Pretrained"), FK))
under <- Bd$day == 6 & xr(1, Bd$round) - 0.8 < kxr                       # day-6 points whose column the key reaches
gate("key above every day-6 point under it (rounds 0 and 1)", c(ky - 2.4 * SC - 1.2 > yv(max(Bd$ig[under])) + 1.0, sort(unique(Bd$round[under]))), c(1, 0, 1))
gate("key inside the Day 6 pane", kx + GW + 0.6 + max(tw(c("From scratch", "Pretrained"), FK)) <= X0 + PW - 0.3, TRUE)
W <- X3 + PW + 0.3
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, B$Y0, 0)
cat(sprintf("W %.2f H %.2f\n", W, -B$Y0))
