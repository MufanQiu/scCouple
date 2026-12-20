# Step of the figure replay (figures/README.md).
# Fig. 3: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
OUTD <- Sys.getenv("B_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig3N/panels")); NAME <- Sys.getenv("B_NAME", "fig3N_b_page1")
stopifnot(FT == 6)
S0 <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig3R/toy_b_scatter.csv"))
S <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed5_scatter.csv"), check.names = FALSE)
S$shuffled <- S[["perm:exact"]]; S$r0 <- S[["chreode-r0"]]
gate("ed5 scatter = toy_b scatter on start, p_exact and the four current tiles",
     sapply(c("start", "p_exact", "exact", "shuffled", "otcfm", "prescient"), function(k) isTRUE(all.equal(S[[k]], S0[[k]], tolerance = 0))), rep(TRUE, 6))
TR <- V$toy$rows
P <- data.frame(col = c("exact", "shuffled", "otcfm", "prescient", "r0"), row = c("exact", "perm:exact", "otcfm", "prescient", "chreode-r0"),
                title = c("Exact process", "Start cells shuffled", "OT-CFM", "PRESCIENT", "Chreode (round 0)"),
                stringsAsFactors = FALSE)
gate("1,000 start cells", nrow(S), 1000)
gate("shuffled = a permutation of the exact process's shares", isTRUE(all.equal(sort(S$shuffled), sort(S$exact))), TRUE)
for (i in seq_len(nrow(P))) {
  R <- TR[[P$row[i]]]
  P$ed[i] <- R$population$value$mean_over_t$mean; P$share[i] <- R$ig_cal_share_of_ceiling$value
  P$mae0[i] <- R$mae$per_seed[[1]]; P$mae[i] <- mean(abs(S[[P$col[i]]] - S$p_exact)); P$cor[i] <- cor(S[[P$col[i]]], S$p_exact)
}
gate("MAE of the plotted points = values.json mae per_seed[0]", round(P$mae, 4), round(P$mae0, 4))
gate("Pearson r of the plotted points", round(P$cor, 3), c(0.997, 0.043, 0.875, 0.950, 0.979))
gate("OT-CFM: every start at 0 or 1", all(S$otcfm %in% c(0, 1)), TRUE)
gate("PRESCIENT range", round(range(S$prescient), 3), c(0.129, 0.773))
ED_TXT <- ifelse(P$ed < 0, paste0(MINUS, sprintf("%.4f", abs(P$ed))), sprintf("%.4f", P$ed))
SH_TXT <- paste0(ifelse(P$share < 0, MINUS, ""), sprintf("%.1f", abs(100 * P$share)), "%")
gate("printed energy distances (means over seeds)", ED_TXT, c("−0.0006", "−0.0006", "0.0068", "0.1346", "0.0007"))
gate("printed information gain explained (means over seeds)", SH_TXT, c("99.1%", "−0.8%", "69.9%", "86.9%", "91.0%"))
A0 <- S[S$start == 567, ]
gate("start of a: exact P and the shares of a's strip", round(c(A0$p_exact, A0$exact, A0$otcfm, A0$prescient, A0$r0), 3), c(0.500, 0.473, 1.000, 0.523, 0.543))

ramp <- grDevices::colorRamp(COL[[Sys.getenv("B_RAMP", "fate2")]], space = "rgb")
rim80 <- function(fill) { v <- grDevices::col2rgb(fill) * 0.80; grDevices::rgb(v[1, ], v[2, ], v[3, ], maxColorValue = 255) }
fillof <- function(v) { m <- ramp(pmin(pmax(v, 0), 1)); grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255) }
PST <- 0.25 / (ggplot2::.stroke / 2 * 0.75)                          # 0.25-pt rims (d)
set.seed(1)
# ---- labels -------------------------------------------------------------
TITLES <- strsplit(Sys.getenv("B_TITLES", "Ground truth|Shuffled|OT-CFM|PRESCIENT|Chreode (round 0)"), "|", fixed = TRUE)[[1]]
LAB <- strsplit(Sys.getenv("B_LAB", "Energy distance|Information gain\nexplained"), "|", fixed = TRUE)[[1]]
YT_LAB <- Sys.getenv("B_YT", "Predicted fate probability"); XT_LAB <- Sys.getenv("B_XT", "Fate probability")
KTL <- strsplit(Sys.getenv("B_KTL", "Predicted|fate probability"), "|", fixed = TRUE)[[1]]
# ---- geometry (mm): 3 + 2 grid ---------------------------------------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("B_W", "90")); DM <- c(-0.05, 1.05); TK <- c(0, 0.5, 1); TKL <- c("0", "0.5", "1")
LP <- 2.2 * SC                                                             # line pitch of the title and value rows
wtk <- max(tw(TKL, FT)); YTW <- 1.9 * SC                                   # tick label width; rotated y title band
LABL <- strsplit(LAB, "\n", fixed = TRUE); NL <- lengths(LABL)        # lines per measure name
LBW <- max(tw(unlist(LABL), FT))                                      # the measure names, right-aligned at the first pane's edge
PX0_1 <- max(LBW + 0.8, 0.3 + YTW + 0.5 + wtk + 0.65)                  # first pane's left edge
GP <- 2.2                                                             # gap between panes (v1)
SZ <- (W - PX0_1 - 2 * GP - 0.3) / 3                                  # pane side from the width, three columns
PXC <- PX0_1 + (0:2) * (SZ + GP)                                      # column left edges
YTI0 <- as.numeric(Sys.getenv("B_YTI", "-2.4")) * SC                       # title row of a grid row, from the row's top (v1)
YNL0 <- list(); y <- YTI0 - LP; YV0 <- numeric(length(LABL))
for (q in seq_along(LABL)) { YNL0[[q]] <- y - (seq_len(NL[q]) - 1) * LP; YV0[q] <- mean(YNL0[[q]]); y <- y - NL[q] * LP }
PTOP0 <- min(unlist(YNL0)) - 1.5 * SC                                  # pane top from the row's top (v1)
ROWH <- -(PTOP0 - SZ - 0.65 - 1.75 * SC - 0.4 - 2.3 * SC)              # one grid row: v1's height from its top to its Y0
RT <- c(0, -ROWH)                                                     # grid row tops (no extra gap: v1's foot and title band separate them)
H <- 2 * ROWH
cat(sprintf("W %.3f H %.3f pane %.3f PX0_1 %.3f ROWH %.3f\n", W, H, SZ, PX0_1, ROWH))
if (Sys.getenv("B_DRY") == "1") quit(save = "no")
CELL <- data.frame(row = c(1, 1, 1, 2, 2), col = c(1, 2, 3, 1, 2))
PX0 <- PXC[CELL$col]; PTOPk <- RT[CELL$row] + PTOP0; PBOTk <- PTOPk - SZ
mx <- function(v, k) PX0[k] + (v - DM[1]) / diff(DM) * SZ
my <- function(v, k) PBOTk[k] + (v - DM[1]) / diff(DM) * SZ
star_xy <- function(cx, cy, r, inner = 0.381966) {
  a <- pi / 2 + (0:9) * pi / 5; rr <- ifelse((0:9) %% 2 == 0, r, r * inner); data.frame(x = cx + rr * cos(a), y = cy + rr * sin(a))
}
gate("every point inside the pane domain", all(unlist(S[, P$col]) >= DM[1] & unlist(S[, P$col]) <= DM[2]), TRUE)
gate("titles fit their panes", all(tw(TITLES, FT) <= SZ + GP - 0.4), TRUE)
gate("values fit their panes", all(tw(c(ED_TXT, SH_TXT), FT) <= SZ), TRUE)

g <- ggplot()
for (k in 1:5) {
  x0 <- PX0[k]; fx <- function(v) mx(v, k); fy <- function(v) my(v, k); PBOT <- PBOTk[k]; PTOP <- PTOPk[k]; r0 <- RT[CELL$row[k]]
  g <- g + annotate("segment", x = fx(0), xend = fx(1), y = fy(0), yend = fy(1), linewidth = lw(0.3), colour = COL$reference, linetype = "22")
  o <- sample(nrow(S)); yv <- S[[P$col[k]]][o]; f <- fillof(yv)
  g <- g + annotate("point", x = fx(S$p_exact[o]), y = fy(yv), shape = 21, size = 0.70, fill = f, colour = rim80(f), stroke = PST)
  sp <- star_xy(fx(A0$p_exact), fy(A0[[P$col[k]]]), 0.85)
  g <- g + annotate("polygon", x = sp$x, y = sp$y, fill = INK, colour = "white", linewidth = lw_abs(0.35))
  g <- g + annotate("segment", x = x0, xend = x0 + SZ, y = PBOT, yend = PBOT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = x0, xend = x0, y = PBOT, yend = PTOP, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = fx(TK), xend = fx(TK), y = PBOT, yend = PBOT - 0.3, linewidth = lw(0.4), colour = INK) +
           annotate("segment", x = x0, xend = x0 - 0.3, y = fy(TK), yend = fy(TK), linewidth = lw(0.4), colour = INK) +
           txt(fx(TK), PBOT - 0.65, TKL, size = FT, vjust = 1)
  if (CELL$col[k] == 1) g <- g + txt(x0 - 0.65, fy(TK), TKL, size = FT, hjust = 1)
  xc <- x0 + SZ / 2
  g <- g + txt(xc, r0 + YTI0, TITLES[k], size = FT) + txt(xc, r0 + YV0[1], ED_TXT[k], size = FT) + txt(xc, r0 + YV0[2], SH_TXT[k], size = FT)
}
for (r in 1:2) {                                                      # per grid row: measure names, y title, x title (v1's, per row)
  r0 <- RT[r]; ks <- which(CELL$row == r); PT_ <- r0 + PTOP0; PB_ <- PT_ - SZ
  for (q in seq_along(LABL)) g <- g + txt(PXC[1] - 0.8, r0 + YNL0[[q]], LABL[[q]], size = FT, hjust = 1)
  g <- g + annotate("text", x = PXC[1] - 0.65 - wtk - 0.5 - YTW / 2, y = (PT_ + PB_) / 2, label = YT_LAB, angle = 90, size = fs(FT),
                    family = FAM, vjust = 0.5)
  g <- g + txt((PX0[min(ks)] + PX0[max(ks)] + SZ) / 2, PB_ - 0.65 - 1.75 * SC - 0.4, XT_LAB, size = FT, vjust = 1)
}
gate("y title within the pane height", tw(YT_LAB, FT) <= SZ + 0.5, TRUE)
gate("measure names clear of the first pane's values", PXC[1] - 0.8 <= PXC[1] + SZ / 2 - max(tw(c(ED_TXT[c(1, 4)], SH_TXT[c(1, 4)]), FT)) / 2 - 0.5, TRUE)
gate("y title inside the canvas", PXC[1] - 0.65 - wtk - 0.5 - YTW >= 0.2, TRUE)
# the shared key in the sixth cell (row 2, column 3), centred on that cell's pane box (cw_common vkey)
RAMP <- COL[[Sys.getenv("B_RAMP", "fate2")]]
k0 <- vkey(0, 0, KEY_TITLES[[1]], RAMP, c(0, 1), c(0, 0.5, 1))
XK <- PXC[3] + SZ / 2 - (k0$xc - 0)                                    # key centre line on the cell's centre
PT2 <- RT[2] + PTOP0; PB2 <- PT2 - SZ
kb <- vkey(XK, (PT2 + PB2) / 2 + k0$h / 2, KEY_TITLES[[1]], RAMP, c(0, 1), c(0, 0.5, 1))
g <- g + kb$layers
gate("key centred on the sixth cell (mm)", round(kb$xc - (PXC[3] + SZ / 2), 3), 0)
gate("key block within the pane height", kb$h <= SZ, TRUE)
gate("key column inside the canvas", XK + KEY_W() <= W + 1e-6, TRUE)
Y0 <- -H
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f pane %.2f LBW %.2f key centre %.2f\n", W, -Y0, SZ, LBW, kb$xc))
