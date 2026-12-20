# Step of the figure replay (figures/README.md).
# Fig. 6: draws panel e.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("C_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig6N/panels")); NAME <- Sys.getenv("C_NAME", "fig6N_d_v1i")
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig6N_newchain")
L <- read.csv(file.path(D, "c_levels_r331.csv"), stringsAsFactors = FALSE); DF <- read.csv(file.path(D, "c_r331.csv"), stringsAsFactors = FALSE)   # v1i
MET <- c("ig", "auc", "r"); ROWS <- c("marker", "round0", "round2")
TTL <- list(ig = "Information gain", auc = "AUC", r = c("Correlation with", "clonal fate bias"))
LIM <- list(ig = c(-0.12, 0.30), auc = c(0.5, 0.95), r = c(0, 0.75)); TK <- list(ig = c(-0.1, 0, 0.1, 0.2, 0.3), auc = c(0.5, 0.7, 0.9), r = c(0, 0.2, 0.4, 0.6))
lv <- function(m, r, k = "value") L[[k]][L$metric == m & L$row == r]
dd <- function(m) DF$value[DF$metric == m & DF$row == "round2"]
gate("printed paired differences", sprintf("%+.3f", sapply(MET, dd)), c("+0.142", "+0.105", "+0.132"))   # v1i
# v1h: asterisk iff the paired difference's 95% CI lies above zero (values.json, read only)
VJ <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$marker_baseline
VD <- VJ$differences$round2_minus_marker
VD[["r"]] <- VJ$larry_all$differences$round2_minus_marker$r   # v1i: r on the 331 day-2 progenitors
gate("values.json larry_all on the 331 (v1i)", VJ$larry_all$n_cells, 331L)
VK <- c(ig = "calibrated_ig_day6", auc = "auroc", r = "r")
CI <- t(sapply(MET, function(m) unlist(VD[[VK[[m]]]]$ci95)))
gate("values.json differences = the drawn ones (3 decimals)", sprintf("%+.3f", sapply(MET, function(m) VD[[VK[[m]]]]$value)), sprintf("%+.3f", sapply(MET, dd)))
gate("values.json ci95 (4 decimals)", sprintf("%.4f", t(CI)), c("0.0695", "0.2126", "0.0098", "0.1994", "0.0478", "0.2144"))   # v1i
STAR <- setNames(ifelse(CI[, 1] > 0, "*", ""), MET)
LAB <- setNames(paste0(sprintf("%+.3f", sapply(MET, dd)) |> sub(pattern = "-", replacement = MINUS), STAR), MET)
gate("printed bracket labels", unname(LAB), c("+0.142*", "+0.105*", "+0.132*"))   # v1i
gate("round 2 above the markers on every measure", all(sapply(MET, function(m) lv(m, "round2") > lv(m, "marker"))), TRUE)
FILL <- c(marker = COL$baseline, round0 = COL$chreode_light, round2 = COL$chreode)
RIM <- c(marker = rim62(COL$baseline), round0 = COL$chreode, round2 = rim62(COL$chreode))
KEYL <- c(marker = "Marker genes", round0 = "Chreode (round 0)", round2 = "Chreode (round 2)")

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("C_W", NA)); stopifnot(!is.na(W), W > 50, W < 90)      # v1f: canvas width from the page step
PH <- as.numeric(Sys.getenv("C_PH", "27.552"))                                    # v1f: e's plot height
PT <- -as.numeric(Sys.getenv("ROW_T", "7.849488049")); PB <- PT - PH; YTI <- PT + 1.391   # v1f: titles on e's numbers row
tkl <- function(v) sapply(v, function(x) if (x == 0) "0" else num(x, if (abs(x * 10 - round(x * 10)) > 1e-9) 2 else 1))
wtk <- sapply(TK, function(t) max(tw(tkl(t), FT))) + 0.65 + 0.3; GP <- 2.0
RM <- 1.0; PW <- (W - 0.3 - RM - sum(wtk) - 2 * GP) / 3
XP0 <- c(); x <- 0.3
for (k in 1:3) { x <- x + wtk[k]; XP0 <- c(XP0, x); x <- x + PW + GP }
names(XP0) <- MET
XS <- function(m, i) XP0[[m]] + c(0.2, 0.5, 0.8)[i] * PW
YS <- function(m, v) PB + (v - LIM[[m]][1]) / diff(LIM[[m]]) * PH
gate("every interval inside its axis", all(sapply(MET, function(m) all(c(lv(m, ROWS, "lo"), lv(m, ROWS, "hi")) > LIM[[m]][1] &
                                                             c(lv(m, ROWS, "lo"), lv(m, ROWS, "hi")) < LIM[[m]][2]))), TRUE)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.4 * SC
g <- ggplot()
for (m in MET) {
  if (LIM[[m]][1] < 0) g <- g + annotate("segment", x = XP0[[m]], xend = XP0[[m]] + PW, y = YS(m, 0), yend = YS(m, 0), linewidth = lw(0.3), colour = COL$grid)
  for (i in 1:3) {
    r <- ROWS[i]
    g <- g + annotate("segment", x = XS(m, i), xend = XS(m, i), y = YS(m, lv(m, r, "lo")), yend = YS(m, lv(m, r, "hi")), linewidth = lw(0.45), colour = INK) +
             annotate("point", x = XS(m, i), y = YS(m, lv(m, r)), shape = 21, size = PS, fill = FILL[[r]], colour = RIM[[r]], stroke = PST)
  }
  # bracket from the marker genes to round 2, over the highest interval, the paired difference on it
  yb <- YS(m, max(lv(m, ROWS, "hi"))) + 0.9
  g <- g + annotate("segment", x = XS(m, 1), xend = XS(m, 3), y = yb, yend = yb, linewidth = lw(0.4), colour = INK) +
           annotate("segment", x = XS(m, c(1, 3)), xend = XS(m, c(1, 3)), y = yb, yend = yb - 0.5 * SC, linewidth = lw(0.4), colour = INK) +
           txt((XS(m, 1) + XS(m, 3)) / 2, yb + 0.35, LAB[[m]], size = FT, vjust = 0)
  gate(sprintf("%s bracket label inside the plot", m), yb + 0.35 + 1.75 * SC <= PT + 0.1, TRUE)
  gate(sprintf("%s bracket label inside the plot's width (v1h)", m), (XS(m, 1) + XS(m, 3)) / 2 + c(-1, 1) * tw(LAB[[m]], FT) / 2 >= XP0[[m]] &
       (XS(m, 1) + XS(m, 3)) / 2 + c(-1, 1) * tw(LAB[[m]], FT) / 2 <= XP0[[m]] + PW, c(TRUE, TRUE))
  tk <- TK[[m]]
  g <- g + annotate("segment", x = XP0[[m]], xend = XP0[[m]] + PW, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[[m]], xend = XP0[[m]], y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = XP0[[m]], xend = XP0[[m]] - 0.3, y = YS(m, tk), yend = YS(m, tk), linewidth = lw(0.4), colour = INK) +
           txt(XP0[[m]] - 0.65, YS(m, tk), tkl(tk), size = FT, hjust = 1)
  tl <- TTL[[m]]
  g <- g + txt(XP0[[m]] + PW / 2, YTI + (rev(seq_along(tl)) - 1) * 2.1 * SC, tl, size = FT, vjust = 0)
}
gate("titles fit their plots (with the gap) and the canvas", all(sapply(MET, function(m) max(tw(TTL[[m]], FT)) <= PW + GP + 1.5)) &
     XP0[["r"]] + PW / 2 + max(tw(TTL$r, FT)) / 2 <= W - 0.2, TRUE)
# key, one line under the plots, centred on them
GK <- 0.6; GI <- 2.4; DW <- 1.6
wk <- sum(DW + GK + tw(KEYL, FK)) + 2 * GI; kx <- KX0 <- min(max((XP0[["ig"]] + XP0[["r"]] + PW) / 2 - wk / 2, 0.3), W - 0.3 - wk); YK <- PB - 3.697   # v1g: baseline on e's second category line
for (r in ROWS) {
  g <- g + annotate("point", x = kx + DW / 2, y = YK, shape = 21, size = PS, fill = FILL[[r]], colour = RIM[[r]], stroke = PST) +
           txt(kx + DW + GK, YK, KEYL[[r]], size = FK, hjust = 0)
  kx <- kx + DW + GK + tw(KEYL[[r]], FK) + GI
}
gate("key inside the canvas", kx - GI <= W - 0.3 + 1e-9 & KX0 >= 0.3 - 1e-9, TRUE)
Y0 <- YK - 1.2 * SC
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f plot %.1f x %.1f PT %.2f PB %.2f\n", W, -Y0, PW, PH, PT, PB))
