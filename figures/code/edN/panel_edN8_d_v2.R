# Step of the figure replay (figures/README.md).
# Extended Data Fig. 7: draws a panel that a later step replaces on the page.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edN/edN_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("D_NAME", "edN8_d_v2")
VA <- jsonlite::fromJSON(VJ, simplifyVector = FALSE)$ablation
VN <- c("Shuffled targets" = "permuted table", "Population objective" = "round 0 (population)", "Deterministic" = "deterministic landscape",
        "No cell-cycle regression" = "projection without cycle regression", "No day 4" = "no day-4 population",
        "Nearest-neighbour targets" = "nearest-cell attachment", "Reconstruction encoder" = "reconstruction encoder",
        "No rotation term" = "potential only (S = 0)", "Sinkhorn divergence" = "Sinkhorn objective")
ORD <- c("Shuffled targets", "Population objective", "Deterministic", "No cell-cycle regression", "No day 4", "Nearest-neighbour targets",
         "Reconstruction encoder", "No rotation term", "Sinkhorn divergence")
gate("ten values.json ablation rows; each drawn row maps to one", c(length(VA), sapply(VN, function(nm) sum(sapply(VA, function(a) a$name) == nm))), c(10, rep(1, 9)))
vrow <- function(nm) VA[[which(sapply(VA, function(a) a$name) == nm)]]
gate("round 1's score row (the reference of every difference)", vrow("Self-coupling, round 1")$score_row, "D1-r1-L3")
R <- data.frame(row = names(VN), stringsAsFactors = FALSE)
R$ig <- sapply(VN, function(nm) vrow(nm)$ig$value); R$dhi <- sapply(VN, function(nm) vrow(nm)$delta$ci95[[2]])
R <- R[order(R$ig), ]
gate("rows in ascending information gain = Fig. 5c's order", R$row, ORD)
gi <- ifelse(R$dhi < 0, 1, 2)
gate("groups as Fig. 5c: the first four intervals below zero, the last five not", gi, c(1, 1, 1, 1, 2, 2, 2, 2, 2))
R$sr <- unname(sapply(VN[R$row], function(nm) vrow(nm)$score_row))
for (s in c("auc", "r")) {
  k <- if (s == "auc") "auroc_minus_round1" else "r_larry_all_minus_round1"
  R[[paste0(s, "_d")]] <- unname(sapply(VN[R$row], function(nm) vrow(nm)[[k]]$value))
  R[[paste0(s, "_lo")]] <- unname(sapply(VN[R$row], function(nm) vrow(nm)[[k]]$ci95[[1]]))
  R[[paste0(s, "_hi")]] <- unname(sapply(VN[R$row], function(nm) vrow(nm)[[k]]$ci95[[2]]))
  gate(sprintf("%s: every interval holds its difference", s), all(R[[paste0(s, "_lo")]] <= R[[paste0(s, "_d")]] & R[[paste0(s, "_d")]] <= R[[paste0(s, "_hi")]]), TRUE)
}
gate("AUC difference = variant AUC - round 1 AUC (1e-9)", R$auc_d, unname(sapply(VN[R$row], function(nm) vrow(nm)$auroc$value)) - vrow("Self-coupling, round 1")$auroc$value, tol = 1e-9)
THREE <- c("Shuffled targets", "Population objective", "Deterministic")
gate("AUC intervals below zero: shuffled targets, population objective, deterministic (new chain)", R$row[R$auc_hi < 0], THREE)
gate("shuffled targets' correlation below zero (interval)", vrow("permuted table")$r_larry_all$ci95[[2]] < 0, TRUE)
gate("printed differences (3 decimals), AUC then r: shuffled, population", sprintf("%+.3f", c(R$auc_d[1:2], R$r_d[1:2])), c("-0.270", "-0.113", "-0.597", "-0.226"))
W <- 180; RN <- 0.3 + max(tw(R$row, FM)); GC <- 8.0; PW <- (W - 2.2 - RN - 1.4 - GC) / 2; XP <- c(RN + 1.4, RN + 1.4 + PW + GC)
RG <- list(c(-0.4, 0.15), c(-0.75, 0.2)); TK <- list(c(-0.4, -0.3, -0.2, -0.1, 0, 0.1), c(-0.6, -0.4, -0.2, 0, 0.2))
TT <- c("AUC, neutrophil- against monocyte-biased clones", "Correlation with clonal fate bias"); KS <- c("auc", "r")
YT <- -3.0 * SC; R$y <- rows_y(split(R$row, gi), YT); YB <- min(R$y) - 1.5 * SC
PST2 <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.3 * SC
g <- ggplot()
for (k in 1:2) {
  xm <- xmap(XP[k], XP[k] + PW, RG[[k]][1], RG[[k]][2]); s <- KS[k]
  gate(sprintf("%s: every interval inside its axis", s), all(R[[paste0(s, "_lo")]] > RG[[k]][1] & R[[paste0(s, "_hi")]] < RG[[k]][2]), TRUE)
  g <- g + annotate("segment", x = xm(0), xend = xm(0), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$grid) +
    annotate("segment", x = xm(R[[paste0(s, "_lo")]]), xend = xm(R[[paste0(s, "_hi")]]), y = R$y, yend = R$y, linewidth = lw(0.45), colour = INK) +
    annotate("point", x = xm(R[[paste0(s, "_d")]]), y = R$y, shape = 21, size = PS, fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST2) +
    axis_L(XP[k], XP[k] + PW, YB, YT, xm(TK[[k]]), tl1(TK[[k]])) +
    txt(XP[k] + PW / 2, YT + 1.0, TT[k], size = FT, vjust = 0) +
    txt(XP[k] + PW / 2, YB - 0.65 - 1.75 * SC - 0.4, "Variant − round 1", size = FT, vjust = 1)
  sep <- min(diff(xm(TK[[k]])) - (tw(tl1(TK[[k]])[-1], FT) + tw(tl1(TK[[k]])[-length(TK[[k]])], FT)) / 2)
  gate(sprintf("%s: adjacent tick labels at least 1 mm apart", s), sep >= 1.0, TRUE)
  gate(sprintf("%s: column title fits its plot", s), tw(TT[k], FT) <= PW, TRUE)
}
g <- g + txt(RN, R$y, R$row, size = FM, hjust = 1)
gate("last tick label inside the canvas", XP[2] + PW + tw("0.2", FT) / 2 <= W - 0.2, TRUE)
Y0 <- YB - 0.65 - 1.75 * SC - 0.4 - 1.75 * SC - 0.3
write.csv(R[, c("row", "sr", "auc_d", "auc_lo", "auc_hi", "r_d", "r_lo", "r_hi")], file.path(dirname(OUTD), paste0(NAME, "_values.csv")), row.names = FALSE)
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
