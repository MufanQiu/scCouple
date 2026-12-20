# Step of the figure replay (figures/README.md).
# Extended Data Fig. 7: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("A_NAME", "ed8_a_nc1")
D <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain/ed8_a.csv"), stringsAsFactors = FALSE)
gate("17 rows per day", c(sum(D$day == "day6"), sum(D$day == "day4")), c(17L, 17L))
gate("printed: day 6 base 0.145, h x 2 0.111", round(c(D$value[D$day == "day6" & D$group == "Base"], D$value[D$day == "day6" & D$group == "Bandwidth" & D$label == "× 2"]), 3), c(0.145, 0.111))
G <- unique(D$group[D$day == "day6"])
# line list: a group header line (except Base, whose single row carries the header), then its rows
L <- do.call(rbind, lapply(G, function(gp) { r <- D[D$day == "day6" & D$group == gp, ]
  if (gp == "Base") data.frame(kind = "row", group = gp, label = "Base (round 1)", key = r$label) else
  rbind(data.frame(kind = "head", group = gp, label = gp, key = NA), data.frame(kind = "row", group = gp, label = r$label, key = r$label)) }))
PITCH <- 2.2 * SC; YT <- -3.0 * SC - 1.0; L$y <- YT - 1.2 * SC - (seq_len(nrow(L)) - 1) * PITCH; YB <- min(L$y) - 1.4 * SC
W <- 180; RN <- 0.3 + max(tw(L$label, FM)) + 0.8; GC <- 3.4; GD <- 6.0
PW <- (W - 0.6 - RN - 2 * GC - GD) / 4
XP <- c(RN, RN + PW + GC, RN + 2 * PW + GC + GD, RN + 3 * PW + 2 * GC + GD)
LIM_IG <- c(-0.05, 0.35); LIM_D <- c(-0.12, 0.08)
DD <- D[!is.na(D$value), ]
gate("every interval inside its axis", all(DD$lo > LIM_IG[1] & DD$hi < LIM_IG[2]) & all(DD$diff_lo[!is.na(DD$diff)] > LIM_D[1] & DD$diff_hi[!is.na(DD$diff)] < LIM_D[2]), TRUE)
IGT <- if (tw("Information gain of the targets", FT) <= PW - 1.0) "Information gain of the targets" else "Targets' information gain"
g <- ggplot()
yof <- function(gp, lab) L$y[L$kind == "row" & L$group == gp & L$key == lab]
for (k in 1:4) {
  day <- if (k <= 2) "day6" else "day4"; isd <- k %in% c(2, 4); lim <- if (isd) LIM_D else LIM_IG
  xm <- xmap(XP[k], XP[k] + PW, lim[1], lim[2]); R <- D[D$day == day, ]; R$y <- mapply(yof, R$group, R$label)
  v <- if (isd) R$diff else R$value; lo <- if (isd) R$diff_lo else R$lo; hi <- if (isd) R$diff_hi else R$hi
  f <- ifelse(R$round == 2, COL$chreode, COL$chreode_mid)
  ref <- if (isd) 0 else R$value[R$group == "Base"]
  g <- g + annotate("segment", x = xm(ref), xend = xm(ref), y = YT, yend = YB, linewidth = lw(0.3), colour = if (isd) COL$baseline else COL$ref_line, linetype = if (isd) "solid" else "22")
  ok <- !is.na(v)
  g <- g + annotate("segment", x = xm(lo[ok]), xend = xm(hi[ok]), y = R$y[ok], yend = R$y[ok], linewidth = lw(0.35), colour = INK) +
    annotate("point", x = xm(v[ok]), y = R$y[ok], shape = 21, size = DOT(), fill = f[ok], colour = COL$chreode, stroke = PST)
  if (!isd) { nc <- R$y[is.na(R$value)]; g <- g + txt(xm(lim[1]) + 0.6, nc, "Not computable", size = FT, hjust = 0) }
  tk <- if (isd) c(-0.1, -0.05, 0, 0.05) else c(0, 0.1, 0.2, 0.3)
  g <- g + axis_L(XP[k], XP[k] + PW, YB, YT, xm(tk), tl1(tk, 2)) +
    txt(XP[k] + PW / 2, YB - 0.65 - 1.75 * SC - 0.4, if (isd) "Difference from base" else IGT, size = FT, vjust = 1)
}
g <- g + txt((XP[1] + XP[2] + PW) / 2, YT + 1.0, "Day 6", size = FT, vjust = 0) + txt((XP[3] + XP[4] + PW) / 2, YT + 1.0, "Day 4", size = FT, vjust = 0)
g <- g + txt(0.3, L$y[L$kind == "head" | L$group == "Base"], L$label[L$kind == "head" | L$group == "Base"], size = FM, hjust = 0) +
  txt(RN - 0.8, L$y[L$kind == "row" & L$group != "Base"], L$label[L$kind == "row" & L$group != "Base"], size = FM, hjust = 1)
Y0 <- YB - 0.65 - 1.75 * SC - 0.4 - 1.75 * SC - 0.3
write_gates(dirname(OUTD), NAME); save_panel(g, OUTD, NAME, 0, W, Y0, 0); cat(sprintf("W %.1f H %.1f\n", W, -Y0))
