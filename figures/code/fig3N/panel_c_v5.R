# Step of the figure replay (figures/README.md).
# Fig. 3: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
stopifnot(FT == 6)
VJ <- file.path(Sys.getenv("CW_REPO"), "values.json")
V <- jsonlite::fromJSON(VJ, simplifyVector = FALSE)
OUTD <- Sys.getenv("C_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig3N/panels"))
NAME <- Sys.getenv("C_NAME", "fig3N_c_v5")

# ---- categories, names, colours and rims as Figure 3 c v3 ---------------------------------------------
R <- data.frame(
  name  = c("Chreode (round 0)", "Chreode (round 1)", "Chreode (round 2)", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"),
  key   = c("L-e", "D1-r1", "D1-r2", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"),
  label = c("Chreode round 0", "Chreode round 1", "Chreode round 2", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"),
  score_row = c("L-e", "D1-r1-L3", "D1-r2-L3", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"),
  group = c(rep("Chreode", 3), rep("Snapshot baselines", 4)),
  fill  = c(COL$chreode_light, COL$chreode_mid, COL$chreode, rep(COL$baseline, 4)), stringsAsFactors = FALSE)
R$rim <- ifelse(R$fill %in% c(COL$chreode_mid, COL$chreode_light), COL$chreode, rim62(R$fill))   # as Figure 3 c v3
gate("7 categories", nrow(R), 7)

# ---- values (copied from panel_c_v3.R) ---------------------------------------------------------------------------------------------
T1 <- V$table1; PM <- V$permutation_per_seed$rows$day6
gate("table1: day", T1$day, "day6")
gate("table1: units in the note", grepl("230 test clones (250 sources)", T1$note, fixed = TRUE), TRUE)
gate("n shuffles per shuffle record", V$permutation_per_seed$n_permutations, 1000)
for (i in seq_len(nrow(R))) {
  k <- R$key[i]; t <- T1$rows[[k]]; p <- PM[[k]]; s <- unlist(t$pop_ed$per_seed)
  gate(sprintf("%s: table1 pop_ed.per_seed = problem_table pop_ed.per_seed", k), s, unlist(V$problem_table$rows[[k]]$pop_ed$per_seed), 0)
  gate(sprintf("%s: values.json label", k), t$label, R$label[i])
  gate(sprintf("%s: score row (table1) = score row (shuffle record)", k), c(t$score_row, p$score_row), rep(R$score_row[i], 2))
  gate(sprintf("%s: three seeds", k), length(s), 3)
  gate(sprintf("%s: seeds reproduce pop_ed mean and s.d. (n - 1) at 3 decimals", k), round(c(mean(s), sd(s)), 3),
       round(c(t$pop_ed$value, t$pop_ed$sd), 3))
  gate(sprintf("%s: table1 IG = shuffle record's actual IG", k), t$ig$value, p$pooled$ig$value, 1e-6)
  # the shuffle record holds no energy distance of the shuffled predictions: no shuffled bar in the left panel
  gate(sprintf("%s: shuffle record has no energy-distance field", k),
       any(grepl("pop_ed|energy", c(names(p), names(p$pooled)), ignore.case = TRUE)), FALSE)
  R$ed[i] <- t$pop_ed$value; R$smin[i] <- min(s); R$smax[i] <- max(s)
  R$ig[i] <- t$ig$value; R$lo[i] <- t$ig$lo; R$hi[i] <- t$ig$hi
  R$sm[i] <- p$pooled$permuted_mean$value; R$q1[i] <- p$pooled$permuted_mean$q025_q975[[1]]; R$q2[i] <- p$pooled$permuted_mean$q025_q975[[2]]
}
V2 <- jsonlite::fromJSON(VJ, simplifyVector = TRUE)
for (i in seq_len(nrow(R))) {
  k <- R$key[i]; t <- V2$table1$rows[[k]]; p <- V2$permutation_per_seed$rows$day6[[k]]; s <- t$pop_ed$per_seed
  gate(sprintf("table1.rows[\"%s\"].pop_ed.value = plotted bar (left)", k), R$ed[i], t$pop_ed$value, 0)
  gate(sprintf("table1.rows[\"%s\"].pop_ed.per_seed min, max = plotted error bar (left)", k), c(R$smin[i], R$smax[i]), range(s), 0)
  gate(sprintf("table1.rows[\"%s\"].ig (value, lo, hi) = plotted actual bar and error bar (right)", k), c(R$ig[i], R$lo[i], R$hi[i]),
       c(t$ig$value, t$ig$lo, t$ig$hi), 0)
  gate(sprintf("permutation_per_seed.rows.day6[\"%s\"].pooled.permuted_mean (value, q025_q975) = plotted shuffled bar and error bar", k),
       c(R$sm[i], R$q1[i], R$q2[i]), c(p$pooled$permuted_mean$value, p$pooled$permuted_mean$q025_q975), 0)
}
o <- match(c("D1-r2", "D1-r1", "L-e", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"), R$key)
gate("expected: energy distance (3 decimals)", round(R$ed[o], 3), c(0.026, 0.025, 0.031, 0.283, 0.099, 0.039, 0.845))
gate("expected: information gain (3 decimals)", round(R$ig[o], 3), c(0.133, 0.125, -0.011, -0.017, 0.057, 0.057, -0.056))
gate("highlight: round 0's energy distance at most the best snapshot baseline's (2 decimals)",
     round(R$ed[R$key == "L-e"], 2) <= round(min(R$ed[R$group == "Snapshot baselines"]), 2), TRUE)
gate("highlight: round 0's information-gain interval contains 0", R$lo[R$key == "L-e"] < 0 && R$hi[R$key == "L-e"] > 0, TRUE)
gate("highlight: PRESCIENT's energy distance / PI-SDE's, 1 decimal", round(R$ed[R$key == "PRESCIENT"] / R$ed[R$key == "PI-SDE"], 1), 2.5)
gate("highlight: PRESCIENT's and PI-SDE's information gain equal at 3 decimals", round(R$ig[R$key == "PRESCIENT"], 3),
     round(R$ig[R$key == "PI-SDE"], 3))
gate("highlight: every shuffled range below zero", all(R$q2 < 0), TRUE)
gate("every interval contains its value", all(R$smin <= R$ed & R$ed <= R$smax & R$lo < R$ig & R$ig < R$hi & R$q1 < R$sm & R$sm < R$q2), TRUE)

# ---- geometry (mm; x right, y up, the panel hangs below y = 0) -------------------------------------------------------------------
# exemplar (Fig. 5 printed 180 mm wide over 2167 px): bar 1.1 mm, bars of a category touching, one bar width between categories,
#   about 1.3 mm from the y axis to the first bar, axis lines about 0.6 mm outside the data range, plot height about 25 mm
BW <- as.numeric(Sys.getenv("C_BW", "1.3")); PC <- 3 * BW; XM <- 0.6; YM <- 0.6; H <- 25
n <- nrow(R); PW <- 2 * XM + n * PC                                  # panel width
LP <- 2.15 * SC                                                     # line pitch
AX <- list(list(log = TRUE, min = 0.001, max = 1.0, ticks = c(0.001, 0.01, 0.1, 1), lab = c("0.001", "0.01", "0.1", "1"),
                title = "Energy distance"),
           list(log = FALSE, min = -0.3, max = 0.3, ticks = c(-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3),
                title = c("Information gain", "(nats per clonal relative)")))
AX[[2]]$lab <- ifelse(AX[[2]]$ticks == 0, "0", num(AX[[2]]$ticks, 1))
YT <- -1.2; DT <- YT - YM; DB <- DT - H; YB <- DB - YM                # spine top, data top, data bottom, x-axis line
yk <- function(k, v) { a <- AX[[k]]
  if (a$log) DB + (log10(v) - log10(a$min)) / (log10(a$max) - log10(a$min)) * H else DB + (v - a$min) / (a$max - a$min) * H }
TKL <- 0.3; TLG <- 0.65                                             # tick length, tick-label gap (Figure 3 c v3)
labw <- function(k) max(tw(AX[[k]]$lab, FT))
TH <- FT * 0.3528 * 0.75                                            # text cap height (mm), for rotated titles
P0 <- numeric(2); P0[1] <- 0                                        # x origin at panel 1's y axis; canvas x0 found below
P0[2] <- P0[1] + PW + 2.0 + length(AX[[2]]$title) * LP + TKL + 0.35 + labw(2) + 0.8
P1 <- P0 + PW
xc <- function(k) P0[k] + XM + (seq_len(n) - 0.5) * PC              # category centres
gate("left axis: every seed inside", all(R$smin > AX[[1]]$min & R$smax <= AX[[1]]$max), TRUE)
gate("right axis: every interval and shuffled range inside", all(R$lo > AX[[2]]$min & R$hi < AX[[2]]$max & R$q1 > AX[[2]]$min), TRUE)

hatch <- function(x0, x1, y0, y1, d = 0.7) {                        # "/" hatching clipped to the bar, d = spacing across the lines (mm)
  s <- d * sqrt(2); cc <- seq(ceiling((y0 - x1) / s) * s, floor((y1 - x0) / s) * s, by = s)
  xa <- pmax(x0, y0 - cc); xb <- pmin(x1, y1 - cc); ok <- xb > xa
  data.frame(x = xa[ok], y = xa[ok] + cc[ok], xend = xb[ok], yend = xb[ok] + cc[ok])
}
SW_BAR <- 0.3; SW_ERR <- 0.3; SW_AX <- 0.4; SW_ZERO <- 0.3; SW_HATCH <- 0.5   # lw() units except the hatch (absolute pt)
gate("strokes at least 0.5 pt", all(c(SW_BAR, SW_ERR, SW_AX, SW_ZERO) * LSC >= 0.5 - 1e-9) && SW_HATCH >= 0.5, TRUE)
gate("text at least 5 pt", FT >= 5, TRUE)
EDGE <- "#333333"; EDGE_H <- "#9E9E9E"; ZERO <- "#8C8C8C"
R$fill_s <- tint(R$fill, 0.5); R$hatch <- tint(R$rim, 0.35)         # shuffled: same hue lighter, hatched

g <- ggplot()
bar <- function(g, x0, x1, y0, y1, fill, edge, hcol = NULL) {
  g <- g + annotate("rect", xmin = x0, xmax = x1, ymin = pmin(y0, y1), ymax = pmax(y0, y1), fill = fill, colour = NA)
  if (!is.null(hcol)) for (j in seq_along(x0)) { h <- hatch(x0[j], x1[j], min(y0[j], y1[j]), max(y0[j], y1[j]))
    if (nrow(h)) g <- g + annotate("segment", x = h$x, y = h$y, xend = h$xend, yend = h$yend, colour = hcol[j], linewidth = lw_abs(SW_HATCH)) }
  g + annotate("rect", xmin = x0, xmax = x1, ymin = pmin(y0, y1), ymax = pmax(y0, y1), fill = NA, colour = edge, linewidth = lw(SW_BAR))
}
err <- function(g, x, lo, hi) { cw <- 0.55 * BW / 2
  g + annotate("segment", x = x, xend = x, y = lo, yend = hi, linewidth = lw(SW_ERR), colour = INK) +
      annotate("segment", x = x - cw, xend = x + cw, y = lo, yend = lo, linewidth = lw(SW_ERR), colour = INK) +
      annotate("segment", x = x - cw, xend = x + cw, y = hi, yend = hi, linewidth = lw(SW_ERR), colour = INK) }
# left: one actual bar per category, centred, from the axis floor
x <- xc(1)
g <- bar(g, x - BW / 2, x + BW / 2, rep(yk(1, AX[[1]]$min), n), yk(1, R$ed), R$fill, EDGE)
g <- err(g, x, yk(1, R$smin), yk(1, R$smax))
# right: dashed line at 0 across the panel, then actual (left) and shuffled (right) bars hanging from 0
g <- g + annotate("segment", x = P0[2], xend = P1[2], y = yk(2, 0), yend = yk(2, 0), linewidth = lw(SW_ZERO), colour = ZERO, linetype = "42")
x <- xc(2)
g <- bar(g, x - BW, x, rep(yk(2, 0), n), yk(2, R$ig), R$fill, EDGE)
g <- bar(g, x, x + BW, rep(yk(2, 0), n), yk(2, R$sm), R$fill_s, EDGE_H, R$hatch)
g <- err(g, x - BW / 2, yk(2, R$lo), yk(2, R$hi)); g <- err(g, x + BW / 2, yk(2, R$q1), yk(2, R$q2))

# axes: left and bottom lines spanning the plot, outward ticks, tick labels, rotated y titles, tilted category names
YN <- YB - TKL - 0.65                                              # top of the level names (tick-label gap as the y axes)
NML <- strsplit(sub(" (", "\n(", R$name, fixed = TRUE), "\n", fixed = TRUE); NW <- sapply(NML, function(l) max(tw(l, FT)))
NLN <- max(lengths(NML))
xmin_all <- Inf
for (k in 1:2) {
  tk <- AX[[k]]$ticks; xt <- P0[k] - TKL - 0.35
  g <- g + annotate("segment", x = P0[k], xend = P1[k], y = YB, yend = YB, linewidth = lw(SW_AX), colour = INK, lineend = "square") +
           annotate("segment", x = P0[k], xend = P0[k], y = YB, yend = YT, linewidth = lw(SW_AX), colour = INK, lineend = "square") +
           annotate("segment", x = P0[k], xend = P0[k] - TKL, y = yk(k, tk), yend = yk(k, tk), linewidth = lw(SW_AX), colour = INK) +
           txt(xt, yk(k, tk), AX[[k]]$lab, size = FT, hjust = 1, vjust = 0.5)
  xcat <- xc(k)
  g <- g + annotate("segment", x = xcat, xend = xcat, y = YB, yend = YB - TKL, linewidth = lw(SW_AX), colour = INK) +
           txt(xcat, YN, sapply(NML, `[`, 1), size = FT, hjust = 0.5, vjust = 1)
  two <- lengths(NML) == 2
  g <- g + txt(xcat[two], YN - LP, sapply(NML[two], `[`, 2), size = FT, hjust = 0.5, vjust = 1)
  xtt <- xt - labw(k) - 0.8                                          # right edge of the rotated title block
  tl <- AX[[k]]$title; m <- length(tl)
  for (j in seq_len(m)) g <- g + txt(xtt - (m - j) * LP, (DT + DB) / 2, tl[j], size = FT, angle = 90, vjust = 0)
  xmin_all <- min(xmin_all, xtt - m * LP + 0.2, min(xcat - NW / 2) - 0.6)
  gate(sprintf("panel %d: y title within the plot height", k), max(tw(tl, FT)) <= YT - YB, TRUE)
}
gate("panel 2's y title clear of panel 1's last bar (mm)", (P0[2] - TKL - 0.35 - labw(2) - 0.8 - 2 * LP) - P1[1] >= 1.0, TRUE)
NGAP <- PC - (NW[-1] + NW[-n]) / 2
cat(sprintf("smallest gap between neighbouring names %.2f mm\n", min(NGAP)))
gate("level names clear of their neighbours (at least 0.5 mm)", min(NGAP) >= 0.5, TRUE)
gate("names 6 pt", FT, 6)
YNB <- YN - (NLN - 1) * LP - 1.75 * SC - 0.6                       # lowest point of the names
# key at the bottom, centred under the block: swatch, word; swatch, word
KW <- 3.2; KH <- 1.3; KG <- 0.8; KS <- 3.0; YK <- YNB - 1.6
kw <- c(KW + KG + tw("Actual", FT), KW + KG + tw("Shuffled", FT)); kx0 <- (min(P0) + max(P1)) / 2 - (sum(kw) + KS) / 2
kx <- c(kx0, kx0 + kw[1] + KS)
g <- bar(g, kx[1], kx[1] + KW, YK - KH / 2, YK + KH / 2, COL$chreode, EDGE)
g <- bar(g, kx[2], kx[2] + KW, YK - KH / 2, YK + KH / 2, tint(COL$chreode, 0.5), EDGE_H, tint(rim62(COL$chreode), 0.35))
g <- g + txt(kx + KW + KG, YK, c("Actual", "Shuffled"), size = FT, hjust = 0, vjust = 0.5)
Y0 <- YK - KH / 2 - 0.6; X0 <- xmin_all; X1 <- P1[2] + 0.6
gate("width within the 180-mm page", X1 - X0 <= 180, TRUE)
if (Sys.getenv("C_DRY") == "1") { cat(sprintf("BW %.4f width %.4f height %.4f\n", BW, X1 - X0, -Y0)); quit(save = "no") }
dir.create(dirname(OUTD), showWarnings = FALSE, recursive = TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, X0, X1, Y0, 0)
cat(sprintf("X0 %.2f P0 %s P1 %s X1 %.2f YT %.2f YB %.2f YNB %.2f Y0 %.2f\n", X0, paste(sprintf("%.2f", P0), collapse = " "),
            paste(sprintf("%.2f", P1), collapse = " "), X1, YT, YB, YNB, Y0))
