# Step of the figure replay (figures/README.md).
# Fig. 4: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig3R/panels"); NAME <- Sys.getenv("M4A_NAME", "fig3R_m4a_v2b")
FACETS <- strsplit(Sys.getenv("M4A_FACETS", "ig,auc"), ",")[[1]]; stopifnot(all(FACETS %in% c("ig", "auc")), FACETS[1] == "ig")
DIFF <- Sys.getenv("M4A_DIFF", "short"); stopifnot(DIFF %in% c("full", "short"))

# ---- rows: values.json key, printed name, block, contrast key, dot fill ----------------------------------------------------------------
R <- data.frame(
  key   = c("D1-r2", "L-e", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "WOT", "CoSpar-SPD"),
  name  = c("Chreode (round 2)", "Chreode (round 0)", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "WOT (default)",
            "CoSpar (default)"),
  label = c("Chreode round 2", "Chreode round 0", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "WOT (default)",
            "CoSpar (default)"),
  block = c(1, 1, 2, 2, 2, 2, 3, 3),
  contrast = c(NA, "round2_minus_round0", "round2_minus_otcfm", "round2_minus_prescient", "round2_minus_pisde", "scdiffeq",
               "round2_minus_wot_default", "round2_minus_cospar_default"),
  fill  = c(COL$chreode, COL$chreode_light, rep(COL$baseline, 4), COL$wot, COL$reference),
  face  = c("bold", rep("plain", 7)), stringsAsFactors = FALSE)
GLAB <- c(NA, "Snapshot baselines", "References")                    # group names; the first block needs none
T1 <- V$table1$rows; FC <- V$fate_contrasts; ST <- FC$scdiffeq_table1_only
MET <- list(ig = list(row = "ig", con = "calibrated_ig", st = "round2_minus_scdiffeq|calibrated_ig", title = "Information gain"),
            auc = list(row = "auroc", con = "auroc", st = "round2_minus_scdiffeq|auroc", title = "AUC"))
D <- list()                                                         # per facet: value, interval, difference, its interval
for (f in FACETS) {
  m <- MET[[f]]; d <- data.frame(v = rep(NA_real_, nrow(R)), lo = NA_real_, hi = NA_real_, d = NA_real_, dlo = NA_real_, dhi = NA_real_)
  for (i in seq_len(nrow(R))) {
    if (f == "ig") gate(sprintf("%s: values.json label", R$key[i]), T1[[R$key[i]]]$label, R$label[i])
    c0 <- T1[[R$key[i]]][[m$row]]; d$v[i] <- c0$value; d$lo[i] <- c0$lo; d$hi[i] <- c0$hi
    cn <- R$contrast[i]
    if (!is.na(cn)) {
      k0 <- if (cn == "scdiffeq") ST[[m$st]] else FC[[m$con]][[cn]]
      if (!is.null(k0)) { d$d[i] <- k0$value; d$dlo[i] <- k0$ci95[[1]]; d$dhi[i] <- k0$ci95[[2]] }
    }
  }
  gate(sprintf("%s: a value and an interval for all 8 rows", f), sum(!is.na(d$v) & !is.na(d$lo) & !is.na(d$hi)), 8)
  gate(sprintf("%s: every interval contains its value", f), all(d$lo < d$v & d$v < d$hi), TRUE)
  has <- !is.na(d$d)
  gate(sprintf("%s: each paired difference equals round 2's value minus the row's", f), max(abs(d$d[has] - (d$v[1] - d$v[has]))) < 1e-9, TRUE)
  D[[f]] <- d
}
gate("ig: a difference for the 7 rows below round 2", sum(!is.na(D$ig$d)), 7)
gate("ig: round 2 0.133, round 0 -0.011, WOT (default) 0.094", round(D$ig$v[R$key %in% c("D1-r2", "L-e", "WOT")], 3), c(0.133, -0.011, 0.094))
gate("ig: round 2 minus round 0 +0.144, minus WOT (default) +0.039", round(D$ig$d[R$key %in% c("L-e", "WOT")], 3), c(0.144, 0.039))
if ("auc" %in% FACETS) {
  gate("auc: a difference for the 7 rows below round 2", sum(!is.na(D$auc$d)), 7)
  CS <- R$key == "CoSpar-SPD"
  gate("auc: round 2 minus CoSpar (default) +0.042, interval -0.044 to 0.123", round(c(D$auc$d[CS], D$auc$dlo[CS], D$auc$dhi[CS]), 3), c(0.042, -0.044, 0.123))
  gate("auc: round 2 0.773, round 0 0.633, WOT (default) 0.778", round(D$auc$v[R$key %in% c("D1-r2", "L-e", "WOT")], 3), c(0.773, 0.633, 0.778))
  gate("auc: round 2 minus round 0 +0.140, minus PRESCIENT +0.087, minus PI-SDE +0.093",
       round(D$auc$d[R$key %in% c("L-e", "PRESCIENT", "PI-SDE")], 3), c(0.140, 0.087, 0.093))
}
dtext <- function(d) {
  s <- ifelse(is.na(d$d), "", paste0(num(d$d, 3, TRUE), if (DIFF == "full") sprintf(" [%s, %s]", num(d$dlo, 3), num(d$dhi, 3)) else ""))
  star <- !is.na(d$d) & (d$dlo > 0 | d$dhi < 0)
  paste0(s, ifelse(star, "*", ""))
}
DT <- lapply(D, dtext)
gate("ig: asterisk on every row but PRESCIENT and WOT (default)", R$name[!grepl("\\*$", DT$ig)], c("Chreode (round 2)", "PRESCIENT", "WOT (default)"))
if ("auc" %in% FACETS) gate("auc: asterisk on round 0 and the four snapshot baselines, none on the two references",
                            R$name[!grepl("\\*$", DT$auc)], c("Chreode (round 2)", "WOT (default)", "CoSpar (default)"))

# ---- geometry (mm; x right, y up, the panel hangs below y = 0) ------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("M4A_W", "108")); NF <- length(FACETS)
FD <- FT - 1                                                        # the difference text, one point smaller (5 pt on the 6-pt page)
TH <- 1.75 * SC; PITCH <- as.numeric(Sys.getenv("M4A_PITCH", "2.6667")) * SC; GGAP <- 1.6 * SC; PAD <- 1.5 * SC
HEAD <- paste("Round 2", MINUS, "row")                              # header of the difference text
RN_R <- 0.3 + max(c(mapply(function(s, f) tw(s, FM, f), R$name, R$face), tw(GLAB[-1], FT, "bold")))   # row names right-aligned here
PL0 <- RN_R + 1.4; DGAP <- 0.9; FG <- 2.4; AXG <- 1.5 * 25.4 / 72      # plot to its text; text to the next plot; rule to an axis
DW <- sapply(FACETS, function(f) max(tw(DT[[f]], FD), tw(HEAD, FD)))
PWD <- (W - 0.3 - PL0 - (NF - 1) * FG - sum(DGAP + DW)) / NF
gate("each plot at least 24 mm wide", PWD >= 24, TRUE)
P0 <- numeric(NF); x <- PL0
for (k in seq_len(NF)) { P0[k] <- x; x <- x + PWD + DGAP + DW[k] + FG }
P1 <- P0 + PWD; TX <- P1 + DGAP
LIM <- list(ig = c(-0.15, 0.25), auc = c(0.5, 0.9)); TICK <- list(ig = c(-0.1, 0, 0.1, 0.2), auc = c(0.5, 0.6, 0.7, 0.8, 0.9))
xs <- function(k, v) P0[k] + (v - LIM[[FACETS[k]]][1]) / diff(LIM[[FACETS[k]]]) * PWD
for (k in seq_len(NF)) gate(sprintf("%s: every interval inside its axis", FACETS[k]),
                            all(D[[k]]$lo > LIM[[FACETS[k]]][1] & D[[k]]$hi < LIM[[FACETS[k]]][2]), TRUE)
YFT <- -0.3; PT <- YFT - TH - 1.0                                   # facet-title line (top), plot top
# slots from the top: rows; before blocks 2 and 3 a gap with the rule in its middle, then the group name's line
R$y <- NA_real_; GY <- RY <- rep(NA_real_, 3); y <- PT - PAD + PITCH
for (b in 1:3) {
  if (b > 1) { RY[b] <- y - (PITCH + GGAP) / 2; y <- y - PITCH - GGAP; GY[b] <- y }
  for (i in which(R$block == b)) { y <- y - PITCH; R$y[i] <- y }
}
YB <- min(R$y) - PAD
gate("group names fit left of the plots", max(tw(GLAB[-1], FT, "bold")) + 0.3 <= PL0 - 0.6, TRUE)
gate("the rule clears the row above and the group name by 0.6 mm", (PITCH + GGAP) / 2 - TH / 2 >= 0.6, TRUE)

PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75)                          # 0.5-pt dot rims
g <- ggplot()
# rules between the groups: across the names, the plots and the text, broken at the vertical axes
for (b in 2:3) {
  a <- c(0.3, P0 + AXG); e <- c(P0 - AXG, W - 0.3)
  g <- g + annotate("segment", x = a, xend = e, y = RY[b], yend = RY[b], linewidth = lw(0.24), colour = COL$grid)   # 0.4 pt on the page
}
for (k in seq_len(NF)) {
  f <- FACETS[k]; d <- D[[k]]
  if (f == "ig") g <- g + annotate("segment", x = xs(k, 0), xend = xs(k, 0), y = PT, yend = YB, linewidth = lw(0.3), colour = COL$grid)
  g <- g + annotate("segment", x = xs(k, d$v[1]), xend = xs(k, d$v[1]), y = PT, yend = YB, linewidth = lw(0.3), colour = rim62(COL$chreode),
                    linetype = "22")
  g <- g + annotate("segment", x = xs(k, d$lo), xend = xs(k, d$hi), y = R$y, yend = R$y, linewidth = lw(0.45), colour = INK) +
           annotate("point", x = xs(k, d$v), y = R$y, shape = 21, size = 1.45 * SC, fill = R$fill, colour = rim62(R$fill), stroke = PST)
  tl <- function(v) ifelse(v == 0, "0", num(v, 1))
  g <- g + annotate("segment", x = P0[k], xend = P1[k], y = YB, yend = YB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = P0[k], xend = P0[k], y = YB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = xs(k, TICK[[f]]), xend = xs(k, TICK[[f]]), y = YB, yend = YB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(xs(k, TICK[[f]]), YB - 0.65, tl(TICK[[f]]), size = FT, vjust = 1)
  g <- g + txt((P0[k] + P1[k]) / 2, YFT, MET[[f]]$title, size = FT, vjust = 1)
  gate(sprintf("%s: facet title fits over its plot", f), tw(MET[[f]]$title, FT) <= PWD, TRUE)
  g <- g + txt(TX[k], YFT - (TH - 1.75 * FD / 5) / 2, HEAD, size = FD, hjust = 0, vjust = 1, colour = COL$ref_line) +
           txt(TX[k], R$y, DT[[k]], size = FD, hjust = 0, colour = COL$ref_line)
  gate(sprintf("%s: difference text ends inside the canvas", f), TX[k] + DW[k] <= W - 0.3 + 1e-9, TRUE)
  gate(sprintf("%s: last tick label clears the difference text", f), xs(k, max(TICK[[f]])) + tw(tl(max(TICK[[f]])), FT) / 2 <= P1[k] + DGAP + DW[k], TRUE)
}
YUNIT <- YB - 0.65 - TH - 0.5
g <- g + txt((P0[1] + P1[1]) / 2, YUNIT, "Nats per clonal relative", size = FT, vjust = 1)
# row names (round 2 in bold) and group names (bold)
g <- g + txt(RN_R, R$y, R$name, size = FM, hjust = 1, fontface = R$face) + txt(0.3, GY[2:3], GLAB[2:3], size = FT, hjust = 0, fontface = "bold")
Y0 <- YUNIT - TH - 0.5
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("RN_R %.2f PL0 %.2f PWD %.2f DW %s PT %.2f YB %.2f Y0 %.2f\n", RN_R, PL0, PWD, paste(sprintf("%.2f", DW), collapse = " "), PT, YB, Y0))
for (k in seq_len(NF)) cat(sprintf("%-4s %-24s %s [%s, %s]   %s\n", FACETS[k], R$name, num(D[[k]]$v, 3), num(D[[k]]$lo, 3), num(D[[k]]$hi, 3), DT[[k]]), sep = "")
