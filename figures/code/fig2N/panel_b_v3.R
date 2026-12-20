# Step of the figure replay (figures/README.md).
# Fig. 2: draws panel b.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
stopifnot(FT == 6)
OUTD <- Sys.getenv("B_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig2N/panels")); NAME <- Sys.getenv("B_NAME", "fig2N_b_v3")
dir.create(OUTD, recursive = TRUE, showWarnings = FALSE)
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = TRUE)
S <- V$suppds
DS <- c("watermelon", "notch1wt", "notch1ko", "emt", "renge", "mosta")
TITLE <- c(watermelon = "Watermelon", notch1wt = "NOTCH1 wild type", notch1ko = "NOTCH1 knockout", emt = "EMT", renge = "RENGE", mosta = "MOSTA")
MNAME <- c(pisde = "PI-SDE", prescient = "PRESCIENT", otcfm = "OT-CFM", otmfm = "OT-MFM", wfrmfm = "WFR-MFM")
OWN <- names(MNAME)                                                 # the five own-loss baselines
gate("six time courses, in values.json order", names(S$datasets), DS)
gate("suppds.keys: record rows of the two Chreode arms", unname(unlist(S$keys[c("PT-SL-s2xe+", "E-S-s2xe")])), c("pretrained", "scratch"))
gate("suppds.note: best_baseline is the lowest mean among the five own-loss baselines",
     grepl("best_baseline is the lowest three-seed mean among the five own-loss baselines", S$note, fixed = TRUE), TRUE)

# ---- values, gated against values.json (read only) --------------------------------------------------------------------------------------
P <- list()
for (k in DS) {
  d <- S$datasets[[k]]; m <- d$methods; best <- d$readings$best_baseline$energy
  gate(sprintf("%s: nothing listed under missing", k), length(d$missing), 0)
  gate(sprintf("%s: best = lowest mean of the five own-loss baselines", k), best, OWN[which.min(sapply(OWN, function(r) m[[r]]$value))])
  gate(sprintf("%s: pretrained_minus_best.energy names the same model", k), d$readings$pretrained_minus_best$energy$second, best)
  gate(sprintf("%s: pretrained_minus_best.energy = pretrained - best (1e-12)", k), m$pretrained$value - m[[best]]$value,
       d$readings$pretrained_minus_best$energy$value, 1e-12)
  rows <- c("pretrained", "scratch", best)
  for (r in rows) {
    gate(sprintf("%s %s: three seeds", k, r), length(m[[r]]$per_seed), 3)
    gate(sprintf("%s %s: mean tick = mean of the plotted seeds = methods.%s.value (1e-12)", k, r, r), mean(m[[r]]$per_seed), m[[r]]$value, 1e-12)
    gate(sprintf("%s %s: energy distance in the s2xe space", k, r), m[[r]]$space, "s2xe")
  }
  P[[k]] <- list(rows = rows, names = c("Chreode (pretrained)", "Chreode (from scratch)", MNAME[[best]]),
                 seeds = lapply(rows, function(r) m[[r]]$per_seed), means = sapply(rows, function(r) m[[r]]$value),
                 fold = m[[best]]$value / m$pretrained$value, best = best)
}
FOLD <- sapply(DS, function(k) P[[k]]$fold)
gate("printed folds (1 decimal) = 17.1, 30.4, 15.4, 5.6, 18.8, 43.7", sprintf("%.1f", FOLD), c("17.1", "30.4", "15.4", "5.6", "18.8", "43.7"))
gate("best published models", unname(sapply(DS, function(k) P[[k]]$best)), c("pisde", "prescient", "pisde", "otmfm", "otcfm", "prescient"))

# ---- geometry (mm; x right, y up, the panel hangs below y = 0) ------------------------------------------------------------------------
W <- 180
ROWN <- c("Chreode (pretrained)", "Chreode (from scratch)")
G <- matrix(DS, nrow = 2, byrow = TRUE)                              # two rows of three plots
RN_R <- 0.3 + max(tw(c(ROWN, sapply(G[, 1], function(k) P[[k]]$names[3])), FM))   # left names right-aligned at RN_R
GN <- 1.6 + max(tw(MNAME[unique(sapply(DS, function(k) P[[k]]$best))], FM)) + 2.4  # gutter before plots 2 and 3: the row-3 name
TKS <- lapply(DS, function(k) { v <- unlist(P[[k]]$seeds); pretty(c(min(0, v), max(v)), n = 3) }); names(TKS) <- DS
RM <- 0.3 + max(tw(sapply(G[, 3], function(k) format(max(TKS[[k]]), scientific = FALSE, drop0trailing = TRUE)), FT)) / 2   # v3: right margin
X0 <- RN_R + 1.6; CWD <- (W - RM - X0 - 2 * GN) / 3
XC0 <- X0 + (0:2) * (CWD + GN)
PITCH <- 2.6 * SC; PADT <- 3.2 * SC + 1.3; PADB <- 1.2 * SC; GROW <- 2.6   # row pitch, room for bracket and fold, gap between plot rows
# v2: linear axis; ticks by pretty() over [min(0, lowest seed), highest seed]; the axis runs from the first to the last tick
LIM <- lapply(TKS, range)
xs <- function(k, j, v) XC0[j] + (v - LIM[[k]][1]) / diff(LIM[[k]]) * CWD
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.35 * SC
SHAPE <- c(21, 21, 21); FILL <- c("#FFFFFF", COL$chreode, COL$baseline); RIM <- c(COL$chreode, rim62(COL$chreode), rim62(COL$baseline))
g <- ggplot()
PT <- -3.4
for (i in 1:2) {
  YTI <- PT + 1.0; ry <- PT - PADT - (0:2) * PITCH; PB <- min(ry) - PADB; YTK <- PB - 0.65; YAX <- YTK - 1.75 * SC - 0.5
  g <- g + txt(RN_R, ry[1:2], ROWN, size = FM, hjust = 1)
  for (j in 1:3) {
    k <- G[i, j]; p <- P[[k]]
    gate(sprintf("%s: every seed inside the axis", k), all(unlist(p$seeds) > LIM[[k]][1] & unlist(p$seeds) < LIM[[k]][2]), TRUE)
    for (q in 1:3) {
      v <- p$seeds[[q]]; mq <- mean(v)
      g <- g + annotate("point", x = xs(k, j, v), y = ry[q], shape = SHAPE[q], size = PS, fill = FILL[q], colour = RIM[q], stroke = PST) +
               annotate("segment", x = xs(k, j, mq), xend = xs(k, j, mq), y = ry[q] - 0.8 * SC, yend = ry[q] + 0.8 * SC, linewidth = lw(0.6), colour = INK)
    }
    # row 3 named beside its plot (the left plot's name sits in the shared name column)
    g <- g + txt(if (j == 1) RN_R else XC0[j] - 1.6, ry[3], p$names[3], size = FM, hjust = 1)
    # bracket: Chreode (pretrained) mean to the best published model's mean, fold above
    xa <- xs(k, j, p$means[1]); xb <- xs(k, j, p$means[3]); yb <- PT - 1.0 * SC - 1.3
    g <- g + annotate("segment", x = xa, xend = xb, y = yb, yend = yb, linewidth = lw(0.4), colour = INK) +
             annotate("segment", x = c(xa, xb), xend = c(xa, xb), y = yb, yend = yb - 0.6 * SC, linewidth = lw(0.4), colour = INK) +
             txt((xa + xb) / 2, yb + 0.35, sprintf("%.1f%s", p$fold, TIMES), size = FT, vjust = 0)
    gate(sprintf("%s: fold text inside the plot's width", k), (xa + xb) / 2 - tw(sprintf("%.1f%s", p$fold, TIMES), FT) / 2 > XC0[j] &
         (xa + xb) / 2 + tw(sprintf("%.1f%s", p$fold, TIMES), FT) / 2 < XC0[j] + CWD, TRUE)
    # axis: linear ticks; a thin grey line at 0 where seeds fall below 0
    tk <- TKS[[k]]
    lab <- ifelse(tk == 0, "0", paste0(ifelse(tk < 0, MINUS, ""), sapply(abs(tk), function(v) format(v, scientific = FALSE, drop0trailing = TRUE))))
    if (min(unlist(p$seeds)) < 0) g <- g + annotate("segment", x = xs(k, j, 0), xend = xs(k, j, 0), y = PB, yend = PT, linewidth = lw(0.3), colour = "#8C8C8C")
    gate(sprintf("%s: zero line drawn exactly when a seed is below 0", k), min(unlist(p$seeds)) < 0, k == "emt")
    g <- g + annotate("segment", x = XC0[j], xend = XC0[j] + CWD, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
             annotate("segment", x = XC0[j], xend = XC0[j], y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
             annotate("segment", x = xs(k, j, tk), xend = xs(k, j, tk), y = PB, yend = PB - 0.3, linewidth = lw(0.4), colour = INK) +
             txt(xs(k, j, tk), YTK, lab, size = FT, vjust = 1) +
             txt(XC0[j] + CWD / 2, YTI, TITLE[[k]], size = FT, vjust = 0)
    gate(sprintf("%s: title fits its plot", k), tw(TITLE[[k]], FT) <= CWD, TRUE)
    gate(sprintf("%s: at least three ticks, labels at least 1 mm apart", k), length(tk) >= 3 &&
         all(diff(xs(k, j, tk)) - (tw(lab[-1], FT) + tw(lab[-length(lab)], FT)) / 2 >= 1.0), TRUE)
  }
  g <- g + txt(XC0[2] + CWD / 2, YAX, "Energy distance", size = FT, vjust = 1)
  PT <- YAX - 1.75 * SC - GROW - 1.0 - 1.75 * SC                    # next row: its titles sit GROW under this row's axis title
}
gate("folds at least 1 mm under the plot titles", -1.0 * SC - 1.3 + 0.35 + 1.75 * SC <= 1.0 - 1.0, TRUE)
gate("row-3 names of plots 2 and 3 clear of the previous plot's axis end",
     all(sapply(2:3, function(j) XC0[j] - 1.6 - max(tw(sapply(G[, j], function(k) P[[k]]$names[3]), FM)) >= XC0[j - 1] + CWD + 0.8)), TRUE)
Y0 <- PT + 1.75 * SC + GROW + 1.0 - 0.3                              # bottom of the second row's axis title
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f column %.1f gutter %.1f; folds %s\n", W, -Y0, CWD, GN, paste(sprintf("%s %.2f", DS, FOLD), collapse = ", ")))
