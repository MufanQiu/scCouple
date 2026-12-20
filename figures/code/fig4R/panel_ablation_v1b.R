# Step of the figure replay (figures/README.md).
# Fig. 5: draws panel c.
# Extended Data Fig. 7: draws panel d.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig4R/panels"); NAME <- Sys.getenv("ABL_NAME", "fig4R_ablation_v1b")
ROWSET <- Sys.getenv("ABL_ROWS", "all"); stopifnot(ROWSET %in% c("main", "all"))
FACETS <- strsplit(Sys.getenv("ABL_FACETS", "ig,ed,auc,r"), ",")[[1]]; stopifnot(all(FACETS %in% c("ig", "ed", "auc", "r")))

# ---- rows: printed name, values.json ablation name, group (0 Round 1; 1 the changes of Fig. 5 c; 2 the further changes) -----------------
FINAL_LABELS <- Sys.getenv("ABL_FINAL_LABELS", "0") == "1"
ALL <- data.frame(
  row = c("Round 1", "Shuffled targets", if (FINAL_LABELS) "No self-coupling" else "Population objective", "Deterministic", "No cell-cycle regression",
          "No day 4", "Nearest-neighbour targets", if (FINAL_LABELS) "Count VAE encoder" else "Reconstruction encoder", "No rotation term", "Sinkhorn divergence"),
  src = c("Self-coupling, round 1", "permuted table", "round 0 (population)", "deterministic landscape", "projection without cycle regression",
          "no day-4 population", "nearest-cell attachment", "reconstruction encoder", "potential only (S = 0)", "Sinkhorn objective"),
  group = c(0, 1, 1, 1, 1, 2, 2, 2, 2, 2), stringsAsFactors = FALSE)
AB <- V$ablation; ABN <- sapply(AB, function(r) r$name)
gate("the ten rows are the ten ablation entries", sort(ALL$src), sort(ABN))
R <- if (ROWSET == "main") ALL[ALL$group < 2, ] else ALL
A <- lapply(R$src, function(s) AB[[match(s, ABN)]]); A1 <- A[[1]]
T1 <- V$table1$rows[["D1-r1"]]
gate("round 1 = table1 D1-r1 (information gain and its interval, AUC, energy distance)",
     c(A1$ig$value, A1$ig$ci95[[1]], A1$ig$ci95[[2]], A1$auroc$value, A1$pop_ed$value),
     c(T1$ig$value, T1$ig$lo, T1$ig$hi, T1$auroc$value, T1$pop_ed$value))
S1 <- unlist(T1$pop_ed$per_seed)
gate("round 1: three seeds, their mean and s.d. as recorded", c(length(S1), mean(S1), sd(S1)), c(3, A1$pop_ed$value, A1$pop_ed$sd))
MET <- list(ig  = list(title = "Information gain", own = "ig", dif = "delta", lim = c(-0.15, 0.25), tick = c(-0.1, 0, 0.1, 0.2), ref = 0,
                       lab = "population composition"),
            ed  = list(title = "Energy distance", own = "pop_ed", dif = "pop_ed_minus_round1", lim = c(-0.02, 0.27), tick = c(0, 0.1, 0.2), ref = NA,
                       lab = NA),
            auc = list(title = "AUC", own = "auroc", dif = "auroc_minus_round1", lim = c(0.35, 0.90), tick = seq(0.4, 0.9, 0.1), ref = 0.5,
                       lab = "chance"),
            r   = list(title = Sys.getenv("ABL_R_TITLE", "Correlation with fate bias"), own = "r_larry_all", dif = "r_larry_all_minus_round1",
                       lim = c(-0.20, 0.72), tick = c(0, 0.2, 0.4, 0.6), ref = 0, lab = NA))
D <- list()
for (f in FACETS) {
  m <- MET[[f]]; d <- data.frame(v = rep(NA_real_, nrow(R)), lo = NA_real_, hi = NA_real_, d = NA_real_, dlo = NA_real_, dhi = NA_real_)
  for (i in seq_len(nrow(R))) {
    a <- A[[i]]; o <- a[[m$own]]; k <- a[[m$dif]]
    if (is.null(o)) next                                             # the reconstruction encoder's energy distance
    d$v[i] <- o$value
    if (f == "ed") {
      s <- if (i == 1) S1 else S1 + unlist(k$per_seed)               # seed by seed: round 1's seed plus the paired difference
      gate(sprintf("ed, %s: the seeds' mean and s.d. as recorded", R$row[i]), c(mean(s), sd(s)), c(o$value, o$sd))
      d$lo[i] <- min(s); d$hi[i] <- max(s)
    } else { d$lo[i] <- o$ci95[[1]]; d$hi[i] <- o$ci95[[2]] }
    if (i > 1) {
      if (f == "ed") gate(sprintf("ed, %s: the difference's interval is the paired t interval over three seeds", R$row[i]),
                          c(k$value, k$ci95[[1]], k$ci95[[2]]),
                          mean(unlist(k$per_seed)) + c(0, -1, 1) * qt(0.975, 2) * sd(unlist(k$per_seed)) / sqrt(3), 1e-6)
      d$d[i] <- k$value; d$dlo[i] <- k$ci95[[1]]; d$dhi[i] <- k$ci95[[2]]
    }
  }
  has <- !is.na(d$v)
  gate(sprintf("%s: every interval contains its value", f), all(d$lo[has] <= d$v[has] & d$v[has] <= d$hi[has]), TRUE)
  gate(sprintf("%s: every interval inside the axis", f), all(d$lo[has] > m$lim[1] & d$hi[has] < m$lim[2]), TRUE)
  dd <- !is.na(d$d)
  gate(sprintf("%s: each paired difference equals the row's value minus round 1's", f), max(abs(d$d[dd] - (d$v[dd] - d$v[1]))) < 1e-6, TRUE)
  gate(sprintf("%s: each difference inside its interval", f), all(d$dlo[dd] <= d$d[dd] & d$d[dd] <= d$dhi[dd]), TRUE)
  D[[f]] <- d
}
gate("ig: a value for every row and a difference for every row below round 1", c(sum(!is.na(D$ig$v)), sum(!is.na(D$ig$d))), c(nrow(R), nrow(R) - 1))
gate("rows sorted by information gain inside each group", all(sapply(unique(R$group), function(gp) !is.unsorted(D$ig$v[R$group == gp]))), TRUE)
gate("printed values: round 1 information gain 0.125 [0.048, 0.205]", sprintf("%.3f", c(D$ig$v[1], D$ig$lo[1], D$ig$hi[1])), c("0.125", "0.048", "0.205"))
if ("ed" %in% FACETS) {
  gate("ed: round 1 0.025, seeds 0.019 to 0.032", sprintf("%.3f", c(D$ed$v[1], D$ed$lo[1], D$ed$hi[1])), c("0.025", "0.019", "0.032"))
  gate("ed: n/a only for the count VAE / reconstruction encoder", R$row[is.na(D$ed$v)], if (ROWSET == "all") ALL$row[ALL$src == "reconstruction encoder"] else character(0))
}
dtext <- function(d) {                                               # the difference, an asterisk when its interval excludes zero;
  star <- !is.na(d$d) & (d$dlo > 0 | d$dhi < 0)                      #   a difference that rounds to zero is printed without a sign
  s <- ifelse(is.na(d$d), "", ifelse(abs(d$d) < 5e-4, "0.000", num(d$d, 3, TRUE)))
  paste0(s, ifelse(star, "*", ""))
}
DT <- lapply(D, dtext)
gate("ig: asterisks on the four changes of Fig. 5 c and on no other row", R$row[grepl("\\*$", DT$ig)], ALL$row[ALL$group == 1])

# ---- geometry (mm; x right, y up, the panel hangs below y = 0) ------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("ABL_W", "179.8")); NF <- length(FACETS); n <- nrow(R)
B <- BAND(); FD <- FT - 1                                            # the difference text one point smaller (5 pt on the 6-pt page)
gidx <- match(R$group, unique(R$group)) - 1; NG <- max(gidx)         # gaps above each row
PITCH <- (B$PT - B$PB) / (n - 1 + 1 + 0.55 * NG); PAD <- 0.5 * PITCH; GGAP <- 0.55 * PITCH
R$y <- B$PT - PAD - (seq_len(n) - 1) * PITCH - gidx * GGAP
gate("the last row is half a pitch above the axis", min(R$y) - PAD, B$PB)
gate("row pitch holds 6-pt names (at least 2.6 mm)", PITCH >= 2.6, TRUE)
HEAD <- paste("Row", MINUS, "round 1")                               # header of the difference text
FACE <- ifelse(ALL$row == "Round 1", "bold", "plain")
RN_R <- 0.3 + max(mapply(function(s, f) tw(s, FM, f), ALL$row, FACE)); PL0 <- RN_R + 1.4   # the column of all ten names, in both row sets
DGAP <- 0.9; FG <- 2.4                                               # plot to its text; text to the next plot
DW <- sapply(FACETS, function(f) max(tw(DT[[f]], FD), tw(HEAD, FD)))
PWD <- (W - 0.3 - PL0 - (NF - 1) * FG - sum(DGAP + DW)) / NF
gate("each plot at least 19 mm wide", PWD >= 19, TRUE)
P0 <- PL0 + (seq_len(NF) - 1) * (PWD + FG) + c(0, cumsum(DGAP + DW))[seq_len(NF)]; P1 <- P0 + PWD; TX <- P1 + DGAP
xs <- function(k, v) P0[k] + (v - MET[[FACETS[k]]]$lim[1]) / diff(MET[[FACETS[k]]]$lim) * PWD
tl <- function(v) sapply(v, function(x) if (abs(x) < 1e-12) "0" else num(x, 1))
sep <- function(x, l) min(diff(x) - (tw(l[-1], FT) + tw(l[-length(l)], FT)) / 2)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.3 * SC
g <- ggplot()
for (k in seq_len(NF)) {
  f <- FACETS[k]; m <- MET[[f]]; d <- D[[f]]; has <- !is.na(d$v)
  if (!is.na(m$ref)) g <- g + annotate("segment", x = xs(k, m$ref), xend = xs(k, m$ref), y = B$PT, yend = B$PB, linewidth = lw(0.4), colour = COL$ref_line)
  g <- g + annotate("segment", x = xs(k, d$v[1]), xend = xs(k, d$v[1]), y = B$PT, yend = B$PB, linewidth = lw(0.3), colour = COL$ref_line, linetype = "22")
  g <- g + annotate("segment", x = xs(k, d$lo[has]), xend = xs(k, d$hi[has]), y = R$y[has], yend = R$y[has], linewidth = lw(0.45), colour = INK) +
           annotate("point", x = xs(k, d$v[has]), y = R$y[has], shape = 21, size = PS, fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST)
  if (any(!has)) {
    g <- g + txt(xs(k, d$v[1]) + 1.2, R$y[!has], "n/a", size = FT, hjust = 0)
    gate(sprintf("%s: n/a inside the plot", f), xs(k, d$v[1]) + 1.2 + tw("n/a", FT) <= P1[k], TRUE)
  }
  g <- g + annotate("segment", x = P0[k], xend = P1[k], y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = P0[k], xend = P0[k], y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = xs(k, m$tick), xend = xs(k, m$tick), y = B$PB, yend = B$PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(xs(k, m$tick), B$YTK, tl(m$tick), size = FT, vjust = 1) +
           txt((P0[k] + P1[k]) / 2, B$YTI, m$title, size = FT, vjust = 0) +
           txt(TX[k], B$YTI, HEAD, size = FD, hjust = 0, vjust = 0, colour = COL$ref_line) +
           txt(TX[k], R$y, DT[[f]], size = FD, hjust = 0, colour = COL$ref_line)
  gate(sprintf("%s: adjacent tick labels at least 1 mm apart", f), sep(xs(k, m$tick), tl(m$tick)) >= 1.0, TRUE)
  gate(sprintf("%s: facet title fits over its plot", f), tw(m$title, FT) <= PWD, TRUE)
  gate(sprintf("%s: difference text ends inside the canvas", f), TX[k] + DW[k] <= W - 0.3 + 1e-9, TRUE)
  gate(sprintf("%s: last tick label clears the next facet", f), xs(k, max(m$tick)) + tw(tl(max(m$tick)), FT) / 2 <= TX[k] + DW[k], TRUE)
  if (!is.na(m$lab)) {                                               # the solid line's name, centred under its tick on the axis-title line
    x0 <- xs(k, m$ref) - tw(m$lab, FT) / 2; x1 <- xs(k, m$ref) + tw(m$lab, FT) / 2
    g <- g + txt(xs(k, m$ref), B$YAX, m$lab, size = FT, vjust = 1)
    gate(sprintf("%s: the line's name inside the canvas and left of the next plot", f), c(x0 >= 0.2, x1 <= (if (k < NF) P0[k + 1] - 0.5 else W - 0.3)), c(TRUE, TRUE))
  }
}
g <- g + txt(RN_R, R$y, R$row, size = FM, hjust = 1, fontface = FACE[match(R$row, ALL$row)])
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, B$Y0, 0)
cat(sprintf("W %.2f H %.2f pitch %.3f RN_R %.3f PL0 %.3f PWD %.2f DW %s PT %.3f PB %.3f\n", W, -B$Y0, PITCH, RN_R, PL0, PWD,
            paste(sprintf("%.2f", DW), collapse = " "), B$PT, B$PB))
for (f in FACETS) cat(sprintf("%-3s %-26s %s [%s, %s]  %s\n", f, R$row, ifelse(is.na(D[[f]]$v), "n/a", num(D[[f]]$v, 3)),
                              ifelse(is.na(D[[f]]$lo), "-", num(D[[f]]$lo, 3)), ifelse(is.na(D[[f]]$hi), "-", num(D[[f]]$hi, 3)), DT[[f]]), sep = "")
