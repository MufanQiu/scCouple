# Step of the figure replay (figures/README.md).
# Extended Data Table 2: draws a panel.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("A_NAME", "edt2_v1d")
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
T <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edt2_newchain/table1_v1d.csv"), stringsAsFactors = FALSE, check.names = FALSE)
W <- 180
KEYS <- list(c("D1-r2", "D1-r1", "L-e"), c("OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"), "CellTempo", c("WOT", "CoSpar-SPD", "R11"))
ord <- unlist(KEYS); T <- T[match(ord, T$key), ]
gate("11 rows: Fig. 3c v7's order plus CellTempo", nrow(T), 11)
for (d in c("d6", "d4")) { tb <- if (d == "d6") V$table1$rows else V$table1_day4$rows
  for (i in seq_len(nrow(T))) { k <- T$key[i]
    gate(sprintf("%s %s information gain = values.json", d, k), round(T[[paste0(d, "_ig")]][i], 6), round(tb[[k]]$ig$value, 6))
    gate(sprintf("%s %s resolution = values.json", d, k), round(T[[paste0(d, "_resolution")]][i], 6), round(tb[[k]]$resolution$value, 6))
    u <- V$uncalibrated_ig$larry[[if (d == "d6") "day6" else "day4"]]$rows[[k]]
    gate(sprintf("%s %s uncalibrated = values.json", d, k), round(T[[paste0(d, "_unc")]][i], 6), round(u$value, 6))
    gate(sprintf("%s %s uncalibrated interval = values.json", d, k), round(c(T[[paste0(d, "_unc_lo")]][i], T[[paste0(d, "_unc_hi")]][i]), 6), round(unlist(u$ci95), 6)) } }
# split "v [lo, hi]" into the value and the bracket; "m ± s" into its two parts
sp <- function(s) { m <- regmatches(s, regexec("^(\\S+) (\\[.*\\])$", s))[[1]]; if (length(m)) m[2:3] else c(s, "") }
COLS6 <- list(list("Energy distance", "d6_ed_txt"), list("Actual", "d6_ig_txt"), list("Actual − shuffled", "d6_av_txt"), list("Uncalibrated", "d6_unc_txt"), list("AUC", "d6_auroc_txt"), list("Resolution", "d6_resolution_txt"))
COLS4 <- list(list("Energy distance", "d4_ed_txt"), list("Actual", "d4_ig_txt"), list("Actual − shuffled", "d4_av_txt"), list("Uncalibrated", "d4_unc_txt"), list("Resolution", "d4_resolution_txt"))
PITCH <- 2.6 * SC; GGAP <- 1.6 * SC; NAMEX <- 0.3; FTB <- FT
NW <- max(tw(T$name, FTB)) + 3.0                                     # name column
VW <- max(tw(c("−0.088", "1.996", "0.054 ± 0.017"), FTB))             # widest value text
BW <- max(tw(c("[−0.151, 0.006]", "[−0.088, 0.065]"), FTB))           # widest bracket
for (cn in c("ig", "av", "auroc", "resolution")) for (d in c("d6", "d4")) { v <- T[[paste0(d, "_", cn, "_txt")]]; if (is.null(v)) next; v <- v[!is.na(v) & v != ""]
  gate(sprintf("%s %s: widest bracket within BW", d, cn), max(tw(sapply(v, function(s) sp(s)[2]), FTB)) <= BW + 1e-9, TRUE) }
UBW <- max(tw(sapply(c(T$d6_unc_txt, T$d4_unc_txt), function(s) sp(s)[2]), FTB))   # the uncalibrated column's widest bracket
CW <- function(col) if (col[[1]] == "Energy distance") max(tw(c("0.054 ± 0.017", "Energy distance"), FTB)) + 3.0 else max(tw("−0.069", FTB), 0) + 1.0 + (if (col[[1]] == "Uncalibrated") UBW else BW) + 3.0
g <- ggplot(); y <- 0
block <- function(g, y, title, cols) {
  xs <- NW; xpos <- numeric(length(cols))
  for (j in seq_along(cols)) { xpos[j] <- xs; xs <- xs + CW(cols[[j]]) }
  right <- xs
  g <- g + txt(NAMEX, y - 1.1 * SC, title, size = FTB, hjust = 0, vjust = 1)
  y <- y - 2.6 * SC - 0.2
  g <- g + annotate("segment", x = 0, xend = sum(sapply(cols, CW)) + NW - 3.0, y = y, yend = y, linewidth = lw_abs(0.3), colour = INK)
  y <- y - 0.8
  ig <- which(sapply(cols, `[[`, 1) %in% c("Actual", "Actual − shuffled", "Uncalibrated"))
  g <- g + txt((xpos[min(ig)] + xpos[max(ig)] + CW(cols[[max(ig)]]) - 3.0) / 2, y, "Information gain (nats per clonal relative)", size = FTB, vjust = 1) +
           annotate("segment", x = xpos[min(ig)], xend = xpos[max(ig)] + CW(cols[[max(ig)]]) - 3.0, y = y - 2.4 * SC, yend = y - 2.4 * SC, linewidth = lw_abs(0.3), colour = INK)
  y <- y - 2.4 * SC - 0.8
  g <- g + txt(NAMEX, y, "Method", size = FTB, hjust = 0, vjust = 1)
  for (j in seq_along(cols)) g <- g + txt(xpos[j] + if (cols[[j]][[1]] == "Energy distance") 0 else tw(MINUS, FTB), y, cols[[j]][[1]], size = FTB, hjust = 0, vjust = 1)
  y <- y - 2.2 * SC
  g <- g + annotate("segment", x = 0, xend = right - 3.0, y = y, yend = y, linewidth = lw_abs(0.3), colour = INK)
  y <- y - 0.6 - PITCH / 2; first <- TRUE
  for (b in KEYS) {
    if (!first) y <- y - GGAP; first <- FALSE
    for (k in b) { i <- which(T$key == k)
      g <- g + txt(NAMEX, y, T$name[i], size = FTB, hjust = 0)
      for (j in seq_along(cols)) { s <- T[[cols[[j]][[2]]]][i]; if (is.na(s) || s == "") next
        if (cols[[j]][[1]] == "Energy distance") { g <- g + txt(xpos[j], y, s, size = FTB, hjust = 0); next }
        pr <- sp(s); xv <- xpos[j] + tw("−0.069", FTB)
        g <- g + txt(xv, y, pr[1], size = FTB, hjust = 1) + txt(xv + 1.0, y, pr[2], size = FTB, hjust = 0) }
      y <- y - PITCH } }
  y <- y + PITCH / 2 - 0.6
  g <- g + annotate("segment", x = 0, xend = right - 3.0, y = y, yend = y, linewidth = lw_abs(0.3), colour = INK)
  list(g = g, y = y, right = right - 3.0)
}
r6 <- block(g, 0, "Day 6", COLS6); g <- r6$g
r4 <- block(g, r6$y - 3.0, "Day 4", COLS4); g <- r4$g
gate("both blocks within the page width", max(r6$right, r4$right) <= W - 0.3, TRUE)
H <- -r4$y + 0.4
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, max(r6$right, r4$right) + 0.3, -H, 0)
cat(sprintf("W %.1f (day 6 block %.1f, day 4 block %.1f) H %.1f\n", max(r6$right, r4$right) + 0.3, r6$right, r4$right, H))
