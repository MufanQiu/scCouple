# Part of the figure replay; see figures/README.md.
# Extended Data shared helpers: role colours by row name (as Figs 2-5), dot-and-interval rows with L-shaped
#   axes (Fig. 3c's form), so every Extended Data panel draws rows the same way. Sources cw_common.R.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); DOT <- function() 1.45 * SC
role_fill <- function(nm) {
  ifelse(grepl("^Chreode \\(round 2", nm), COL$chreode, ifelse(grepl("^Chreode \\(round 1", nm), COL$chreode_mid,
  ifelse(grepl("^Chreode \\(round 0", nm), COL$chreode_light, ifelse(nm == "WOT (default)", COL$wot,
  ifelse(nm %in% c("OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "TIGON", "MIOFlow", "CellTempo (zero-shot)"), COL$baseline, COL$reference)))))
}
role_rim <- function(f) ifelse(f %in% c(COL$chreode_mid, COL$chreode_light), COL$chreode, rim62(f))
# rows: data frame with y; axis from x0 to x1 (mm) for values xmin..xmax
xmap <- function(x0, x1, xmin, xmax) function(v) x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)
axis_L <- function(x0, x1, yb, yt, tx, labs) list(
  annotate("segment", x = x0, xend = x1, y = yb, yend = yb, linewidth = lw(0.4), colour = INK, lineend = "square"),
  annotate("segment", x = x0, xend = x0, y = yb, yend = yt, linewidth = lw(0.4), colour = INK, lineend = "square"),
  annotate("segment", x = tx, xend = tx, y = yb, yend = yb - 0.3, linewidth = lw(0.4), colour = INK),
  txt(tx, yb - 0.65, labs, size = FT, vjust = 1))
tl1 <- function(v, d = 1) ifelse(v == 0, "0", num(v, d))
rows_y <- function(blocks, ytop, pitch = 2.6 * SC, ggap = 1.6 * SC, pad = 1.5 * SC) {
  gi <- rep(seq_along(blocks), lengths(blocks)); n <- length(gi)
  ytop - pad - (seq_len(n) - 1) * pitch - (gi - 1) * ggap
}
