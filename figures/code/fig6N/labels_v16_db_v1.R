# Labels-only panel for Fig. 6: the clone counts of panel d and the correlation on panel b's key line, placed in page coordinates.
#
# Part of the figure replay; see figures/README.md.
a <- commandArgs(trailingOnly = TRUE)
stopifnot(length(a) == 3)
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
G <- jsonlite::fromJSON(a[1], simplifyVector = FALSE)
stopifnot(FT == 6, abs(FK - 6.2) < 1e-9)
g <- ggplot()
for (L in G$labels) {
  gate(sprintf("label '%s': size (pt)", L$text), L$size, if (L$kind == "n") 5.0 else FK)
  for (p in L$parts) g <- g + txt(p$x, -L$y, p$text, size = L$size, colour = L$colour, hjust = 0, vjust = 0, fontface = p$face)
}
gate("labels", length(G$labels), 5)
save_panel(g, a[2], a[3], 0, G$W, -G$H, 0)
write_gates(a[2], a[3])
