# Labels-only panel for the row name of Extended Data Fig. 7d: one label, right-aligned on the panel's row-name edge and on the old label's baseline (geometry read from the page by edN/page_ed7_rowname_v1.py).
#
# Part of the figure replay; see figures/README.md.
a <- commandArgs(trailingOnly = TRUE)
stopifnot(length(a) == 3)
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
G <- jsonlite::fromJSON(a[1], simplifyVector = FALSE)
stopifnot(FT == 6)
g <- ggplot()
for (L in G$labels) {
  gate(sprintf("label '%s': size (pt)", L$text), L$size, 6.0)
  gate(sprintf("label '%s': text", L$text), L$text, "Count VAE encoder")
  for (p in L$parts) g <- g + txt(p$x, -L$y, p$text, size = L$size, colour = L$colour, hjust = 0, vjust = 0, fontface = p$face)
}
gate("labels", length(G$labels), 1)
save_panel(g, a[2], a[3], 0, G$W, -G$H, 0)
write_gates(a[2], a[3])
