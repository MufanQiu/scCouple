# Part of the figure replay; see figures/README.md.
# edN shared helpers:
#   sources ed_common.R (unchanged) and replaces only tw() so that text widths are measured on an in-memory ragg device
#   (ragg::agg_capture, same ragg font engine and metrics as cw_common.R's agg_png) instead of a temporary PNG file.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
tw <- function(s, size = FT, face = "plain") {
  ragg::agg_capture(width = 50, height = 50, units = "mm", res = 72); on.exit(dev.off())
  grid::pushViewport(grid::viewport(gp = grid::gpar(fontfamily = FAM, fontsize = size, fontface = face)))
  unname(sapply(s, function(x) grid::convertWidth(grid::stringWidth(disp(x)), "mm", valueOnly = TRUE)))
}
PG <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/pt_gain/")
VJ <- file.path(Sys.getenv("CW_REPO"), "values.json")
