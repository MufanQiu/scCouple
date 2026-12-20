# Part of the figure replay; see figures/README.md.
# Greek letters in the Symbol font, every other character in Arial. Source after cw_common.R.
# grk() splits a label into runs of Greek (U+0370-U+03FF) and other characters, sets the Greek runs in Symbol and the rest in Arial with the label's face, and places the runs on one
# baseline, left to right, by their measured widths. The baseline is where the single Arial label sat: the graphics engine places
# vjust v at v x the height of "M" above the baseline, so the runs go at vjust = 0 on
# y - v x M height (Arial). hjust works on the runs' total width.
GREEK <- function(ch) { u <- utf8ToInt(ch); u >= 0x0370 & u <= 0x03FF }
SYMFAM <- "Symbol"
tw_f <- function(s, size = FT, face = "plain", family = FAM) {     # text width in mm in any family
  ragg::agg_png(tempfile(fileext = ".png"), width = 50, height = 50, units = "mm", res = 72); on.exit(dev.off())
  grid::pushViewport(grid::viewport(gp = grid::gpar(fontfamily = family, fontsize = size, fontface = face)))
  unname(sapply(s, function(x) grid::convertWidth(grid::stringWidth(disp(x)), "mm", valueOnly = TRUE)))
}
capM <- function(size = FT, family = FAM) {                         # height of "M" in mm (glyph box top), as the engine uses for vjust
  gi <- systemfonts::glyph_info("M", family = family, size = 1000, res = 72)
  unname(gi$bbox[[1]][4]) / 1000 * size * 25.4 / 72
}
grk_runs <- function(label) {
  ch <- strsplit(label, "")[[1]]; g <- vapply(ch, GREEK, logical(1)); r <- rle(g); e <- cumsum(r$lengths); s <- e - r$lengths + 1
  list(parts = mapply(function(a, b) paste(ch[a:b], collapse = ""), s, e), greek = r$values)
}
grk_width <- function(label, size = FT, face = "plain") {
  rn <- grk_runs(label)
  sum(mapply(function(p, gk) tw_f(p, size, if (gk) "plain" else face, if (gk) SYMFAM else FAM), rn$parts, rn$greek))
}
grk <- function(x, y, label, size = FT, hjust = 0.5, vjust = 0.5, face = "plain", colour = INK) {
  rn <- grk_runs(label)
  fam <- ifelse(rn$greek, SYMFAM, FAM); fc <- ifelse(rn$greek, "plain", face)
  wd <- mapply(tw_f, rn$parts, size, fc, fam); tot <- sum(wd)
  yb <- y - vjust * capM(size, FAM); xk <- x - hjust * tot
  out <- list()
  for (q in seq_along(rn$parts)) {
    out[[q]] <- annotate("text", x = xk, y = yb, label = rn$parts[q], size = fs(size), family = fam[q], fontface = fc[q], colour = colour,
                         hjust = 0, vjust = 0)
    xk <- xk + wd[q]
  }
  out
}
