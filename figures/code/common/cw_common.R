# Shared helpers of the R panel scripts: type sizes, colours, text widths, the row bands that align panels across a page, and the value gates (gate()) that stop a script when a drawn or printed value differs from values.json.
#
# Part of the figure replay; see figures/README.md.
stopifnot(l10n_info()$`UTF-8`)
suppressPackageStartupMessages({library(ggplot2)})
fs <- function(pt) pt / ggplot2::.pt                               # text size in pt -> ggplot size
LSC <- as.numeric(Sys.getenv("FIG_LS", "1.6667"))
lw <- function(pt) pt * LSC / (ggplot2::.pt * 0.75)
lw_abs <- function(pt) pt / (ggplot2::.pt * 0.75)                 # an absolute stroke in pt (no factor)
FAM <- "Arial"; INK <- "#000000"; MINUS <- "−"; TIMES <- "×"
FT <- as.numeric(Sys.getenv("FIG_FT", "5.0"))                       # NMI sizes; FIG_FT = 6 for the
SC <- FT / 5.0                                                     #   enlarged page; SC scales text offsets
FM <- FT; FK <- FT + 0.2; FH <- FT; FTTL <- min(FT + 1.0, 7.0)
RULE <- "#9E9E9E"                                                 # header rule
# palette mathys_adp_v8c
COL <- list(chreode = "#E97717", chreode_mid = "#FAC168", chreode_light = "#FCE491", wot = "#649DD4",
            baseline = "#C4C2C3", reference = "#858482", grid = "#C4C2C3", ref_line = "#555459",
            neu = "#DF3D23", mo = "#3F69AD", map_bg = "#E6E7E9",
            share = c("#3F69AD", "#8AB9D9", "#D0E9F4", "#F6F7D7", "#FCE491", "#F5A357", "#DF3D23"),
            signed = c("#2063A9", "#5E90C5", "#A0BBDC", "#D4E2F1", "#FFFFFF", "#F0D1D5", "#DD969B", "#CA5460", "#B51A25"),
            fate2 = c("#3F69AD", "#90A8CF", "#CFDAEA", "#F7F7F7", "#F7CEC8", "#EC8E7F", "#DF3D23"),
            score_grey = c("#F2F2F2", "#C9C9C9", "#8C8C8C"),
            score_grey_light = c("#F7F7F7", "#E0E0E0", "#BDBDBD"))
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/display_name.R"))   # disp(): the model's name as shown
tw <- function(s, size = FT, face = "plain") {                     # text width in mm
  ragg::agg_png(tempfile(fileext = ".png"), width = 50, height = 50, units = "mm", res = 72); on.exit(dev.off())
  grid::pushViewport(grid::viewport(gp = grid::gpar(fontfamily = FAM, fontsize = size, fontface = face)))
  unname(sapply(s, function(x) grid::convertWidth(grid::stringWidth(disp(x)), "mm", valueOnly = TRUE)))
}
txt <- function(x, y, label, size = FT, colour = INK, ...) annotate("text", x = x, y = y, label = label, size = fs(size), family = FAM,
                                                                     colour = colour, ...)
tint <- function(col, f) { v <- grDevices::col2rgb(col) / 255; grDevices::rgb(t(v * (1 - f) + f)) }   # mix with white (f = share of white)
rim62 <- function(fill) { v <- grDevices::col2rgb(fill) * 0.62; grDevices::rgb(v[1, ], v[2, ], v[3, ], maxColorValue = 255) }
# text from plain pieces on one baseline (italic letters, Unicode superscripts; no plotmath)
piece <- function(x, y, parts, faces, size = FT, hjust = 0) {
  wd <- mapply(function(p, f) tw(p, size, f), parts, faces); tot <- sum(wd)
  x <- x - hjust * tot; out <- list()
  for (q in seq_along(parts)) { out[[q]] <- txt(x, y, parts[q], size = size, hjust = 0, fontface = faces[q]); x <- x + wd[q] }
  list(layers = out, x0 = x - tot, x1 = x)
}
num <- function(v, d = 3, sign = FALSE) {                          # numbers with the Unicode minus
  s <- formatC(abs(v), format = "f", digits = d); pre <- ifelse(v < 0, MINUS, if (sign) "+" else ""); paste0(pre, s)
}
fmt_int <- function(v) formatC(v, format = "d", big.mark = ",")
# header device: a thin grey rule from x0 to x1 at yrule and one text line (dataset, count) above it, starting 3.3 mm in from x0 so the
# page letter keeps its corner
HDR_TEXT_DY <- 2.8                                                # text centre above the rule
title_header <- function(x0, x1, yrule, text, size = FH) {
  xt <- x0 + 3.3
  stopifnot(xt + tw(text, size) <= x1 + 0.3)                       # the line fits over its panel
  list(annotate("segment", x = x0, xend = x1, y = yrule, yend = yrule, linewidth = lw(0.3), colour = RULE),
       txt(xt, yrule + HDR_TEXT_DY, text, size = size, hjust = 0))
}
# vertical colour key: the title, wrapped into short lines,
# centred over a 1.6-mm bar; tick labels to the bar's right; one geometry for every key on the page so the bars line up at the page's right
# edge (each panel ends there and keeps a key column KEY_W wide). KEY_TITLES lists every key title of the page, wrapped.
KEY_TITLES <- list(c("Predicted", "fate", "probability"), "AUC", c("Correlation", "with clonal", "fate bias"), "Fate bias")
KEY_BW <- 1.6; KEY_BL <- as.numeric(Sys.getenv("FIG_KEY_BL", "14")); KEY_LP <- function() 2.15 * SC; KEY_GAP <- 1.5         # bar width and length, title line pitch, title-bar gap
key_half <- function() max(sapply(KEY_TITLES, function(l) max(tw(l, FK))) / 2, KEY_BW / 2)
KEY_W <- function() 0.3 + key_half() + max(key_half(), KEY_BW / 2 + 0.6 + tw("0.35", FK)) + 0.3
vkey <- function(xcol, ytop, lines, cols, rng, ticks, labels = NULL, bl = KEY_BL) {
  xc <- xcol + 0.3 + key_half(); xb0 <- xc - KEY_BW / 2
  yl <- ytop - (seq_along(lines) - 1) * KEY_LP()
  ybar1 <- ytop - length(lines) * KEY_LP() - KEY_GAP; ybar0 <- ybar1 - bl
  ramp <- grDevices::colorRamp(cols, space = "rgb"); kv <- seq(1, 0, length.out = 256); m <- ramp(kv)
  img <- matrix(rep(grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255), 2), ncol = 2)  # two columns: no sideways blur
  ty <- ybar0 + (ticks - rng[1]) / diff(rng) * bl; labs <- if (is.null(labels)) sprintf("%g", ticks) else labels
  layers <- list(txt(xc, yl, lines, size = FK, hjust = 0.5, vjust = 1),
                 annotation_raster(img, xmin = xb0, xmax = xb0 + KEY_BW, ymin = ybar0, ymax = ybar1, interpolate = FALSE),
                 annotate("segment", x = xb0 + KEY_BW, xend = xb0 + KEY_BW + 0.3, y = ty, yend = ty, linewidth = lw(0.4), colour = INK),
                 txt(xb0 + KEY_BW + 0.6, ty, labs, size = FK, hjust = 0))
  stopifnot(xc + max(tw(lines, FK)) / 2 <= xcol + KEY_W() + 1e-6, xb0 + KEY_BW + 0.6 + max(tw(labs, FK)) <= xcol + KEY_W() + 1e-6)
  list(layers = layers, h = ytop - ybar0, xc = xc, ybar0 = ybar0, ybar1 = ybar1)
}
# page band: panels of one page row share the title line, the plot top and bottom,
# the tick-label line and the axis-title line, measured from the panel's top edge (BAND_T plot top, BAND_PH plot height)
BAND <- function() {
  PT <- -as.numeric(Sys.getenv("BAND_T", "3.4")); PB <- PT - as.numeric(Sys.getenv("BAND_PH", "26"))
  list(PT = PT, PB = PB, YTI = PT + 1.0, YTK = PB - 0.65, YAX = PB - 0.65 - 1.75 * SC - 0.5, Y0 = PB - 0.65 - 1.75 * SC - 0.5 - 1.75 * SC - 0.3)
}
save_panel <- function(g, outd, name, x0, x1, y0, y1, weight = TRUE) {
  dir.create(outd, showWarnings = FALSE, recursive = TRUE)
  for (e in c("svg", "png")) if (file.exists(file.path(outd, sprintf("%s.%s", name, e)))) stop(name, " exists; never overwrite")
  g <- g + coord_fixed(xlim = c(x0, x1), ylim = c(y0, y1), expand = FALSE, clip = "off") + theme_void() +
    theme(plot.margin = margin(0, 0, 0, 0, "mm"))
  W <- x1 - x0; H <- y1 - y0
  for (e in c("svg", "png")) ggsave(file.path(outd, sprintf("%s.%s", name, e)), g, width = W, height = H, units = "mm", bg = "white",
    device = switch(e, svg = svglite::svglite, png = ragg::agg_png), dpi = 600)
  if (weight) {
    py <- Sys.getenv("CW_PYTHON")
    tws <- file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/text_weight.py")
    st <- system2(py, c(tws, outd, name), stdout = TRUE, stderr = TRUE); cat(st, sep = "\n")
    stopifnot(file.exists(file.path(outd, sprintf("%s_w.pdf", name))))
  }
  cat(sprintf("%s: canvas %.2f x %.2f mm\n", name, W, H))
  invisible(c(W = W, H = H))
}
# gates: every plotted number is asserted against its source; the table is written next to the panel
GATES <- new.env(); GATES$rows <- list()
gate <- function(item, got, want, tol = 1e-9) {
  ok <- if (is.numeric(want)) isTRUE(all(abs(got - want) <= tol)) else identical(as.character(got), as.character(want))
  GATES$rows[[length(GATES$rows) + 1]] <- data.frame(item = item, got = paste(format(got, digits = 8), collapse = " "),
                                                     want = paste(format(want, digits = 8), collapse = " "), pass = ok)
  if (!ok) warning("gate failed: ", item)
  invisible(ok)
}
write_gates <- function(outd, name) {
  df <- do.call(rbind, GATES$rows); utils::write.csv(df, file.path(outd, sprintf("%s_checks.csv", name)), row.names = FALSE)
  cat(sprintf("gates: %d of %d pass\n", sum(df$pass), nrow(df))); stopifnot(all(df$pass))
}
