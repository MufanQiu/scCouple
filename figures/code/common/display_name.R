# Step of the figure replay (figures/README.md).
# The model's name on the page.
#
# Scripts, data tables and values.json name the model by its identifier (NAME_ID): rows are matched with it, values are looked up
# with it, random draws are seeded with tags that hold it, and gates compare it. What is drawn and measured is the display name,
# the environment variable CW_MODEL_NAME (default: NAME_PAPER, the name the paper prints; with the identifier as the display name
# nothing here changes anything).
#
#   disp(s)      a label as it is shown: the identifier in s replaced by the display name
#   annotate()   ggplot2::annotate with its label passed through disp(); defined only when a display name is set
#
# common/cw_common.R sources this file, and every text measure (grid::stringWidth in tw() and its copies) measures disp(s), so a
# panel script keeps its identifiers and needs no change: its layout is computed for the name that is shown.
NAME_ID <- "Chreode"
NAME_PAPER <- "scCouple"
NAME_SHOWN <- Sys.getenv("CW_MODEL_NAME", NAME_PAPER)
if (!nzchar(NAME_SHOWN)) NAME_SHOWN <- NAME_PAPER
disp <- function(s) if (identical(NAME_SHOWN, NAME_ID) || !is.character(s)) s else gsub(NAME_ID, NAME_SHOWN, s, fixed = TRUE)
if (!identical(NAME_SHOWN, NAME_ID)) {
  annotate <- function(geom, ...) {
    a <- list(...)
    if (!is.null(a$label)) a$label <- disp(a$label)
    do.call(ggplot2::annotate, c(list(geom), a))
  }
}
