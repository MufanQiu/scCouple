# Step of the figure replay (figures/README.md).
# Extended Data Fig. 1: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("A_NAME", "ed1_a_v1b")
DD <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR")
CU <- read.csv(file.path(DD, "ed1_curves.csv"), stringsAsFactors = FALSE, colClasses = c(depth = "character"))
CT <- read.csv(file.path(DD, "ed1_contrast.csv"), stringsAsFactors = FALSE, colClasses = c(depth = "character"))
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$encoder_objectives$depth
TGT <- c("W", "C", "M"); STUDY <- c(W = "LARRY", C = "CellTag-multi", M = "Watermelon")
THIN <- c("3000", "1000", "300", "100", "30", "10"); DEP <- c("full", THIN)
# encoders, drawing order (count splitting last, on top)
EN <- data.frame(key = c("s1xe", "mkxe", "s0rxe", "s2xe"), fill = c("#FFFFFF", COL$reference, COL$ref_line, COL$chreode),
                 rim = c(COL$ref_line, rim62(COL$reference), rim62(COL$ref_line), rim62(COL$chreode)),
                 line = c(COL$ref_line, COL$reference, COL$ref_line, COL$chreode), lt = c("22", "solid", "solid", "solid"),
                 shape = c(22, 24, 22, 21), psf = c(1, 0.85, 1, 1), dodge = c(1.5, 0.5, -0.5, -1.5), stringsAsFactors = FALSE)
for (t in TGT) for (e in EN$key) for (d in DEP) {
  r <- CU[CU$target == t & CU$encoder == e & CU$depth == d, ]; v <- V$curves[[t]][[e]]$accuracy[[d]]
  gate(sprintf("accuracy %s %s %s = values.json curves", t, e, d), r$acc, v$value)
}
for (e in EN$key[EN$key != "s2xe"]) for (d in c(DEP, "mean")) {
  r <- CT[CT$encoder == e & CT$depth == d, ]
  v <- if (d == "mean") V$contrasts_D[[paste0("s2xe - ", e)]] else V$by_depth$contrasts[[paste0("s2xe - ", e)]][[d]]
  gate(sprintf("%s minus count splitting at %s = minus values.json, interval swapped", e, d), c(r$diff, r$diff_lo, r$diff_hi),
       c(-v$value, -v$ci95[[2]], -v$ci95[[1]]))
}
# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
B <- BAND(); W <- 180
YLIM <- c(0.3, 1.0); YTK <- c(0.4, 0.6, 0.8, 1.0); DLIM <- c(-0.09, 0.012); DTK <- c(-0.08, -0.06, -0.04, -0.02, 0)
YTW <- 1.9 * SC; GP <- 2.6; PS <- 1.15 * SC; PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75)
wtk <- max(tw(sprintf("%.1f", YTK), FT)) + 0.65 + 0.3; wdk <- max(tw(num(DTK, 2), FT)) + 0.65 + 0.3
XR1 <- W - 0.6; RW <- 50                                              # contrast plot: right edge and width
XR0 <- XR1 - RW; XL0 <- 0.3 + YTW + 0.3 + wtk
PW <- (XR0 - wdk - 1.5 - XL0 - 2 * GP) / 3                          # small plots
XP0 <- XL0 + (0:2) * (PW + GP); names(XP0) <- TGT
# x mapping: thinned depths on a log axis over [0, BRK) of the plot, Full after the break (Mean too in the contrast plot)
LD <- log10(c(10, 3000))
xdep <- function(x0, pw, d, f1, ffull) ifelse(d == "full", x0 + ffull * pw,
  x0 + 0.06 * pw + (log10(suppressWarnings(as.numeric(d))) - LD[1]) / diff(LD) * (f1 - 0.10) * pw)
SM <- list(f1 = 0.80, full = 0.91, brk = 0.845)                      # small plots
CM <- list(f1 = 0.70, full = 0.80, mean = 0.93, brk = c(0.745, 0.865)) # contrast plot
ys <- function(v) B$PB + (v - YLIM[1]) / diff(YLIM) * (B$PT - B$PB)
yd <- function(v) B$PB + (v - DLIM[1]) / diff(DLIM) * (B$PT - B$PB)
gate("every accuracy inside the axis", all(CU$acc > YLIM[1] & CU$acc < YLIM[2]), TRUE)
gate("every contrast interval inside the axis", all(CT$diff_lo > DLIM[1] & CT$diff_hi < DLIM[2]), TRUE)
# x axis with breaks; minor ticks at 2-9 x 10^k are not drawn
xaxis <- function(x0, pw, brks) {
  cuts <- sort(c(x0, x0 + brks * pw - 0.45, x0 + brks * pw + 0.45, x0 + pw)); segs <- matrix(cuts, ncol = 2, byrow = TRUE)
  out <- list(annotate("segment", x = segs[, 1], xend = segs[, 2], y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "butt"))
  for (b in brks) { xb <- x0 + b * pw
    out[[length(out) + 1]] <- annotate("segment", x = xb + c(-0.75, 0.15), xend = xb + c(-0.15, 0.75), y = B$PB - 0.55, yend = B$PB + 0.55,
                                       linewidth = lw(0.3), colour = INK) }
  out
}
yaxis <- function(x0, tk, ymap, labs) list(
  annotate("segment", x = x0, xend = x0, y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square"),
  annotate("segment", x = x0, xend = x0 - 0.3, y = ymap(tk), yend = ymap(tk), linewidth = lw(0.4), colour = INK),
  if (!is.null(labs)) txt(x0 - 0.65, ymap(tk), labs, size = FT, hjust = 1))
XTK <- c(10, 100, 1000); XTL <- c("10", "100", "1,000")
g <- ggplot()
for (t in TGT) {
  x0 <- XP0[[t]]
  for (i in seq_len(nrow(EN))) {
    e <- EN[i, ]; r <- CU[CU$target == t & CU$encoder == e$key, ]; r <- r[match(DEP, r$depth), ]; th <- r[r$depth != "full", ]
    g <- g + annotate("path", x = xdep(x0, PW, th$depth, SM$f1, SM$full), y = ys(th$acc), linewidth = lw(0.4), colour = e$line, linetype = e$lt) +
             annotate("point", x = xdep(x0, PW, r$depth, SM$f1, SM$full) + ifelse(r$depth == "full", e$dodge * 0.55, 0), y = ys(r$acc),
                      shape = e$shape, size = PS * e$psf, fill = e$fill, colour = e$rim, stroke = PST)
  }
  g <- g + xaxis(x0, PW, SM$brk) + yaxis(x0, YTK, ys, if (t == "W") sprintf("%.1f", YTK) else NULL) +
           annotate("segment", x = xdep(x0, PW, XTK, SM$f1, SM$full), xend = xdep(x0, PW, XTK, SM$f1, SM$full), y = B$PB, yend = B$PB - 0.3,
                    linewidth = lw(0.4), colour = INK) +
           annotate("segment", x = x0 + SM$full * PW, xend = x0 + SM$full * PW, y = B$PB, yend = B$PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(xdep(x0, PW, XTK, SM$f1, SM$full), B$YTK, XTL, size = FT, vjust = 1) + txt(x0 + SM$full * PW, B$YTK, "Full", size = FT, vjust = 1) +
           txt(x0 + PW / 2, B$YTI, STUDY[[t]], size = FT, vjust = 0)
}
g <- g + txt((XP0[["W"]] + XP0[["M"]] + PW) / 2, B$YAX, "Molecules per cell", size = FT, vjust = 1) +
         annotate("text", x = 0.3 + YTW / 2, y = (B$PT + B$PB) / 2, label = "Annotation accuracy", angle = 90, size = fs(FT), family = FAM, vjust = 0.5)
# contrast plot
g <- g + annotate("segment", x = XR0, xend = XR1, y = yd(0), yend = yd(0), linewidth = lw(0.3), colour = COL$grid)
xc <- function(d) ifelse(d == "mean", XR0 + CM$mean * RW, xdep(XR0, RW, d, CM$f1, CM$full))
for (i in seq_len(nrow(EN))) {
  e <- EN[i, ]; if (e$key == "s2xe") next
  r <- CT[CT$encoder == e$key, ]; r <- r[match(c(DEP, "mean"), r$depth), ]; th <- r[r$depth %in% THIN, ]
  xx <- xc(r$depth) + e$dodge * 0.6
  g <- g + annotate("path", x = xc(th$depth) + e$dodge * 0.6, y = yd(th$diff), linewidth = lw(0.4), colour = e$line, linetype = e$lt) +
           annotate("segment", x = xx, xend = xx, y = yd(r$diff_lo), yend = yd(r$diff_hi), linewidth = lw(0.4), colour = e$line) +
           annotate("point", x = xx, y = yd(r$diff), shape = e$shape, size = PS * e$psf, fill = e$fill, colour = e$rim, stroke = PST)
}
g <- g + xaxis(XR0, RW, CM$brk) + yaxis(XR0, DTK, yd, ifelse(DTK == 0, "0", num(DTK, 2))) +
         annotate("segment", x = c(xc(XTK), xc(c("full", "mean"))), xend = c(xc(XTK), xc(c("full", "mean"))), y = B$PB, yend = B$PB - 0.3,
                  linewidth = lw(0.4), colour = INK) +
         txt(c(xc(XTK), xc(c("full", "mean"))), B$YTK, c(XTL, "Full", "Mean"), size = FT, vjust = 1) +
         txt(XR0 + CM$f1 * RW / 2, B$YAX, "Molecules per cell", size = FT, vjust = 1)
RT <- "Encoder − count splitting, mean over studies"
g <- g + txt(XR0 + RW / 2, B$YTI, RT, size = FT, vjust = 0)
gate("contrast title fits over its plot", tw(RT, FT) <= RW + wdk, TRUE)
gate("tick labels of neighbouring decades at least 1 mm apart", min(diff(xdep(0, PW, XTK, SM$f1, SM$full))) - max(tw(XTL, FT)) >= 1.0, TRUE)
gate("1,000 and Full labels apart", (SM$full * PW - xdep(0, PW, 1000, SM$f1, SM$full)) - (tw("1,000", FT) + tw("Full", FT)) / 2 >= 1.0, TRUE)
gate("Full and Mean labels apart", (CM$mean - CM$full) * RW - (tw("Full", FT) + tw("Mean", FT)) / 2 >= 1.0, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, B$Y0, 0)
cat(sprintf("W %.1f H %.1f small plot %.1f contrast %.1f XL0 %.2f XR0 %.2f\n", W, -B$Y0, PW, RW, XL0, XR0))
