# Step of the figure replay (figures/README.md).
# Fig. 4: draws a panel that a later step replaces on the page.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
stopifnot(FT == 6)                                                   # the enlarged page's type, as Figure 3 c v3 and Figure 4 b v1
VJ <- file.path(Sys.getenv("CW_REPO"), "values.json")
V <- jsonlite::fromJSON(VJ, simplifyVector = FALSE)
OUTD <- Sys.getenv("A_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig4N/panels"))
NAME <- Sys.getenv("A_NAME", "fig4N_a_page5")
GROW <- as.numeric(Sys.getenv("A_GROW", "1"))

# ---- rows: printed names (Figure 3 c v5 / Figure 4 b v1) and the contrast key of values.json -----------------------------------------
R <- data.frame(
  name = c("Chreode (round 0)", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "WOT (default)", "CoSpar (default)"),
  contrast = c("round2_minus_round0", "round2_minus_otcfm", "round2_minus_prescient", "round2_minus_pisde", "scdiffeq",
               "round2_minus_wot_default", "round2_minus_cospar_default"),
  group = c("Chreode", rep("Snapshot baselines", 4), rep("References", 2)), stringsAsFactors = FALSE)
gate("7 rows", nrow(R), 7)
FILL <- COL$chreode; RIM <- rim62(COL$chreode)                       # the quantity belongs to round 2 (as v5's right columns)

# ---- values (first read, simplifyVector = FALSE) ----------------------------------------------------------------------------------------
FC <- V$fate_contrasts; FC$auroc$round2_minus_cospar_default <- NULL
gate("fate_contrasts.note: Weinreb day 6", grepl("Weinreb day 6", FC$note, fixed = TRUE), TRUE)
gate("fate_contrasts.note: clone bootstrap 95 % intervals", grepl("clone bootstrap 95 % intervals", FC$note, fixed = TRUE), TRUE)
pick <- function(cn, q) if (cn == "scdiffeq") FC$scdiffeq_table1_only[[sprintf("round2_minus_scdiffeq|%s", q)]] else
  FC[[c(calibrated_ig = "calibrated_ig", auroc = "auroc")[[q]]]][[cn]]
for (v in c("ig", "iglo", "ighi", "a", "alo", "ahi")) R[[v]] <- NA_real_
for (i in seq_len(nrow(R))) {
  x <- pick(R$contrast[i], "calibrated_ig")
  if (!is.null(x)) { R$ig[i] <- x$value; R$iglo[i] <- x$ci95[[1]]; R$ighi[i] <- x$ci95[[2]]
    gate(sprintf("%s|calibrated_ig: status, space", R$contrast[i]), c(x$status, x$space), c("measured", "s2xe")) }
  x <- pick(R$contrast[i], "auroc")
  if (!is.null(x)) { R$a[i] <- x$value; R$alo[i] <- x$ci95[[1]]; R$ahi[i] <- x$ci95[[2]]
    gate(sprintf("%s|auroc: status, space", R$contrast[i]), c(x$status, x$space), c("measured", "s2xe")) }
}
gate("information gain: every row has a paired difference", sum(!is.na(R$ig)), 7)
gate("AUC: the one empty cell is CoSpar (default) (no fate_contrasts.auroc.round2_minus_cospar_default)", R$name[is.na(R$a)], "CoSpar (default)")
gate("AUC: values.json holds no round2_minus_cospar_default", is.null(FC$auroc$round2_minus_cospar_default), TRUE)
# every plotted number asserted against the key it comes from (a second, independent read of the file)
V2 <- jsonlite::fromJSON(VJ, simplifyVector = TRUE); V2$fate_contrasts$auroc$round2_minus_cospar_default <- NULL   # replay: as the first read
for (i in seq_len(nrow(R))) for (q in c("calibrated_ig", "auroc")) {
  cn <- R$contrast[i]
  x <- if (cn == "scdiffeq") V2$fate_contrasts$scdiffeq_table1_only[[sprintf("round2_minus_scdiffeq|%s", q)]] else V2$fate_contrasts[[q]][[cn]]
  key <- if (cn == "scdiffeq") sprintf("scdiffeq_table1_only[\"round2_minus_scdiffeq|%s\"]", q) else sprintf("%s.%s", q, cn)
  got <- if (q == "calibrated_ig") c(R$ig[i], R$iglo[i], R$ighi[i]) else c(R$a[i], R$alo[i], R$ahi[i])
  if (is.null(x)) gate(sprintf("fate_contrasts.%s absent = empty cell", key), all(is.na(got)), TRUE)
  else gate(sprintf("fate_contrasts.%s (value, ci95) = plotted", key), got, c(x$value, x$ci95), 0)
}
r3 <- function(v, nm) round(R[[v]][R$name == nm], 3)
gate("expected: IG round 0 +0.144 [0.082, 0.201]", c(r3("ig", "Chreode (round 0)"), r3("iglo", "Chreode (round 0)"), r3("ighi", "Chreode (round 0)")),
     c(0.144, 0.082, 0.201))
gate("expected: IG OT-CFM +0.150, scDiffEq +0.189", c(r3("ig", "OT-CFM"), r3("ig", "scDiffEq")), c(0.150, 0.189))
gate("expected: IG intervals including zero = PRESCIENT, WOT (default)", R$name[R$iglo < 0 & R$ighi > 0], c("PRESCIENT", "WOT (default)"))
SNAP <- R$group == "Snapshot baselines"
gate("expected: AUC against the four snapshot baselines +0.09 to +0.16 (2 decimals)", range(round(R$a[SNAP], 2)), c(0.09, 0.16))
gate("expected: AUC round 0 +0.140 [0.056, 0.222]", c(r3("a", "Chreode (round 0)"), r3("alo", "Chreode (round 0)"), r3("ahi", "Chreode (round 0)")),
     c(0.140, 0.056, 0.222))
gate("expected: AUC PRESCIENT +0.087 [0.001, 0.175]", c(r3("a", "PRESCIENT"), r3("alo", "PRESCIENT"), r3("ahi", "PRESCIENT")), c(0.087, 0.001, 0.175))
gate("expected: AUC PI-SDE +0.093 [0.008, 0.179]", c(r3("a", "PI-SDE"), r3("alo", "PI-SDE"), r3("ahi", "PI-SDE")), c(0.093, 0.008, 0.179))
# the highlight, read from the plotted values
gate("highlight (new chain): IG intervals above zero (round 0, OT-CFM, PI-SDE, scDiffEq, CoSpar (default))", R$name[R$iglo > 0],
     c("Chreode (round 0)", "OT-CFM", "PI-SDE", "scDiffEq", "CoSpar (default)"))
gate("highlight: AUC intervals above zero = round 0 and the four snapshot baselines", R$name[!is.na(R$alo) & R$alo > 0],
     c("Chreode (round 0)", "OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq"))
gate("every interval contains its dot", all(R$iglo < R$ig & R$ig < R$ighi) && all((R$alo < R$a & R$a < R$ahi)[!is.na(R$a)]), TRUE)

# ---- geometry (mm; x right, y up, the panel hangs below y = 0), Figure 3 c v3's scheme ------------------------------------------------
RN_R <- 0.3 + max(tw(c(R$name, "Snapshot baselines", "References"), FM))  # row names right-aligned here
CG <- 4.3                                                           # gap between columns (Figure 4 b v1, Figure 3 c v3)
MPN <- as.numeric(Sys.getenv("A_MPN", NA))   # millimetres per unit: Figure 3 c v3's millimetres per nat; replay: without A_MPN, solved below from A_WT and the measured row names
AX <- list(list(min = -0.10, max = 0.28, ticks = c(-0.1, 0, 0.1, 0.2)),    # information gain difference (nats per clonal relative)
           list(min = -0.12, max = 0.26, ticks = c(-0.1, 0, 0.1, 0.2)))    # AUC difference
if (is.na(MPN)) MPN <- if (nzchar(Sys.getenv("A_WT"))) floor(1e4 * (as.numeric(Sys.getenv("A_WT")) - (RN_R + 1.4) - CG - 1.4) / sum(sapply(AX, function(a) a$max - a$min))) / 1e4 else 70   # replay: W = P0[1] + both axes + CG + 1.4 = RN_R + 1.4 + MPN x (the axes' ranges) + CG + 1.4, so the largest MPN on a 0.0001 grid whose W is at most A_WT
for (k in 1:2) { AX[[k]]$w <- (AX[[k]]$max - AX[[k]]$min) * MPN; AX[[k]]$lab <- ifelse(AX[[k]]$ticks == 0, "0", num(AX[[k]]$ticks, 1)) }
P0 <- numeric(2); P0[1] <- RN_R + 1.4; P0[2] <- P0[1] + AX[[1]]$w + CG
P1 <- P0 + sapply(AX, `[[`, "w")
xk <- function(k, v) P0[k] + (v - AX[[k]]$min) / (AX[[k]]$max - AX[[k]]$min) * AX[[k]]$w
W <- P1[2] + 1.4
LP <- 2.15 * SC                                                     # line pitch of the two-level head (Figure 3 c v3)
PITCH <- 2.6 * SC * GROW; GGAP <- 1.6 * SC * GROW; PAD <- 1.5 * SC * GROW                # row pitch, block gap, row padding (Figure 4 b v1, Figure 3 c v3)
YT <- -3.0 * SC - LP                                                 # plot top as Figure 3 c v3
gi <- match(R$group, unique(R$group))
INK_UP <- 0.83; INK_DN <- 0.83; INK_DESC <- 0.40; CLR <- 0.8           # page4: ink above / below a row's y, extra for descenders, clearance
desc <- function(t) ifelse(grepl("[pqgjy()]", t), INK_DESC, 0)
GL <- data.frame(text = c("Snapshot baselines", "References"), above = c("Chreode (round 0)", "scDiffEq"), below = c("OT-CFM", "WOT (default)"))
need <- INK_DN + desc(GL$above) + CLR + INK_UP + INK_DN + desc(GL$text) + CLR + INK_UP     # row-to-row distance each label needs
EXTRA <- pmax(0, need - (PITCH + GGAP))                                # enlarge a gap only as much as its label needs
R$y <- YT - PAD - (seq_len(nrow(R)) - 1) * PITCH - (gi - 1) * GGAP - c(0, cumsum(EXTRA))[gi]
ya <- R$y[match(GL$above, R$name)]; yb <- R$y[match(GL$below, R$name)]
GL$y <- ((ya - INK_DN - desc(GL$above)) + (yb + INK_UP)) / 2 + desc(GL$text) / 2 + (INK_UP - INK_DN) / 2   # label ink centred in the gap
GL$clr_up <- (ya - INK_DN - desc(GL$above)) - (GL$y + INK_UP); GL$clr_dn <- (GL$y - INK_DN - desc(GL$text)) - (yb + INK_UP)
cat(sprintf("label %s: needs %.3f mm, has %.3f, extra %.3f, clearance above %.3f below %.3f\n", GL$text, need, PITCH + GGAP, EXTRA, GL$clr_up, GL$clr_dn))
gate("group labels clear of the rows above and below by at least 0.8 mm (ink metrics)", all(c(GL$clr_up, GL$clr_dn) >= CLR - 1e-9), TRUE)
gate("group labels: blocks as specified", c(R$name[R$group == "Snapshot baselines"], "|", R$name[R$group == "References"]),
     c("OT-CFM", "PRESCIENT", "PI-SDE", "scDiffEq", "|", "WOT (default)", "CoSpar (default)"))
YB <- min(R$y) - PAD
gate("row pitch, block gap and padding = Figure 3 c v3's x A_GROW (mm)", round(c(PITCH, GGAP, PAD), 3), round(c(3.12, 1.92, 1.8) * GROW, 3))
gate("plot top as Figure 3 c v3 (mm)", round(YT, 3), round(-3.0 * SC - 2.15 * SC, 3))
gate("IG column: every interval inside the axis", all(R$iglo > AX[[1]]$min & R$ighi < AX[[1]]$max), TRUE)
gate("AUC column: every interval inside the axis", all((R$alo > AX[[2]]$min & R$ahi < AX[[2]]$max)[!is.na(R$a)]), TRUE)
gate("room beyond the data on every axis end at least 0.01 and at most 0.06", {
  m <- c(min(R$iglo) - AX[[1]]$min, AX[[1]]$max - max(R$ighi), min(R$alo, na.rm = TRUE) - AX[[2]]$min, AX[[2]]$max - max(R$ahi, na.rm = TRUE))
  all(m >= 0.01 & m <= 0.06) }, TRUE)

PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75)                          # 0.5-pt dot rims (Figure 4 b v1)
g <- ggplot()
DOT <- list(c("ig", "iglo", "ighi"), c("a", "alo", "ahi"))
for (k in 1:2) {
  # thin grey line at 0 under the marks, solid as Oh's null lines (Figure 3 c v3)
  g <- g + annotate("segment", x = xk(k, 0), xend = xk(k, 0), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$grid)
  d <- DOT[[k]]; D <- R[!is.na(R[[d[1]]]), ]                         # an empty cell stays empty
  g <- g + annotate("segment", x = xk(k, D[[d[2]]]), xend = xk(k, D[[d[3]]]), y = D$y, yend = D$y, linewidth = lw(0.45), colour = INK) +
           annotate("point", x = xk(k, D[[d[1]]]), y = D$y, shape = 21, size = 1.45 * SC, fill = FILL, colour = RIM, stroke = PST)
  # L-shaped axis, ticks 0.3 mm (Figure 4 b v1)
  tk <- AX[[k]]$ticks
  g <- g + annotate("segment", x = P0[k], xend = P1[k], y = YB, yend = YB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = P0[k], xend = P0[k], y = YB, yend = YT, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = xk(k, tk), xend = xk(k, tk), y = YB, yend = YB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(xk(k, tk), YB - 0.65, AX[[k]]$lab, size = FT, vjust = 1)
}
# heads, bottoms 1 mm above the plot top; the spanning head one line above, centred over both columns (Figure 3 c v3)
YH <- YT + 1.0; HEAD <- "Chreode (round 2) − method"
g <- g + txt((P0[1] + P1[1]) / 2, YH, "Information gain", size = FT, vjust = 0) +
         txt((P0[2] + P1[2]) / 2, YH, "AUC", size = FT, vjust = 0) +
         txt((P0[1] + P1[2]) / 2, YH + LP, HEAD, size = FT, vjust = 0)
gate("spanning head within the two columns", tw(HEAD, FT) <= P1[2] - P0[1], TRUE)
gate("subhead \"Information gain\" within its column plus the gap", tw("Information gain", FT) <= AX[[1]]$w + CG, TRUE)
lab_x <- function(k) { tk <- AX[[k]]$ticks; w <- tw(AX[[k]]$lab, FT); c(min(xk(k, tk) - w / 2), max(xk(k, tk) + w / 2)) }
gate("tick labels of columns 1 and 2 at least 3 mm apart", lab_x(2)[1] - lab_x(1)[2] >= 3.0, TRUE)
YTL <- YB - 0.65; YUNIT <- YTL - 1.6 * SC - 0.5
UNIT <- "Nats per clonal relative"
g <- g + txt((P0[1] + P1[1]) / 2, YUNIT, UNIT, size = FT, vjust = 1)
gate("axis title within the information-gain column plus the gap", tw(UNIT, FT) <= AX[[1]]$w + CG, TRUE)
g <- g + txt(RN_R, R$y, R$name, size = FM, hjust = 1)
GLX <- 0.3                                                          # page3: group labels flush with the left margin
g <- g + txt(GLX, GL$y, GL$text, size = FM, hjust = 0)
gate("group labels: same font and size as the row names, plain", FM, FT)
gate("group labels flush with the left margin (mm)", round(GLX, 3), 0.3)
gate("group labels end at least 1 mm left of the information-gain axis", max(GLX + tw(GL$text, FM)) <= P0[1] - 1.0, TRUE)
gate("group labels inside the gap above their block", all(GL$y < ya & GL$y > yb), TRUE)
Y0 <- YUNIT - 1.75 * SC - 0.3
gate("canvas holds the left tick label", lab_x(1)[1] > 0.3, TRUE)   # as Figure 3 c v3 (the label sits below the row names)
gate("canvas holds the right tick label", lab_x(2)[2] < W - 0.2, TRUE)
gate("width = the page's width for the forest, A_WT (within 0.01 mm)", abs(W - as.numeric(Sys.getenv("A_WT", "NA"))) <= 0.01, TRUE)
if (Sys.getenv("A_DRY") == "1") { cat(sprintf("W %.4f H %.4f\n", W, -Y0)); quit(save = "no") }
dir.create(dirname(OUTD), showWarnings = FALSE, recursive = TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("RN_R %.2f P0 %s P1 %s W %.2f YT %.2f YB %.2f Y0 %.2f\n", RN_R, paste(sprintf("%.2f", P0), collapse = " "),
            paste(sprintf("%.2f", P1), collapse = " "), W, YT, YB, Y0))

# ---- print-scale board: this panel, Figure 3 c v3, Figure 4 b v1 and the Oh crop at 10 px per mm ----------------------------------------
if (Sys.getenv("A_BOARD") == "1") {
  RT <- Sys.getenv("CW_FIG_ROOT")
  OUTB <- file.path(RT, "review/fig4N", Sys.getenv("A_BOARD_OUT", "a_v1_side_by_side.jpg"))
  if (file.exists(OUTB)) stop(OUTB, " exists; never overwrite")
  dir.create(dirname(OUTB), showWarnings = FALSE, recursive = TRUE)
  PXMM <- 10
  tiles <- list(list(f = file.path(OUTD, sprintf("%s_w.png", NAME)), mmpx = 25.4 / 600, cap = "Fig. 4a (this panel)"),
                list(f = file.path(RT, "out/fig3N/panels/fig3N_c_v3_w.png"), mmpx = 25.4 / 600, cap = "Fig. 3c v3"),
                list(f = file.path(RT, "out/fig4N/panels/fig4N_b_v1_w.png"), mmpx = 25.4 / 600, cap = "Fig. 4b v1"),
                list(f = file.path(RT, "review/fig3N/whole_exemplars/11_oh2023_fig2ij_reference.png"), mmpx = 180 / 2158,
                     cap = "Reference: Oh et al. 2023, Nature, Fig. 2i–j"))
  for (i in seq_along(tiles)) { im <- png::readPNG(tiles[[i]]$f); tiles[[i]]$im <- im
    tiles[[i]]$wmm <- dim(im)[2] * tiles[[i]]$mmpx; tiles[[i]]$hmm <- dim(im)[1] * tiles[[i]]$mmpx
    tiles[[i]]$cap <- sprintf("%s (%.1f × %.1f mm)", tiles[[i]]$cap, tiles[[i]]$wmm, tiles[[i]]$hmm) }
  P <- 3; G <- 4; L <- 5                                             # margins, gap and caption line in mm
  WB <- max(tiles[[1]]$wmm + G + tiles[[2]]$wmm, tiles[[3]]$wmm + G + tiles[[4]]$wmm) + 2 * P
  H1 <- max(tiles[[1]]$hmm, tiles[[2]]$hmm); H2 <- max(tiles[[3]]$hmm, tiles[[4]]$hmm)
  HB <- P + L + H1 + G + L + H2 + P
  ragg::agg_jpeg(OUTB, width = WB * PXMM, height = HB * PXMM, units = "px", res = 254, quality = 90, background = "white")
  grid::grid.newpage(); vp <- grid::viewport(xscale = c(0, WB), yscale = c(0, HB)); grid::pushViewport(vp)
  put <- function(t, x, y) {                                       # x, y: the tile's top-left corner in mm from the board's top-left
    y <- HB - y
    grid::grid.text(t$cap, grid::unit(x, "native"), grid::unit(y - L * 0.6, "native"), just = c("left", "bottom"),
                    gp = grid::gpar(fontfamily = "Arial", fontsize = 8))
    grid::grid.raster(t$im, grid::unit(x, "native"), grid::unit(y - L, "native"), width = grid::unit(t$wmm, "native"),
                      height = grid::unit(t$hmm, "native"), just = c("left", "top"), interpolate = TRUE)
    grid::grid.rect(grid::unit(x, "native"), grid::unit(y - L, "native"), grid::unit(t$wmm, "native"), grid::unit(t$hmm, "native"),
                    just = c("left", "top"), gp = grid::gpar(col = "#BBBBBB", fill = NA, lwd = 0.5))
  }
  put(tiles[[1]], P, P); put(tiles[[2]], P + tiles[[1]]$wmm + G, P)
  put(tiles[[3]], P, P + L + H1 + G); put(tiles[[4]], P + tiles[[3]]$wmm + G, P + L + H1 + G)
  dev.off()
  cat(sprintf("board %s (%.0f x %.0f px)\n", OUTB, WB * PXMM, HB * PXMM))
}
