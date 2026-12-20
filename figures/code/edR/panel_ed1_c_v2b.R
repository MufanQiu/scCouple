# Step of the figure replay (figures/README.md).
# Extended Data Fig. 1: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edR/panels"); NAME <- Sys.getenv("C_NAME", "ed1_c_v2b")
FR <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed1_fate.csv"), stringsAsFactors = FALSE)
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$encoder_objectives$fate
EN <- data.frame(key = c("s2xe", "s0rxe", "mkxe", "s1xe"), fill = c(COL$chreode, COL$ref_line, COL$reference, "#FFFFFF"),
                 rim = c(rim62(COL$chreode), rim62(COL$ref_line), rim62(COL$reference), COL$ref_line),
                 line = c(COL$chreode, COL$ref_line, COL$reference, COL$ref_line), shape = c(21, 22, 24, 22), psf = c(1, 1, 0.85, 1),
                 stringsAsFactors = FALSE)
SET <- unique(FR[, c("group", "key", "setting")])
gate("seven settings: three WOT, four lineage-supervised", table(SET$group)[c("wot", "probe")], c(wot = 3L, probe = 4L))
for (i in seq_len(nrow(FR))) {
  r <- FR[i, ]; s <- V[[r$group]][[r$key]]; v <- s$rows[[r$encoder]]
  gate(sprintf("%s %s %s: information gain and interval = values.json", r$group, r$key, r$encoder), c(r$ig, r$ig_lo, r$ig_hi),
       c(v$value, v$ci95[[1]], v$ci95[[2]]))
  if (r$encoder != "s2xe") { d <- s$minus_count_splitting[[r$encoder]]
    gate(sprintf("%s %s %s: minus count splitting and interval = values.json", r$group, r$key, r$encoder), as.numeric(c(r$diff, r$diff_lo, r$diff_hi)),
         c(d$value, d$ci95[[1]], d$ci95[[2]])) }
}
# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
GN <- c(wot = "WOT", probe = "Lineage-supervised (LARRY)")
W <- 180; SP <- 1.15 * SC; SG <- 1.0 * SC; HDR <- 2.5 * SC
RN_R <- 0.3 + max(max(tw(SET$setting, FM)) + 2.0, max(tw(GN, FM)))   # row names right-aligned here, indented under the group names
gate("group names fit left of the left plot", max(tw(GN, FM)) + 0.3 <= RN_R + 1.4, TRUE)
LMIN <- -0.1; LMAX <- 0.7; RMIN <- -0.2; RMAX <- 0.1; LT <- c(0, 0.2, 0.4, 0.6); RT <- c(-0.2, -0.1, 0, 0.1)
PL0 <- RN_R + 1.8; PR1 <- W - 0.6 - tw("0.1", FT) / 2; PR0 <- PR1 - 52; PL1 <- PR0 - 6.0
xl <- xmap(PL0, PL1, LMIN, LMAX); xr <- xmap(PR0, PR1, RMIN, RMAX)
gate("every interval inside its axis", all(FR$ig_lo > LMIN & FR$ig_hi < LMAX) &
     all(as.numeric(FR$diff_lo[FR$encoder != "s2xe"]) > RMIN & as.numeric(FR$diff_hi[FR$encoder != "s2xe"]) < RMAX), TRUE)
YT <- -3.0 * SC; y <- YT - 0.8; SET$yc <- NA; HY <- c(); FR$y <- NA
for (gk in c("wot", "probe")) {
  y <- y - HDR / 2; HY[gk] <- y; y <- y - HDR / 2
  for (j in which(SET$group == gk)) {
    ysub <- y - SP / 2 - (0:3) * SP; SET$yc[j] <- mean(ysub)
    for (q in 1:4) FR$y[FR$group == gk & FR$key == SET$key[j] & FR$encoder == EN$key[q]] <- ysub[q]
    y <- y - 4 * SP - SG
  }
}
YB <- y + SG - 0.6
g <- ggplot() +
  annotate("segment", x = xl(0), xend = xl(0), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$grid) +
  annotate("segment", x = xr(0), xend = xr(0), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$grid)
for (q in nrow(EN):1) {
  e <- EN[q, ]; r <- FR[FR$encoder == e$key, ]
  g <- g + annotate("segment", x = xl(r$ig_lo), xend = xl(r$ig_hi), y = r$y, yend = r$y, linewidth = lw(0.4), colour = e$line) +
           annotate("point", x = xl(r$ig), y = r$y, shape = e$shape, size = DOT() * 0.8 * e$psf, fill = e$fill, colour = e$rim, stroke = PST)
  if (e$key != "s2xe") {
    d <- as.numeric(r$diff); dl <- as.numeric(r$diff_lo); dh <- as.numeric(r$diff_hi)
    g <- g + annotate("segment", x = xr(dl), xend = xr(dh), y = r$y, yend = r$y, linewidth = lw(0.4), colour = e$line) +
             annotate("point", x = xr(d), y = r$y, shape = e$shape, size = DOT() * 0.8 * e$psf, fill = e$fill, colour = e$rim, stroke = PST)
  }
}
g <- g + axis_L(PL0, PL1, YB, YT, xl(LT), tl1(LT)) + axis_L(PR0, PR1, YB, YT, xr(RT), tl1(RT))
YU <- YB - 0.65 - 1.75 * SC - 0.5
g <- g + txt((PL0 + PL1) / 2, YU, "Nats per clonal relative", size = FT, vjust = 1) + txt((PR0 + PR1) / 2, YU, "Nats per clonal relative", size = FT, vjust = 1) +
         txt((PL0 + PL1) / 2, YT + 1.0, "Information gain", size = FT, vjust = 0) +
         txt((PR0 + PR1) / 2, YT + 1.0, "Encoder − count splitting", size = FT, vjust = 0) +
         txt(0.3, HY, GN[names(HY)], size = FM, hjust = 0) +
         txt(RN_R, SET$yc, SET$setting, size = FM, hjust = 1)
Y0 <- YU - 1.75 * SC - 0.3
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f RN_R %.1f PL0 %.1f PL1 %.1f PR0 %.1f\n", W, -Y0, RN_R, PL0, PL1, PR0))
