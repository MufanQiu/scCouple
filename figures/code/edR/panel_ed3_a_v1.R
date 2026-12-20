# Step of the figure replay (figures/README.md).
# Extended Data Fig. 2: draws panel a.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edR/ed3m_common.R"))
NAME <- Sys.getenv("A_NAME", "ed3_a_v1")
CMP <- read.csv(file.path(DATA, "ed3m_comp.csv"), stringsAsFactors = FALSE)
CL <- c("prog_sox2", "prog_nkx61", "neurog3_early", "neurog3_mid", "neurog3_late", "fev_high_isl_low", "sc_beta", "sc_alpha", "sc_ec",
        "phox2a", "sst_hhex", "exo")
SRC <- c("Observed cells", "Chreode (pretrained)")
gate("168 shares (2 sources x 7 days x 12 labels)", nrow(CMP), 168L)
gate("each source and day sums to 1 (3 decimals)", unname(sprintf("%.3f", tapply(CMP$share, paste(CMP$source, CMP$day), sum))), rep("1.000", 14))
VMAX <- max(CMP$share); gate("largest share (Chreode, day 1, exo)", sprintf("%.4f", VMAX), "0.6897")
# ---- geometry ----------------------------------------------------------------------------------------------------------------------------
TW <- 4.7; TH <- as.numeric(Sys.getenv("ED3_TH", "4.25")); GM <- 2.5; HL <- 0.25
RN <- 0.3 + max(tw(CL, FM)); X0 <- RN + 1.2
xm <- function(k) X0 + (k - 1) * (7 * TW + GM)                    # left edge of matrix k
XKA <- xm(2) + 7 * TW + 1.2; WA <- XKA + KEY_W()
PT <- -3.4; YTI <- PT + 1.0
ytop <- PT - (seq_along(CL) - 1) * TH
PB <- PT - 12 * TH; YTK <- PB - 0.65; YAX <- YTK - 1.75 * SC - 0.5; Y0 <- YAX - 1.75 * SC - 0.3
g <- ggplot()
for (k in 1:2) {
  for (d in 1:7) {
    v <- sapply(CL, function(c) CMP$share[CMP$source == SRC[k] & CMP$day == d & CMP$cluster == c])
    f <- ramp_hex(v / VMAX); lab <- sprintf("%.2f", v); x <- xm(k) + (d - 1) * TW
    g <- g + annotate("rect", xmin = x + HL / 2, xmax = x + TW - HL / 2, ymin = ytop - TH + HL / 2, ymax = ytop - HL / 2, fill = f, colour = NA) +
             txt(x + TW / 2, ytop - TH / 2, lab, size = FT, colour = ifelse(lum(f) < 0.45, "#FFFFFF", INK))
  }
  gate(sprintf("%s: labels fit their tiles", SRC[k]), tw("0.00", FT) <= TW - 0.4, TRUE)
  g <- g + txt(xm(k) + 7 * TW / 2, YTI, SRC[k], size = FT, vjust = 0) +
           txt(xm(k) + ((1:7) - 0.5) * TW, YTK, as.character(1:7), size = FT, vjust = 1) +
           txt(xm(k) + 7 * TW / 2, YAX, "Day", size = FT, vjust = 1)
}
g <- g + txt(RN, ytop - TH / 2, CL, size = FM, hjust = 1)
A <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "explore/pass2/tables/A_composition.csv"), stringsAsFactors = FALSE)
for (k in 1:2) {
  rr <- if (k == 1) A[A$row == "test cells labelled by the rule", ] else A[A$row == "Chreode pretrained" & A$seed == "mean", ]
  got <- unlist(lapply(1:7, function(d) sprintf("%.2f", sapply(CL, function(c) CMP$share[CMP$source == SRC[k] & CMP$day == d & CMP$cluster == c]))))
  want <- unlist(lapply(1:7, function(d) sprintf("%.2f", unlist(rr[rr$day == d, CL]))))
  gate(sprintf("%s: all 84 printed shares = A_composition.csv", SRC[k]), got, want)
}
ka <- vkey(XKA, PT, KEY_TITLES[[1]], PURPLE, c(0, VMAX), c(0, 0.2, 0.4, 0.6), labels = c("0", "0.2", "0.4", "0.6"))
g <- g + ka$layers
gate("key inside the tiles' height", PT - ka$h >= PB - 0.01, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, WA, Y0, 0)
cat(sprintf("W %.2f H %.2f names %.1f\n", WA, -Y0, RN))
