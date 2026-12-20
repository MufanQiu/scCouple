# Step of the figure replay (figures/README.md).
# Fig. 6: draws a panel that a later step replaces on the page.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/greek_runs.R"))
OUTD <- Sys.getenv("C_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig6N/panels")); NAME <- Sys.getenv("C_NAME", "fig6N_c_v3")
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig6N_newchain")
G <- read.csv(file.path(D, "b.csv"), stringsAsFactors = FALSE); RK <- read.csv(file.path(D, "b_rank.csv"), stringsAsFactors = FALSE)
gate("eight genes in order", G$gene, c("Gfi1", "Mpo", "Cebpe", "Prss57", "Igfbp4", "Elane", "Cd63", "Muc13"))
gate("truth ranks", G$rank_truth, c(1, 4, 10, 59, 117, 12, 16, 6))
gate("printed rank correlation", sprintf("%.2f", RK$value[RK$row == "round2"]), "0.72")
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)
VR <- sapply(c(round2 = "D1-r2", round0 = "L-e", wot = "WOT"), function(k) V$genes$rows[[k]]$ranking_corr_with_truth$value)
gate("b_rank.csv = values.json genes.rows[D1-r2, L-e, WOT].ranking_corr_with_truth", RK$value[match(names(VR), RK$row)], unname(VR))
REF <- c(sprintf("Chreode (round 0): %.2f;", VR[["round0"]]), sprintf("WOT (default): %.2f", VR[["wot"]]))   # v2: two lines
gate("printed reference rank correlations (values.json genes.rows[L-e, WOT])", paste(REF, collapse = " "), "Chreode (round 0): 0.46; WOT (default): 0.47")

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("B_W", "58")); LIM <- c(0, 0.5); TK <- c(0, 0.1, 0.2, 0.3, 0.4, 0.5)
PT <- -as.numeric(Sys.getenv("ROW_T", "5.4")); PH <- as.numeric(Sys.getenv("ROW_PH", "30")); PB <- PT - PH; YTI <- PT + 1.0; LPH <- 2.2 * SC                     # LPH: header line pitch (Figure 3 b's value rows)
YTK <- PB - 0.65; YAX <- YTK - 1.75 * SC - 0.5; Y0 <- YAX - 1.75 * SC - 0.3
GN_R <- 0.3 + max(tw(G$gene, FM, "italic")); X0 <- GN_R + 1.2
RW <- max(tw(c("Rank", as.character(G$rank_truth)), FT)); X1 <- W - 0.3 - RW - 1.4
xs <- function(v) X0 + (v - LIM[1]) / diff(LIM) * (X1 - X0)
PAD <- 1.2 * SC; PADT <- PAD + 2.4; PITCH <- (PH - PAD - PADT) / nrow(G); BH <- min(1.9 * SC, PITCH * 0.6)
G$y <- PT - PADT - (seq_len(nrow(G)) - 0.5) * PITCH
gate("row pitch near Figure 4c's (2.9-3.6 mm)", PITCH >= 2.9 & PITCH <= 3.6, TRUE)
gate("every rho inside the axis", all(c(G$rho, G$rho_truth) > LIM[1] & c(G$rho, G$rho_truth) < LIM[2]), TRUE)
g <- ggplot() + annotate("rect", xmin = xs(0), xmax = xs(G$rho), ymin = G$y - BH / 2, ymax = G$y + BH / 2, fill = tint(COL$chreode, 0.55), colour = NA) +
  annotate("segment", x = xs(G$rho_truth), xend = xs(G$rho_truth), y = G$y - BH / 2 - 0.35, yend = G$y + BH / 2 + 0.35, linewidth = lw(0.6), colour = INK) +
  txt(GN_R, G$y, G$gene, size = FM, hjust = 1, fontface = "italic") +
  txt(W - 0.3, G$y, as.character(G$rank_truth), size = FT, hjust = 1) + txt(W - 0.3, YTI, "Rank", size = FT, hjust = 1, vjust = 0) +
  txt(X0, YTI + 2 * LPH, sprintf("Rank correlation, 6,452 genes: %.2f", RK$value[RK$row == "round2"]), size = FT, hjust = 0, vjust = 0) +
  txt(X0, YTI + LPH, REF[1], size = FT, hjust = 0, vjust = 0) + txt(X0, YTI, REF[2], size = FT, hjust = 0, vjust = 0)
gate("title line: rank correlation clear of the Rank header", X0 + tw("Rank correlation, 6,452 genes: 0.72", FT) < W - 0.3 - tw("Rank", FT) - 1.0, TRUE)
gate("one-line reference too long beside the Rank header (why v2 breaks it)", X0 + tw(paste(REF, collapse = " "), FT) >= W - 0.3 - tw("Rank", FT) - 1.0, TRUE)
gate("reference lines clear of the Rank header", all(X0 + tw(REF, FT) < W - 0.3 - tw("Rank", FT) - 1.0), TRUE)
YTOP <- ceiling((YTI + 2 * LPH + FT * 25.4 / 72 + 0.1) * 10) / 10    # canvas top: line 1's bottom + one em + 0.1 mm (v2: three lines)
g <- g + annotate("segment", x = X0, xend = X1, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X0, xend = X0, y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = xs(TK), xend = xs(TK), y = PB, yend = PB - 0.3, linewidth = lw(0.4), colour = INK) +
         txt(xs(TK), YTK, sapply(TK, function(v) if (v == 0) "0" else num(v, 1)), size = FT, vjust = 1) +
         grk((X0 + X1) / 2, YAX, "Spearman ρ with predicted fate bias", size = FT, vjust = 1)
gate("axis title fits the plot", grk_width("Spearman ρ with predicted fate bias", FT) <= X1 - X0 + 4, TRUE)
# the ticks named once: "Clonal fate bias" in the top padding, right-aligned left of Gfi1's tick top, with a short leader
xt <- xs(G$rho_truth[1]); yt <- G$y[1] + BH / 2 + 0.35; yl <- PT - 1.2
g <- g + annotate("segment", x = xt, xend = xt, y = yt, yend = yl - 0.2, linewidth = lw(0.3), colour = INK) +
         annotate("segment", x = xt, xend = xt - 0.8, y = yl - 0.2, yend = yl - 0.2, linewidth = lw(0.3), colour = INK) +
         txt(xt - 1.1, yl - 0.2, "Clonal fate bias", size = FT, hjust = 1)
gate("tick label inside the plot, clear of the axis", xt - 1.1 - tw("Clonal fate bias", FT) > X0 + 0.4 & yl + 1.75 * SC / 2 <= PT, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, max(0, YTOP))
cat(sprintf("top %.2f\n", max(0, YTOP))); cat(sprintf("W %.2f H %.2f plot %.1f x %.1f pitch %.2f PB %.2f\n", W, -Y0, X1 - X0, PH, PITCH, PB))
