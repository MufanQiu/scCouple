# Step of the figure replay (figures/README.md).
# Fig. 6: draws panel f.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig6N/panels"); NAME <- Sys.getenv("F_NAME", "fig6N_f_v3")
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig6N_newchain")
RND <- c("up1", "down1")                                                                 # the two plots: raised, lowered (round 2)
A <- read.csv(file.path(D, "perturb_f.csv"), stringsAsFactors = FALSE); A$round <- A$dose
NL <- read.csv(file.path(D, "perturb_f_null.csv"), stringsAsFactors = FALSE); NL$round <- NL$dose
BLK <- list(TF = c("Gfi1", "Cebpe", "Klf4", "Spi1", "Irf8", "Mafb", "Egr2"), PRES = c("Lmo4", "Dach1", "Mxd1"),
            marker = c("Mpo", "Elane", "Ctsg", "Csf1r", "Ly86"))
GENES <- unlist(BLK, use.names = FALSE)
HDR <- list(TF = c("Transcription factors", "with perturbation studies"), PRES = c("Factors perturbed", "in PRESCIENT"),
            marker = c("Other genes of the", "marker score"))                       # v2: two lines each
LPH <- 2.15 * SC                                                                         # title line pitch
TTL <- c(up1 = "Gene raised", down1 = "Gene lowered")
FILL <- c(up1 = COL$chreode, down1 = COL$chreode); RIM <- c(up1 = rim62(COL$chreode), down1 = rim62(COL$chreode))
v <- function(g, r, k) sapply(g, function(x) A[[k]][A$gene == x & A$round == r])
gate("15 genes x 2 directions", nrow(A), 30)
gate("genes in drawing order, both directions", c(A$gene[A$round == "up1"][order(A$row[A$round == "up1"])],
                                                  A$gene[A$round == "down1"][order(A$row[A$round == "down1"])]), c(GENES, GENES))
gate("blocks", unname(v(GENES, "up1", "block")), rep(names(BLK), lengths(BLK)))
gate("expected direction when raised (+1: towards neutrophils)", unname(v(GENES, "up1", "expected_sign")),
     c(1, 1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1))
gate("lowering expects the opposite side", unname(v(GENES, "down1", "expected_sign")), -unname(v(GENES, "up1", "expected_sign")))
# every drawn value against values.json (perturbation.protocols.p2)
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$perturbation
P2 <- V$protocols$p2
gate("ten transcription factors of values.json all drawn", sort(unlist(V$gene_groups$TF)), sort(GENES[GENES %in% c(BLK$TF, BLK$PRES)]))
for (r in RND) {
  vj <- t(sapply(GENES, function(g) { e <- P2$genes[[g]][[r]]$round2$effect; c(e$value, e$ci95[[1]], e$ci95[[2]]) }))
  gate(sprintf("%s: effect, lo, hi of the 15 genes = values.json (to 1e-15: R's CSV and JSON parsers differ in the last bit; exact in export_f_v1.py)", r),
       unname(c(v(GENES, r, "effect"), v(GENES, r, "lo"), v(GENES, r, "hi"))), unname(c(vj[, 1], vj[, 2], vj[, 3])), tol = 1e-15)
  q <- unlist(P2$null[[r]]$round2$neu$quantiles_5_25_50_75_95)
  gate(sprintf("%s: null band 5-95%% = values.json (exact)", r), c(NL$q05[NL$round == r], NL$q95[NL$round == r]), q[c(1, 5)], tol = 0)
}
gate("null bands (3 decimals): raised, lowered", sprintf("%+.3f", c(NL$q05[NL$round == "up1"], NL$q95[NL$round == "up1"],
                                                                  NL$q05[NL$round == "down1"], NL$q95[NL$round == "down1"])),
     c("-0.064", "+0.062", "-0.055", "+0.069"))
# genes whose change lies in the expected direction (counting Gfi1 and Irf8 in both groups, as values.json does)
TF10 <- unlist(V$gene_groups$TF); MK7 <- unlist(V$gene_groups$marker)
for (r in RND) {
  ok <- setNames(sign(v(GENES, r, "effect")) == v(GENES, r, "expected_sign"), GENES)
  gate(sprintf("%s: agree column = sign of the effect against the expected sign", r), unname(v(GENES, r, "agree")), unname(ok))
  gate(sprintf("%s: factors in the expected direction = values.json summary (k, genes)", r),
       c(sum(ok[TF10]), sort(TF10[ok[TF10]])), c(P2$summary[[r]]$TF$round2$k, sort(unlist(P2$summary[[r]]$TF$round2$genes_agree))))
  gate(sprintf("%s: marker-score genes in the expected direction = values.json summary (k, genes)", r),
       c(sum(ok[MK7]), sort(MK7[ok[MK7]])), c(P2$summary[[r]]$marker$round2$k, sort(unlist(P2$summary[[r]]$marker$round2$genes_agree))))
  cat(sprintf("%s: factors %d of 10 (not: %s); marker-score genes %d of 7 (%s)\n", r, sum(ok[TF10]), paste(TF10[!ok[TF10]], collapse = ", "),
              sum(ok[MK7]), paste(MK7[ok[MK7]], collapse = ", ")))
}
okup <- setNames(sign(v(GENES, "up1", "effect")) == v(GENES, "up1", "expected_sign"), GENES)
gate("raised: 9 of 10 factors, Lmo4 not; 7 of 7 marker-score genes", c(sum(okup[TF10]), TF10[!okup[TF10]], sum(okup[MK7])), c("9", "Lmo4", "7"))

# ---- geometry (mm) ---------------------------------------------------------------------------------------------------------------------
W <- as.numeric(Sys.getenv("F_W", "180"))
PT <- -as.numeric(Sys.getenv("F_PT", "2.8")); YTI <- PT + 1.0
PITCH <- as.numeric(Sys.getenv("F_PITCH", "3.0")); GGAP <- as.numeric(Sys.getenv("F_GGAP", "1.2"))   # v2: pitch 3.0
gate("row pitch 3.0 mm, block gap 1.2 mm", c(PITCH, GGAP), c(3.0, 1.2))
BI <- rep(seq_along(BLK), lengths(BLK))
YG <- setNames(PT - PITCH / 2 - (seq_along(GENES) - 1) * PITCH - (BI - 1) * GGAP, GENES)
YB1 <- sapply(BLK, function(b) YG[[b[1]]] + PITCH / 2); YB0 <- sapply(BLK, function(b) YG[[tail(b, 1)]] - PITCH / 2)
PB <- min(YG) - PITCH / 2 - 0.3; YTK <- PB - 0.65; YAX <- YTK - 1.75 * SC - 0.5; Y0 <- YAX - 1.75 * SC - 0.3
XB <- 0.3; HW <- max(tw(unlist(HDR), FT)); GN_R <- XB + HW + 1.6 + max(tw(GENES, FM, "italic"))           # block names, then gene names (right-aligned)
AG <- 0.8; AL <- 2.2; XA0 <- GN_R + AG; XA1 <- XA0 + AL                                 # the arrow column
GP <- 4.0; RM <- 0.6; X0 <- XA1 + 1.4; PW <- (W - RM - X0 - GP) / 2; XL <- c(up1 = X0, down1 = X0 + PW + GP)
M <- max(abs(c(A$lo, A$hi, NL$q05, NL$q95))); LIM <- c(-1, 1) * M * 1.08
STEPS <- c(1, 2, 5) * rep(10^(-4:0), each = 3); TS <- max(STEPS[STEPS <= M]); TK <- seq(-floor(LIM[2] / TS), floor(LIM[2] / TS)) * TS
DEC <- max(1, ceiling(-log10(TS) - 1e-9)); TKL <- ifelse(abs(TK) < 1e-12, "0", num(TK, DEC))
xs <- function(r, x) XL[[r]] + (x - LIM[1]) / diff(LIM) * PW
PS <- 1.25 * SC; PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); BF <- tint(COL$baseline, 0.5); DOTD <- PS * 0.753
gate("every interval and band end inside the axis", all(abs(c(A$lo, A$hi, NL$q05, NL$q95)) < LIM[2]), TRUE)
gate("ticks: 0 and one step each side", length(TK) >= 3 && any(abs(TK) < 1e-12), TRUE)
A$show <- (xs("up1", A$hi) - xs("up1", A$lo)) >= DOTD                                    # one scale: interval drawn where wider than the dot
cat(sprintf("intervals hidden (narrower than the %.2f-mm dot): %d of %d %s\n", DOTD, sum(!A$show), nrow(A),
            paste(A$gene[!A$show], A$round[!A$show], collapse = ", ")))

g <- ggplot()
for (r in RND) for (b in names(BLK)) {                                                   # null band and 0 line, per block
  n0 <- NL[NL$round == r, ]
  g <- g + annotate("rect", xmin = xs(r, n0$q05), xmax = xs(r, n0$q95), ymin = YB0[[b]], ymax = YB1[[b]], fill = BF, colour = NA) +
           annotate("segment", x = xs(r, 0), xend = xs(r, 0), y = YB0[[b]], yend = YB1[[b]], linewidth = lw(0.3), colour = COL$grid)
}
for (r in RND) {                                                                         # intervals, then dots
  a <- A[A$round == r, ]; y <- YG[a$gene]; s <- a$show
  if (any(s)) g <- g + annotate("segment", x = xs(r, a$lo[s]), xend = xs(r, a$hi[s]), y = y[s], yend = y[s], linewidth = lw(0.45), colour = INK)
  g <- g + annotate("point", x = xs(r, a$effect), y = y, shape = 21, size = PS, fill = FILL[[r]], colour = RIM[[r]], stroke = PST)
  g <- g + annotate("segment", x = XL[[r]], xend = XL[[r]] + PW, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
           annotate("segment", x = xs(r, TK), xend = xs(r, TK), y = PB, yend = PB - 0.3, linewidth = lw(0.4), colour = INK) +
           txt(xs(r, TK), YTK, TKL, size = FT, vjust = 1) + txt(XL[[r]] + PW / 2, YTI, TTL[[r]], size = FT, vjust = 0)
}
sg <- v(GENES, "up1", "expected_sign")                                                # arrows: the direction expected when raised
XT <- "Change in predicted fate bias, Chreode (round 2)"
g <- g + annotate("segment", x = ifelse(sg > 0, XA0, XA1), xend = ifelse(sg > 0, XA1, XA0), y = YG, yend = YG, linewidth = lw(0.4),
                  colour = INK, arrow = grid::arrow(length = grid::unit(0.75, "mm"), angle = 28, type = "closed")) +
         txt(GN_R, YG, GENES, size = FM, hjust = 1, fontface = "italic") +
         txt(XB, unlist(lapply(names(BLK), function(b) YG[[BLK[[b]][1]]] - (seq_along(HDR[[b]]) - 1) * LPH)), unlist(HDR), size = FT, hjust = 0) +
         txt((XL[["up1"]] + XL[["down1"]] + PW) / 2, YAX, XT, size = FT, vjust = 1)
# v3: direction labels on the title line. Positive change = towards neutrophil (values.json: readout "neu" for every gene and direction;
#   Gfi1 raised: effect > 0, expected sign +1, its arrow drawn left to right; the x scale increases to the right)
gate("v3: readout is the neutrophil share for all 15 genes x 2 directions",
     unique(unlist(lapply(GENES, function(g) sapply(RND, function(r) P2$genes[[g]][[r]]$round2$readout)))), "neu")
gate("v3: Gfi1 raised moves right (effect > 0, expected +1, arrow to the right, x increasing)",
     c(P2$genes$Gfi1$up1$round2$effect$value > 0, P2$genes$Gfi1$up1$round2$expected_sign == 1, sg[["Gfi1"]] > 0,
       xs("up1", 0.1) > xs("up1", 0)), rep(TRUE, 4))
DL <- c("monocyte", "neutrophil"); wdl <- tw(DL, FT)
for (r in RND) {
  xl <- XL[[r]]; xr <- XL[[r]] + PW
  ya <- YTI + 0.5 * 1467 / 2048 * FT * 25.4 / 72                                         # arrow half Arial's cap height over the baseline, where
                                                                                          #   the gene arrows sit against their names (0.758 mm)
  g <- g + annotate("segment", x = xl + AL, xend = xl, y = ya, yend = ya, linewidth = lw(0.4), colour = INK,
                    arrow = grid::arrow(length = grid::unit(0.75, "mm"), angle = 28, type = "closed")) +
           txt(xl + AL + AG, YTI, DL[1], size = FT, hjust = 0, vjust = 0) +
           annotate("segment", x = xr - AL, xend = xr, y = ya, yend = ya, linewidth = lw(0.4), colour = INK,
                    arrow = grid::arrow(length = grid::unit(0.75, "mm"), angle = 28, type = "closed")) +
           txt(xr - AL - AG, YTI, DL[2], size = FT, hjust = 1, vjust = 0)
  t0 <- XL[[r]] + PW / 2 - tw(TTL[[r]], FT) / 2; t1 <- XL[[r]] + PW / 2 + tw(TTL[[r]], FT) / 2
  gate(sprintf("v3 %s: direction labels clear the title by at least 1.0 mm (left, right, mm)", r),
       c(t0 - (xl + AL + AG + wdl[1]) >= 1.0, (xr - AL - AG - wdl[2]) - t1 >= 1.0), c(TRUE, TRUE))
  cat(sprintf("v3 %s: clearance to the title %.2f mm (left), %.2f mm (right)\n", r, t0 - (xl + AL + AG + wdl[1]), (xr - AL - AG - wdl[2]) - t1))
}
G2 <- jsonlite::fromJSON(file.path(dirname(OUTD), "fig6N_f_v2_geom.json"))
gate("v3: canvas width and height = v2's (mm)", c(W, round(-Y0, 6)), c(G2$W, G2$H), tol = 1e-4)
gate("plot titles fit their plots", all(tw(TTL, FT) <= PW + GP - 1.0), TRUE)
gate("block names clear of the gene names (at least 1.5 mm)", XB + HW + 1.5 <= GN_R - max(tw(GENES, FM, "italic")), TRUE)
gate("each block title (two lines) within its block's rows", all(sapply(names(BLK), function(b) YG[[BLK[[b]][1]]] - (length(HDR[[b]]) - 1) * LPH >= YG[[tail(BLK[[b]], 1)]] - 0.01)), TRUE)
jsonlite::write_json(list(W = W, H = -Y0, XB = XB, HW = HW, GN_R = GN_R, GN_L = GN_R - max(tw(GENES, FM, "italic")), X0 = X0, PW = PW,
                          YG = unname(-YG), pitch = PITCH), file.path(dirname(OUTD), sprintf("%s_geom.json", NAME)), auto_unbox = TRUE, digits = 6)
gate("first block name below the page letter (2.9 mm)", YG[[1]] + 1.75 * SC / 2 < -2.9 - 0.3, TRUE)
gate("tick labels of the two plots at least 1 mm apart", xs("down1", min(TK)) - tw(TKL[1], FT) / 2 - (xs("up1", max(TK)) +
                                                          tw(TKL[length(TKL)], FT) / 2) >= 1.0, TRUE)
gate("axis title fits under the two plots", tw(XT, FT) <= 2 * PW + GP, TRUE)
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.2f H %.2f plots %.1f mm each from x %.1f, pitch %.3f, gap %.2f, axis +-%.4f, ticks %s\n",
            W, -Y0, PW, X0, PITCH, GGAP, LIM[2], paste(TKL, collapse = " ")))
