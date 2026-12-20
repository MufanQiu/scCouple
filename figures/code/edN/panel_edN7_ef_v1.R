# Step of the figure replay (figures/README.md).
# Extended Data Fig. 7: draws panel ef.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/edN/edN_common.R"))
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels")
NAMES <- c(e = Sys.getenv("E_NAME", "edN7_e_v1"), f = Sys.getenv("F_NAME", "edN7_f_v1"))
D <- file.path(Sys.getenv("CW_FIG_ROOT"), "data/edN_newchain")
A <- read.csv(file.path(D, "perturb_ed7.csv"), stringsAsFactors = FALSE)
NL <- read.csv(file.path(D, "perturb_ed7_null.csv"), stringsAsFactors = FALSE)
PAN <- c("e", "f"); PROT <- c(e = "p2", f = "p1"); DOSE <- c(e = "up1", f = "q99"); RND <- c("round2", "round0")
BLK <- list(TF = c("Gfi1", "Cebpe", "Klf4", "Spi1", "Irf8", "Mafb", "Egr2"), PRES = c("Lmo4", "Dach1", "Mxd1"),
            marker = c("Mpo", "Elane", "Ctsg", "Csf1r", "Ly86"))
GENES <- unlist(BLK, use.names = FALSE)
HDR <- c(TF = "Transcription factors with perturbation studies", PRES = "Factors perturbed in PRESCIENT", marker = "Other genes of the marker score")
TTL <- c(round2 = "Chreode (round 2)", round0 = "Chreode (round 0)")
FILL <- c(round2 = COL$chreode, round0 = COL$chreode_light); RIM <- c(round2 = rim62(COL$chreode), round0 = COL$chreode)
XT <- "Change in predicted fate bias"
v <- function(p, g, r, k) sapply(g, function(x) A[[k]][A$panel == p & A$gene == x & A$round == r])
gate("2 panels x 15 genes x 2 rounds", nrow(A), 60)
V <- jsonlite::fromJSON(VJ, simplifyVector = FALSE)$perturbation
gate("ten transcription factors of values.json all drawn", sort(unlist(V$gene_groups$TF)), sort(c(BLK$TF, BLK$PRES)))
for (p in PAN) {
  gate(sprintf("%s: protocol %s, dose %s (values.json main dose)", p, PROT[[p]], DOSE[[p]]), c(unique(A$protocol[A$panel == p]), unique(A$dose[A$panel == p]), V$main_dose[[PROT[[p]]]]),
       c(PROT[[p]], DOSE[[p]], DOSE[[p]]))
  for (r in RND) {
    a <- A[A$panel == p & A$round == r, ]
    gate(sprintf("%s %s: genes in drawing order", p, r), a$gene[order(a$row)], GENES)
    gate(sprintf("%s %s: blocks", p, r), unname(v(p, GENES, r, "block")), rep(names(BLK), lengths(BLK)))
    gate(sprintf("%s %s: expected direction when raised (+1: towards neutrophils)", p, r), unname(v(p, GENES, r, "expected_sign")),
         c(1, 1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1))
    PJ <- V$protocols[[PROT[[p]]]]
    vj <- t(sapply(GENES, function(g) { e <- PJ$genes[[g]][[DOSE[[p]]]][[r]]$effect; c(e$value, e$ci95[[1]], e$ci95[[2]]) }))
    gate(sprintf("%s %s: effect, lo, hi of the 15 genes = values.json (1e-15)", p, r),
         unname(c(v(p, GENES, r, "effect"), v(p, GENES, r, "lo"), v(p, GENES, r, "hi"))), unname(c(vj[, 1], vj[, 2], vj[, 3])), tol = 1e-15)
    q <- unlist(PJ$null[[DOSE[[p]]]][[r]]$neu$quantiles_5_25_50_75_95)
    gate(sprintf("%s %s: null band 5-95%% = values.json (1e-15: R's CSV and JSON parsers differ in the last bit; exact in the export)", p, r), c(NL$q05[NL$panel == p & NL$round == r], NL$q95[NL$panel == p & NL$round == r]), q[c(1, 5)], tol = 1e-15)
    ok <- sign(v(p, GENES, r, "effect")) == v(p, GENES, r, "expected_sign")
    gate(sprintf("%s %s: agree column = sign of the effect against the expected sign", p, r), unname(v(p, GENES, r, "agree")), unname(ok))
  }
}
okn <- function(p, r) GENES[sign(v(p, GENES, r, "effect")) != v(p, GENES, r, "expected_sign")]
gate("genes against their expected direction: e round 2 Lmo4; e round 0 Mxd1; f none", c(okn("e", "round2"), okn("e", "round0"), length(okn("f", "round2")), length(okn("f", "round0"))),
     c("Lmo4", "Mxd1", "0", "0"))
gate("null bands (3 decimals): e round 2, round 0; f round 2, round 0", sprintf("%+.3f", c(t(as.matrix(NL[match(c("e round2", "e round0", "f round2", "f round0"), paste(NL$panel, NL$round)), c("q05", "q95")])))),
     c("-0.064", "+0.062", "-0.069", "+0.043", "-0.006", "+0.006", "-0.004", "+0.003"))

# ---- geometry (mm), shared by e and f ---------------------------------------------------------------------------------------------------
PT <- -as.numeric(Sys.getenv("EF_PT", "2.85")); YTI <- PT + 1.0
PITCH <- 2.4 * SC; GGAP <- 1.2                                                         # ED row pitch; Fig. 6f's block gap
BI <- rep(seq_along(BLK), lengths(BLK))
YG <- setNames(PT - PITCH / 2 - (seq_along(GENES) - 1) * PITCH - (BI - 1) * GGAP, GENES)
YB1 <- sapply(BLK, function(b) YG[[b[1]]] + PITCH / 2); YB0 <- sapply(BLK, function(b) YG[[tail(b, 1)]] - PITCH / 2)
PB <- min(YG) - PITCH / 2 - 0.3; YTK <- PB - 0.65; YAX <- YTK - 1.75 * SC - 0.5; Y0 <- YAX - 1.75 * SC - 0.3
XB <- 0.3; GNW <- max(tw(GENES, FM, "italic")); AG <- 0.8; AL <- 2.2
GN_R <- c(e = XB + max(tw(HDR, FT)) + 1.6 + GNW, f = XB + GNW)                         # gene names right-aligned here
XA0 <- GN_R + AG; XA1 <- XA0 + AL; X0 <- XA1 + 1.4                                       # arrow column, then the first plot
GP <- 4.0; RM <- 0.6; PG <- as.numeric(Sys.getenv("EF_PG", "3.0"))                       # gap between plots; right margin; gap e | f
PW <- (180 - PG - X0[["e"]] - X0[["f"]] - 2 * GP - 2 * RM) / 4
WP <- c(e = X0[["e"]] + 2 * PW + GP + RM, f = X0[["f"]] + 2 * PW + GP + RM)
STEPS <- c(1, 2, 5) * rep(10^(-4:0), each = 3)
PS <- 1.25 * SC; PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); BF <- tint(COL$baseline, 0.5); DOTD <- PS * 0.753
gate("row pitch 2.88 mm (2.4 SC, the kit's Extended Data pitch)", round(PITCH, 3), 2.88)
gate("first block name and gene name below the page letter (2.9 mm)", YG[[1]] + 1.75 * SC / 2 < -2.9 - 0.3, TRUE)
gate("block names clear of the gene names (at least 1.5 mm)", XB + max(tw(HDR, FT)) + 1.5 <= GN_R[["e"]] - GNW, TRUE)
gate("e and f fill the page width (180 mm)", round(WP[["e"]] + PG + WP[["f"]], 6), 180)
for (p in PAN) {
  a <- A[A$panel == p, ]; nl <- NL[NL$panel == p, ]
  M <- max(abs(c(a$lo, a$hi, nl$q05, nl$q95))); LIM <- c(-1, 1) * M * 1.08
  TS <- max(STEPS[STEPS <= M]); TK <- seq(-floor(LIM[2] / TS), floor(LIM[2] / TS)) * TS
  DEC <- max(1, ceiling(-log10(TS) - 1e-9)); TKL <- ifelse(abs(TK) < 1e-12, "0", num(TK, DEC))
  XL <- c(round2 = X0[[p]], round0 = X0[[p]] + PW + GP)
  xs <- function(r, x) XL[[r]] + (x - LIM[1]) / diff(LIM) * PW
  gate(sprintf("%s: every interval and band end inside the axis", p), all(abs(c(a$lo, a$hi, nl$q05, nl$q95)) < LIM[2]), TRUE)
  gate(sprintf("%s: ticks: 0 and one step each side", p), length(TK) >= 3 && any(abs(TK) < 1e-12), TRUE)
  a$show <- (xs("round2", a$hi) - xs("round2", a$lo)) >= DOTD                            # one scale: interval drawn where wider than the dot
  cat(sprintf("%s: intervals hidden (narrower than the %.2f-mm dot): %d of %d %s\n", p, DOTD, sum(!a$show), nrow(a),
              paste(a$gene[!a$show], a$round[!a$show], collapse = ", ")))
  g <- ggplot()
  for (r in RND) for (b in names(BLK)) {                                                 # null band and 0 line, per block
    n0 <- nl[nl$round == r, ]
    g <- g + annotate("rect", xmin = xs(r, n0$q05), xmax = xs(r, n0$q95), ymin = YB0[[b]], ymax = YB1[[b]], fill = BF, colour = NA) +
             annotate("segment", x = xs(r, 0), xend = xs(r, 0), y = YB0[[b]], yend = YB1[[b]], linewidth = lw(0.3), colour = COL$grid)
  }
  for (r in RND) {                                                                       # intervals, then dots
    ar <- a[a$round == r, ]; y <- YG[ar$gene]; s <- ar$show
    if (any(s)) g <- g + annotate("segment", x = xs(r, ar$lo[s]), xend = xs(r, ar$hi[s]), y = y[s], yend = y[s], linewidth = lw(0.45), colour = INK)
    g <- g + annotate("point", x = xs(r, ar$effect), y = y, shape = 21, size = PS, fill = FILL[[r]], colour = RIM[[r]], stroke = PST)
    g <- g + annotate("segment", x = XL[[r]], xend = XL[[r]] + PW, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
             annotate("segment", x = xs(r, TK), xend = xs(r, TK), y = PB, yend = PB - 0.3, linewidth = lw(0.4), colour = INK) +
             txt(xs(r, TK), YTK, TKL, size = FT, vjust = 1) + txt(XL[[r]] + PW / 2, YTI, TTL[[r]], size = FT, vjust = 0)
  }
  sg <- v(p, GENES, "round2", "expected_sign")                                           # arrows: the direction expected when raised
  g <- g + annotate("segment", x = ifelse(sg > 0, XA0[[p]], XA1[[p]]), xend = ifelse(sg > 0, XA1[[p]], XA0[[p]]), y = YG, yend = YG, linewidth = lw(0.4),
                    colour = INK, arrow = grid::arrow(length = grid::unit(0.75, "mm"), angle = 28, type = "closed")) +
           txt(GN_R[[p]], YG, GENES, size = FM, hjust = 1, fontface = "italic") +
           txt((XL[["round2"]] + XL[["round0"]] + PW) / 2, YAX, XT, size = FT, vjust = 1)
  if (p == "e") g <- g + txt(XB, sapply(BLK, function(b) YG[[b[1]]]), HDR, size = FT, hjust = 0)
  gate(sprintf("%s: plot titles fit their plots", p), all(tw(TTL, FT) <= PW + GP - 1.0), TRUE)
  gate(sprintf("%s: tick labels of the two plots at least 1 mm apart", p), xs("round0", min(TK)) - tw(TKL[1], FT) / 2 - (xs("round2", max(TK)) +
                                                                          tw(TKL[length(TKL)], FT) / 2) >= 1.0, TRUE)
  gate(sprintf("%s: adjacent tick labels at least 1 mm apart", p), min(diff(xs("round2", TK)) - (tw(TKL[-1], FT) + tw(TKL[-length(TKL)], FT)) / 2) >= 1.0, TRUE)
  gate(sprintf("%s: last tick label inside the canvas", p), xs("round0", max(TK)) + tw(TKL[length(TKL)], FT) / 2 <= WP[[p]] - 0.2, TRUE)
  gate(sprintf("%s: axis title fits under the two plots", p), tw(XT, FT) <= 2 * PW + GP, TRUE)
  cat(sprintf("%s: W %.2f H %.2f plots %.2f mm each from x %.2f, axis +-%.4f, ticks %s\n", p, WP[[p]], -Y0, PW, X0[[p]], LIM[2], paste(TKL, collapse = " ")))
  write_gates(dirname(OUTD), NAMES[[p]])
  save_panel(g, OUTD, NAMES[[p]], 0, WP[[p]], Y0, 0)
}
