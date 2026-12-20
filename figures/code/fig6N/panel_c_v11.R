# Step of the figure replay (figures/README.md).
# Fig. 6: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/greek_runs.R"))
stopifnot(FT == 6)
H <- Sys.getenv("HOME")
OUTD <- Sys.getenv("C_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig6N/panels")); NAME <- Sys.getenv("C_NAME", "fig6N_c_v11")
PY <- Sys.getenv("CW_PYTHON")
PAGE <- Sys.getenv("CW_BASE_PAGE")      # the page whose row band and old box of c are measured
REPO <- Sys.getenv("CW_REPO")
GEOM <- file.path(dirname(OUTD), sprintf("%s_geom.json", NAME))
stopifnot(!file.exists(GEOM))

# ---- data and values.json -------------------------------------------------------
D <- local({ G0 <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$genes$rows; pr <- function(k, s) { p <- G0[[k]][[s]]$value; setNames(vapply(p, function(q) as.numeric(q[[2]]), 0), vapply(p, function(q) q[[1]], "")) }; tr <- pr("clonal truth", "all_genes"); g <- sort(names(tr), method = "radix"); data.frame(gene = g, rho_r2_331 = unname(pr("D1-r2", "all_genes_truth_subset")[g]), rho_r0_331 = unname(pr("L-e", "all_genes_truth_subset")[g]), rho_wot_331 = unname(pr("WOT", "all_genes_truth_subset")[g]), rho_truth_331 = unname(tr[g]), stringsAsFactors = FALSE) })
gate("6,452 points (genes)", nrow(D), 6452)
gate("gene names unique, every rho finite", anyDuplicated(D$gene) == 0 && all(is.finite(as.matrix(D[, -1]))), TRUE)
gate("values.json read from CW_REPO/values.json", "CW_REPO", "CW_REPO")
V <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"),
                        simplifyVector = FALSE)
GR <- V$genes$rows
SP <- c(round2 = cor(D$rho_r2_331, D$rho_truth_331, method = "spearman"), round0 = cor(D$rho_r0_331, D$rho_truth_331, method = "spearman"),
        wot = cor(D$rho_wot_331, D$rho_truth_331, method = "spearman"))
VR <- c(round2 = GR[["D1-r2"]]$ranking_corr_with_truth$value, round0 = GR[["L-e"]]$ranking_corr_with_truth$value,
        wot = GR[["WOT"]]$ranking_corr_with_truth$value)
for (k in names(SP)) gate(sprintf("Spearman (rho_%s_331, rho_truth_331) = values.json genes.rows[%s].ranking_corr_with_truth", c(round2 = "r2",
  round0 = "r0", wot = "wot")[[k]], c(round2 = "D1-r2", round0 = "L-e", wot = "WOT")[[k]]), SP[[k]], VR[[k]], tol = 1e-9)
TL <- c("Rank correlation,", sprintf("6,452 genes: %.2f", SP[["round2"]]), sprintf("Chreode (round 0): %.2f", SP[["round0"]]),
        sprintf("WOT (default): %.2f", SP[["wot"]]))
gate("printed rank correlations", sprintf("%.2f", SP), c("0.72", "0.46", "0.47"))
gate("text block, lines 1-2", paste(TL[1], TL[2]), "Rank correlation, 6,452 genes: 0.72")
gate("text block, line 3", TL[3], "Chreode (round 0): 0.46")
gate("text block, line 4", TL[4], "WOT (default): 0.47")
AG <- GR[["clonal truth"]]$all_genes$value
AGV <- setNames(vapply(AG, function(p) as.numeric(p[[2]]), 0), vapply(AG, function(p) p[[1]], ""))
gate("rho_truth_331: same 6,452 genes as values.json genes.rows[clonal truth].all_genes", length(AGV) == 6452 && setequal(names(AGV), D$gene), TRUE)
gate("rho_truth_331 = values.json genes.rows[clonal truth].all_genes (largest difference)", max(abs(D$rho_truth_331 - AGV[D$gene])), 0, tol = 1e-12)

# ---- coloured and named genes ----------------------------------------------------------------------------------------------------------
o <- order(D$rho_r2_331)
NEG <- D$gene[o[1:50]]; POS <- D$gene[rev(o)[1:50]]
gate("top 50 and bottom 50 by rho_r2_331 without a tie at the 50th gene",
     D$rho_r2_331[rev(o)[50]] > D$rho_r2_331[rev(o)[51]] && D$rho_r2_331[o[50]] < D$rho_r2_331[o[51]], TRUE)
MK <- unlist(V$marker_baseline$genes); TF <- unlist(V$perturbation$gene_groups$TF)
gate("marker score (marker_baseline.genes) = perturbation.gene_groups.marker", sort(MK), sort(unlist(V$perturbation$gene_groups$marker)))
TEXT_GENES <- c("Cd74", "Ccr2")                                   # v11: named in the Results (monocyte side)
LIST <- unique(c(MK, TF, TEXT_GENES))                              # the genes of the marker score, the transcription factors of Fig. 6f, the two of the text
gate("v11: Cd74 and Ccr2 are the two genes with the most negative rho with predicted fate bias", D$gene[o[1:2]], c("Cd74", "Ccr2"))
RED <- LIST[LIST %in% POS]; BLUE <- LIST[LIST %in% NEG]
gate("named genes, neutrophil colour (computed)", sort(RED), sort(c("Gfi1", "Mpo", "Elane", "Ctsg", "Cebpe", "Dach1")))
gate("named genes, monocyte colour (computed)", sort(BLUE), sort(c("Irf8", "Csf1r", "Ly86", "Cd74", "Ccr2")))
D$set <- ifelse(D$gene %in% POS, "pos", ifelse(D$gene %in% NEG, "neg", "grey"))
D$named <- D$gene %in% c(RED, BLUE)

# ---- the row band (page mm, y down) and the old box of c, measured with the replacement tool's letter_boxes() (v6) --------------------
MEAS <- r"(
import sys, json
sys.path.insert(0, sys.argv[1])
import fitz, replace_panel_copy_v3 as R
p = fitz.open(sys.argv[2])[0]
B, L = R.letter_boxes(p), R.letters(p)
print(json.dumps({"c": list(B["c"]), "letter_c": list(L["c"]["bbox"]), "edge": R.EDGE}))
)"
M <- jsonlite::fromJSON(system2(PY, c("-c", shQuote(MEAS), file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/tools"), PAGE), stdout = TRUE))
mm <- function(pt) pt * 25.4 / 72
ROW_TOP <- mm(M$c[2]); BAND_TOP <- 85.861; BAND_AXIS <- 113.413      # the row's top (letters' top); v7: e's plot top and x-axis line
H_MAX <- mm(M$c[4] - M$c[2] - M$edge)
gate("row top on the base page (mm)", round(ROW_TOP, 3), 78.012, tol = 1e-9)
LET_R <- mm(M$letter_c[3] - M$c[1]); LET_B <- mm(M$letter_c[4] - M$c[2])   # the panel letter's corner, kept free

# ---- fixed geometry (mm; x right, y up, the panel hangs below y = 0) --------------------------------------------------------------------
tkl <- function(v) sapply(v, function(x) if (x == 0) "0" else num(x, 1))
TK_ALL <- c(-0.4, -0.2, 0, 0.2, 0.4, 0.6)
PT <- -(BAND_TOP - ROW_TOP); PB <- -(BAND_AXIS - ROW_TOP)           # v6: the band's plot top and x-axis line
YTK <- PB - 0.65; YAX <- PB - 4.467 + capM(FT); Y0 <- YAX - 1.75 * SC - 0.3   # v8: x title's baseline on e's second category line
YTW <- 1.75 * SC; XYT <- 0.3 + YTW / 2                              # y title column
X0 <- 0.3 + YTW + 0.5 + max(tw(tkl(c(-0.2, 0.4)), FT)) + 0.65       # widest y tick label "−0.2"
C_PW <- as.numeric(Sys.getenv("C_PW", "30"))                       # v6: plot width, 30 (square) unless raised, at most 36
stopifnot(C_PW >= 27, C_PW <= 40)
X1 <- X0 + C_PW
gate("panel fits the old box's height", -Y0 <= H_MAX, TRUE)
R_G <- 0.25; R_C <- 0.35; R_RING <- 0.65; RING_PT <- 0.5
PST_RING <- RING_PT / (ggplot2::.stroke / 2 * 0.75)
psize <- function(r_mm, st = 0) (r_mm * 72 / 25.4 / 0.375 - st * ggplot2::.stroke / 2) / ggplot2::.pt
R_RO <- R_RING + mm(RING_PT) / 2                                   # outer edge of a ring
D$r <- ifelse(D$named, R_RO, ifelse(D$set == "grey", R_G, R_C))
EM <- FT * 25.4 / 72; LPH <- 2.2 * SC; CM <- capM(FT)
TLA <- paste(TL[1], TL[2]); TLB <- paste0(TL[3], "; ", TL[4])     # v9: two header lines above the plot
FTB <- 5                                                           # the second line at the size of e's numbers
HA <- -(80.566 - ROW_TOP); HB <- HA - 2.09                        # v10: the letters' baseline, and 2.09 mm under it
XC <- (X0 + X1) / 2; WTB <- c(tw(TLA, FT), tw(TLB, FTB))
TB <- data.frame(x0 = XC - WTB / 2, x1 = XC + WTB / 2, y0 = c(HA, HB) - 0.212 * c(FT, FTB) * 25.4 / 72,
                 y1 = c(HA, HB) + c(capM(FT), capM(FTB)))
PAD <- 0.3; GAP <- 0.3; PADN <- 1.0
rect_hits <- function(px, py, pr, x0, x1, y0, y1, pad = 0) {       # do circles meet the rectangle (padded)?
  cx <- pmin(pmax(px, x0 - pad), x1 + pad); cy <- pmin(pmax(py, y0 - pad), y1 + pad); (cx - px)^2 + (cy - py)^2 < pr^2
}

ink <- function(s) {                                               # ink box of italic text relative to its origin (baseline, left), mm
  ch <- strsplit(s, "")[[1]]; gi <- systemfonts::glyph_info(ch, family = FAM, italic = TRUE, size = 1000, res = 72)
  k <- FT / 1000 * 25.4 / 72; pen <- c(0, cumsum(gi$x_advance)[-length(ch)]) * k
  bb <- do.call(rbind, gi$bbox) * k                                 # xmin, xmax, ymin, ymax
  c(x0 = min(pen + bb[, 1]), x1 = max(pen + bb[, 2], tw(s, FT, "italic")), y0 = min(bb[, 3]), y1 = max(bb[, 4]))
}
seg_circle <- function(ax, ay, bx, by, cx, cy) {                   # distance from points c to segments a-b (vectorised)
  dx <- bx - ax; dy <- by - ay; t <- pmin(1, pmax(0, ((cx - ax) * dx + (cy - ay) * dy) / (dx * dx + dy * dy)))
  sqrt((ax + t * dx - cx)^2 + (ay + t * dy - cy)^2)
}
seg_rect <- function(ax, ay, bx, by, x0, x1, y0, y1) {             # do segments a-b meet rectangles (x0, x1, y0, y1)? (Liang-Barsky, vectorised)
  n <- max(length(ax), length(x0)); dx <- bx - ax; dy <- by - ay
  t0 <- rep(0, n); t1 <- rep(1, n); ok <- rep(TRUE, n)
  for (k in 1:4) {
    p <- rep_len(switch(k, -dx, dx, -dy, dy), n); q <- rep_len(switch(k, ax - x0, x1 - ax, ay - y0, y1 - ay), n)
    par <- abs(p) < 1e-12; ok <- ok & !(par & q < 0); t <- q / ifelse(par, 1, p)
    t0 <- ifelse(!par & p < 0, pmax(t0, t), t0); t1 <- ifelse(!par & p > 0, pmin(t1, t), t1)
  }
  ok & t0 <= t1
}
seg_seg <- function(ax, ay, bx, by, cx, cy, dx, dy) {              # do segments a-b and c-d cross or come within 0.15 mm? (vectorised)
  cr <- function(ox, oy, px, py, qx, qy) (px - ox) * (qy - oy) - (py - oy) * (qx - ox)
  cross <- cr(ax, ay, bx, by, cx, cy) * cr(ax, ay, bx, by, dx, dy) < 0 & cr(cx, cy, dx, dy, ax, ay) * cr(cx, cy, dx, dy, bx, by) < 0
  cross | pmin(seg_circle(ax, ay, bx, by, cx, cy), seg_circle(ax, ay, bx, by, dx, dy), seg_circle(cx, cy, dx, dy, ax, ay),
               seg_circle(cx, cy, dx, dy, bx, by)) < 0.15
}
conflicts <- function(a, B) {                                      # candidate a (one row) against every candidate in B
  (!(a$bx1 + PADN <= B$bx0 | B$bx1 + PADN <= a$bx0 | a$by1 + PADN <= B$by0 | B$by1 + PADN <= a$by0)) |
    seg_seg(a$lx0, a$ly0, a$nx, a$ny, B$lx0, B$ly0, B$nx, B$ny) |
    seg_rect(a$lx0, a$ly0, a$nx, a$ny, B$bx0 - 0.1, B$bx1 + 0.1, B$by0 - 0.1, B$by1 + 0.1) |
    seg_rect(B$lx0, B$ly0, B$nx, B$ny, a$bx0 - 0.1, a$bx1 + 0.1, a$by0 - 0.1, a$by1 + 0.1)
}
NODE_MAX <- 2e5
place <- function(x, y, ZL) {                                      # x, y: every gene in mm; returns the places or NULL
  OBS <- data.frame(x = x, y = y, r = D$r); RECTS <- rbind(TB[, c("x0", "x1", "y0", "y1")], ZL)
  NM <- data.frame(gene = D$gene[D$named], x = x[D$named], y = y[D$named], set = D$set[D$named])
  cands <- list()
  for (i in seq_len(nrow(NM))) {
    g <- NM[i, ]; ib <- ink(g$gene)
    CG <- expand.grid(ox = seq(g$x - 16, g$x + 12, by = 0.2), oy = seq(g$y - 10, g$y + 10, by = 0.2))
    CG$bx0 <- CG$ox + ib[["x0"]]; CG$bx1 <- CG$ox + ib[["x1"]]; CG$by0 <- CG$oy + ib[["y0"]]; CG$by1 <- CG$oy + ib[["y1"]]
    CG <- CG[CG$bx0 >= X0 + 0.4 & CG$bx1 <= X1 - 0.2 & CG$by0 >= PB + 0.4 & CG$by1 <= PT, ]
    for (k in seq_len(nrow(RECTS))) {
      r <- RECTS[k, ]; CG <- CG[CG$bx1 + PAD <= r$x0 | CG$bx0 - PAD >= r$x1 | CG$by1 + PAD <= r$y0 | CG$by0 - PAD >= r$y1, ]
    }
    CG$nx <- pmin(pmax(g$x, CG$bx0 - GAP), CG$bx1 + GAP); CG$ny <- pmin(pmax(g$y, CG$by0 - GAP), CG$by1 + GAP)
    CG$L <- sqrt((CG$nx - g$x)^2 + (CG$ny - g$y)^2) - R_RO
    CG <- CG[CG$L >= 0.5 & CG$L <= 7, ]
    if (!nrow(CG)) return(paste(g$gene, "no place inside the plot clear of the text block and zero lines"))
    near <- OBS[OBS$x > min(CG$bx0) - 2 & OBS$x < max(CG$bx1) + 2 & OBS$y > min(CG$by0) - 2 & OBS$y < max(CG$by1) + 2, ]
    ok <- rep(TRUE, nrow(CG))
    for (k in seq_len(nrow(near))) ok <- ok & !rect_hits(near$x[k], near$y[k], near$r[k], CG$bx0, CG$bx1, CG$by0, CG$by1, PAD)
    CG <- CG[ok, ]
    dd <- sqrt((CG$nx - g$x)^2 + (CG$ny - g$y)^2)
    CG$lx0 <- g$x + (CG$nx - g$x) / dd * R_RO; CG$ly0 <- g$y + (CG$ny - g$y) / dd * R_RO
    oth <- NM[-i, ]; okl <- rep(TRUE, nrow(CG))
    for (k in seq_len(nrow(oth))) okl <- okl & seg_circle(CG$lx0, CG$ly0, CG$nx, CG$ny, oth$x[k], oth$y[k]) > R_C + 0.15
    for (k in seq_len(nrow(TB))) okl <- okl & !seg_rect(CG$lx0, CG$ly0, CG$nx, CG$ny, TB$x0[k], TB$x1[k], TB$y0[k], TB$y1[k])
    # v7: v4's rule that a name lies nearer to its own gene than to any other named gene is dropped (the red genes sit within 1-2 mm of
    # one another on the shorter plot); the leader, clear of the other named genes' dots, links each name to its gene, as in tile 3
    if (!any(ok)) return(paste(g$gene, "no place clear of the points"))
    CG <- CG[okl, ]
    if (!nrow(CG)) return(paste(g$gene, "no place with a free leader"))
    colx <- x[D$set != "grey" & D$gene != g$gene]; coly <- y[D$set != "grey" & D$gene != g$gene]
    CG$ncross <- 0
    for (k in seq_along(colx)) CG$ncross <- CG$ncross + (seg_circle(CG$lx0, CG$ly0, CG$nx, CG$ny, colx[k], coly[k]) < R_C + 0.2)
    CG$cost <- CG$L + 1.5 * CG$ncross
    CG <- CG[order(CG$cost, -CG$oy, CG$ox), ]
    CG <- CG[!duplicated(paste(floor(CG$ox / 0.6), floor(CG$oy / 0.6))), ]   # the cheapest place in each 0.6-mm cell (keeps the search small)
    rownames(CG) <- NULL; cands[[g$gene]] <- CG
  }
  BEST <- new.env()
  dfs <- function(pick, cost, masks) {
    left <- setdiff(names(masks), names(pick))
    if (!length(left)) { if (cost < BEST$cost) { BEST$cost <- cost; BEST$pick <- pick }; return(invisible()) }
    lb <- sapply(left, function(n) min(cands[[n]]$cost[masks[[n]]]))  # cheapest still-free place of every gene left
    if (cost + sum(lb) >= BEST$cost - 1e-9) return(invisible())
    n <- left[which.min(sapply(left, function(n) sum(masks[[n]])))]   # fewest free places first
    for (j in which(masks[[n]])) {
      BEST$nodes <- BEST$nodes + 1; if (BEST$nodes > NODE_MAX) return(invisible())
      a <- cands[[n]][j, ]
      if (cost + a$cost + sum(lb[setdiff(left, n)]) >= BEST$cost - 1e-9) break   # places are sorted by cost
      m2 <- masks; dead <- FALSE
      for (o in setdiff(left, n)) { m2[[o]] <- m2[[o]] & !conflicts(a, cands[[o]]); if (!any(m2[[o]])) { dead <- TRUE; break } }
      if (dead) next
      p2 <- pick; p2[[n]] <- j; dfs(p2, cost + a$cost, m2)
    }
  }
  # the two colours lie at opposite corners of the plot and are searched apart; the chosen nine are checked together after
  PICK <- list(); nodes <- c()
  for (grp in list(RED, BLUE)) {
    BEST$cost <- Inf; BEST$pick <- NULL; BEST$nodes <- 0
    dfs(list(), 0, lapply(cands[grp], function(cg) rep(TRUE, nrow(cg))))
    if (is.null(BEST$pick)) return(paste(paste(grp, collapse = ","), "no set without conflicts"))
    nodes <- c(nodes, BEST$nodes); PICK <- c(PICK, BEST$pick)
  }
  PL <- do.call(rbind, lapply(names(PICK), function(n) cbind(gene = n, cands[[n]][PICK[[n]], ])))
  PL <- PL[match(NM$gene, PL$gene), ]; PL$px <- NM$x; PL$py <- NM$y; PL$set <- NM$set
  list(PL = PL, nodes = nodes)
}

# ---- axis search ------------------------------------------------------------------------------------------------------------------------
# Each axis end starts at its tightest value (lower ends: the lowest rho plus a dot's room; upper ends: just under the highest rho) and grows
# in 0.01 steps; the ranges are tried in order of the total growth of the four ends (ties in a fixed order) and the first at which every
# dot and ring is inside, the text block is clear of every point and the names find a conflict-free layout is taken. So every end is as
# close to the data as the dots, the text block and the names allow.
found <- NULL; tried <- 0
XB <- as.numeric(strsplit(Sys.getenv("C_XB", "-0.38,0.49"), ",")[[1]])   # v7: start from the environment
YB <- as.numeric(strsplit(Sys.getenv("C_YB", "-0.33,0.31"), ",")[[1]])
K_MAX <- as.numeric(Sys.getenv("C_KMAX", "40"))                    # v6: v5's bound of 40 steps unless raised
for (k in 0:K_MAX) {
  CMB <- expand.grid(a = 0:k, b = 0:k, c = 0:k); CMB$d <- k - CMB$a - CMB$b - CMB$c; CMB <- CMB[CMB$d >= 0, ]
  for (j in seq_len(nrow(CMB))) {
    XL0 <- round(XB[1] - CMB$a[j] / 100, 2); YL0 <- round(YB[1] - CMB$b[j] / 100, 2)
    XL1 <- round(XB[2] + CMB$c[j] / 100, 2); YL1 <- round(YB[2] + CMB$d[j] / 100, 2)
    xs <- local({ a0 <- XL0; a1 <- XL1; function(v) X0 + (v - a0) / (a1 - a0) * (X1 - X0) })
    ys <- local({ b0 <- YL0; b1 <- YL1; function(v) PB + (v - b0) / (b1 - b0) * (PT - PB) })
    x <- xs(D$rho_r2_331); y <- ys(D$rho_truth_331)
    if (any(x - D$r < X0) || any(x + D$r > X1) || any(y - D$r < PB) || any(y + D$r > PT)) next   # every dot and ring inside
    if (any(sapply(seq_len(nrow(TB)), function(q) any(rect_hits(x, y, D$r, TB$x0[q], TB$x1[q], TB$y0[q], TB$y1[q], PAD))))) next
    cross <- TB$x0 < xs(0) & TB$x1 > xs(0) & TB$y0 < PT            # v9: only lines inside the plot can cross the vertical zero line
    VZ_BOT <- if (any(cross)) max(TB$y1[cross]) + 0.6 else PB
    ZL <- data.frame(x0 = c(xs(0) - 0.09, X0), x1 = c(xs(0) + 0.09, X1), y0 = c(VZ_BOT, ys(0) - 0.09), y1 = c(PT, ys(0) + 0.09))
    tried <- tried + 1
    res <- place(x, y, ZL)
    cat(sprintf("x %.2f to %.2f, y %.2f to %.2f: %s\n", XL0, XL1, YL0, YL1, if (is.character(res)) res else "fits"))
    if (!is.character(res)) {
      found <- list(XL = c(XL0, XL1), YL = c(YL0, YL1), xs = xs, ys = ys, x = x, y = y, ZL = ZL, VZ_BOT = VZ_BOT, PL = res$PL, nodes = res$nodes)
      break
    }
  }
  if (!is.null(found)) break
}
if (is.null(found)) stop("no axis ranges fit")
XL <- found$XL; YL <- found$YL; xs <- found$xs; ys <- found$ys; D$x <- found$x; D$y <- found$y
PL <- found$PL; ZL <- found$ZL; VZ_BOT <- found$VZ_BOT
TKX <- TK_ALL[TK_ALL >= XL[1] & TK_ALL <= XL[2]]; TKY <- TK_ALL[TK_ALL >= YL[1] & TK_ALL <= YL[2]]
gate(sprintf("axis search: x %.2f to %.2f, y %.2f to %.2f (first fit, %d layouts tried)", XL[1], XL[2], YL[1], YL[2], tried), TRUE, TRUE)
gate("plot as high as e's band, C_PW wide (mm)", c(PT - PB, X1 - X0), c(BAND_AXIS - BAND_TOP, C_PW), tol = 1e-9)
gate("every point inside the axis limits", all(D$rho_r2_331 > XL[1] & D$rho_r2_331 < XL[2] & D$rho_truth_331 > YL[1] & D$rho_truth_331 < YL[2]), TRUE)
gate("name placement search complete for both colours (not cut at the node limit)", all(found$nodes <= NODE_MAX), TRUE)
gate("the eleven names and leaders together: no box, leader or box-leader conflict between any two",
     !any(sapply(seq_len(nrow(PL)), function(i) any(conflicts(PL[i, ], PL[-i, ])))), TRUE)
for (i in seq_len(nrow(PL))) {                                     # the same conditions once more on the chosen places, without padding
  b <- PL[i, ]
  gate(sprintf("%s: name clear of every point and ring", b$gene), !any(rect_hits(D$x, D$y, D$r, b$bx0, b$bx1, b$by0, b$by1)), TRUE)
  gate(sprintf("%s: name clear of the text block and of the other names", b$gene),
       all(b$bx1 <= c(TB$x0, PL$bx0[-i]) | b$bx0 >= c(TB$x1, PL$bx1[-i]) | b$by1 <= c(TB$y0, PL$by0[-i]) | b$by0 >= c(TB$y1, PL$by1[-i])), TRUE)
}
gate("text block clear of every point and ring", !any(sapply(seq_len(nrow(TB)), function(k) any(rect_hits(D$x, D$y, D$r, TB$x0[k], TB$x1[k],
  TB$y0[k], TB$y1[k])))), TRUE)

# ---- drawing ---------------------------------------------------------------------------------------------------------------------------
FILLC <- c(pos = COL$neu, neg = COL$mo)
CO <- D[D$set != "grey", ]; CO <- CO[order(CO$set == "pos"), ]
g <- ggplot() +
  annotate("point", x = D$x, y = D$y, shape = 16, size = psize(R_G), stroke = 0, colour = COL$baseline) +
  annotate("segment", x = c(xs(0), X0), xend = c(xs(0), X1), y = c(VZ_BOT, ys(0)), yend = c(PT, ys(0)), linewidth = lw(0.3), colour = COL$reference) +
  annotate("point", x = CO$x, y = CO$y, shape = 16, size = psize(R_C), stroke = 0, colour = unname(FILLC[CO$set])) +
  annotate("point", x = PL$px, y = PL$py, shape = 1, size = psize(R_RING, PST_RING), stroke = PST_RING, colour = unname(FILLC[PL$set])) +
  annotate("segment", x = PL$lx0, xend = PL$nx, y = PL$ly0, yend = PL$ny, linewidth = lw(0.3), colour = unname(FILLC[PL$set])) +
  txt(PL$ox, PL$oy, PL$gene, size = FT, hjust = 0, vjust = 0, fontface = "italic") +
  txt(XC, HA, TLA, size = FT, vjust = 0) + txt(XC, HB, TLB, size = FTB, vjust = 0)
g <- g + annotate("segment", x = X0, xend = X1, y = PB, yend = PB, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = X0, xend = X0, y = PB, yend = PT, linewidth = lw(0.4), colour = INK, lineend = "square") +
         annotate("segment", x = xs(TKX), xend = xs(TKX), y = PB, yend = PB - 0.3, linewidth = lw(0.4), colour = INK) +
         annotate("segment", x = X0, xend = X0 - 0.3, y = ys(TKY), yend = ys(TKY), linewidth = lw(0.4), colour = INK) +
         txt(xs(TKX), YTK, tkl(TKX), size = FT, vjust = 1) + txt(X0 - 0.65, ys(TKY), tkl(TKY), size = FT, hjust = 1) +
         grk((X0 + X1) / 2, YAX, "Spearman ρ with predicted fate bias", size = FT, vjust = 1)
grk_v <- function(x, y, label, size = FT, hjust = 0.5) {           # grk() turned by 90 degrees (runs placed upwards; caps' centre on x)
  rn <- grk_runs(label); fam <- ifelse(rn$greek, SYMFAM, FAM)
  wd <- mapply(tw_f, rn$parts, size, "plain", fam); yk <- y - hjust * sum(wd); xb <- x + 0.5 * capM(size, FAM); out <- list()
  for (q in seq_along(rn$parts)) {
    out[[q]] <- annotate("text", x = xb, y = yk, label = rn$parts[q], size = fs(size), family = fam[q], colour = INK, angle = 90, hjust = 0, vjust = 0)
    yk <- yk + wd[q]
  }
  out
}
YTITLE <- "Spearman ρ with clonal fate bias"; XTITLE <- "Spearman ρ with predicted fate bias"
g <- g + grk_v(XYT, (PT + PB) / 2, YTITLE)
# canvas: 0.3 mm right of the plot, or further where an x tick label or the x title reaches out; c's box adds the 3.0-mm canvas gap
W <- ceiling(max(X1 + 0.3, xs(max(TKX)) + tw(tkl(max(TKX)), FT) / 2 + 0.2, (X0 + X1) / 2 + grk_width(XTITLE, FT) / 2 + 0.2) * 10) / 10
gate("x title fits the canvas", (X0 + X1) / 2 - grk_width(XTITLE, FT) / 2 >= 0 && (X0 + X1) / 2 + grk_width(XTITLE, FT) / 2 <= W - 0.2 + 1e-9, TRUE)
# v6: the title (30.6 mm) is longer than the 30.0-mm plot; centred on it, it reaches 0.31 mm past each end, in the y title column, left of
# the y tick labels and of the x tick labels
YT_OVER <- grk_width(YTITLE, FT) / 2 - (PT - PB) / 2
gate(sprintf("y title centred on the plot's height: %.2f mm past each end of the plot (at most 1.6)", YT_OVER), YT_OVER <= 1.6, TRUE)
gate("y title clear of the panel letter's corner and of the lowest x tick label's left edge",
     (PT + PB) / 2 + grk_width(YTITLE, FT) / 2 <= -(LET_B + 0.3) && XYT + capM(FT) / 2 + 0.3 <= xs(min(TKX)) - tw(tkl(min(TKX)), FT) / 2, TRUE)
gate("plot clear of the panel letter's corner", X0 > LET_R + 0.3, TRUE)
gate("v9: header lines within the plot's width, above the plot (0.3 mm), right of the letter's corner",
     min(TB$x0) >= X0 - 1e-9 && max(TB$x1) <= X1 + 1e-9 && min(TB$y0) >= PT + 0.3 && min(TB$x0) > LET_R + 0.3, TRUE)
gate("names inside the canvas", max(PL$bx1) <= W - 0.2 && min(PL$bx0) >= 0, TRUE)
write_gates(dirname(OUTD), NAME)
utils::write.csv(data.frame(gene = PL$gene, colour = ifelse(PL$set == "pos", "neutrophil", "monocyte"),
                            rho_predicted = D$rho_r2_331[match(PL$gene, D$gene)], rho_clonal = D$rho_truth_331[match(PL$gene, D$gene)],
                            point_x_mm = PL$px, point_y_mm = PL$py, name_x0_mm = PL$bx0, name_x1_mm = PL$bx1, name_y0_mm = PL$by0,
                            name_y1_mm = PL$by1, leader_mm = PL$L),
                 file.path(dirname(OUTD), sprintf("%s_names.csv", NAME)), row.names = FALSE)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
writeLines(jsonlite::toJSON(list(canvas_mm = c(W, -Y0), plot_mm = c(X1 - X0, PT - PB), plot_x_mm = c(X0, X1), plot_y_mm = c(PT, PB),
                                 x_range = XL, y_range = YL, x_ticks = TKX, y_ticks = TKY, row_top_mm = ROW_TOP, ytk_mm = YTK, yax_mm = YAX,
                                 yax_baseline_mm = YAX - capM(FT), y_title_overhang_mm = YT_OVER), auto_unbox = TRUE, digits = 10), GEOM)
cat(sprintf("canvas %.2f x %.2f mm; plot %.3f x %.3f mm; x %.2f..%.2f, y %.2f..%.2f; placements tried %d\n",
            W, -Y0, X1 - X0, PT - PB, XL[1], XL[2], YL[1], YL[2], tried))
print(PL[, c("gene", "ox", "oy", "L", "ncross")])
