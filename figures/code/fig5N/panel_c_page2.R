# Step of the figure replay (figures/README.md).
# Fig. 5: draws a panel that a later step replaces on the page.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
OUTD <- Sys.getenv("C_OUTD", file.path(Sys.getenv("CW_FIG_ROOT"), "out/fig5N/panels")); NAME <- Sys.getenv("C_NAME", "fig5N_c_page2")
R <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/fig5N_newchain/c.csv"), stringsAsFactors = FALSE)
VA <- jsonlite::fromJSON(file.path(Sys.getenv("CW_REPO"), "values.json"), simplifyVector = FALSE)$ablation
VN <- c("Round 1" = "Self-coupling, round 1", "Population objective" = "round 0 (population)", "Shuffled targets" = "permuted table",
        "Nearest-neighbour targets" = "nearest-cell attachment", "Deterministic" = "deterministic landscape", "No rotation term" = "potential only (S = 0)",
        "Sinkhorn divergence" = "Sinkhorn objective", "No day 4" = "no day-4 population", "Reconstruction encoder" = "reconstruction encoder",
        "No cell-cycle regression" = "projection without cycle regression")
vrow <- function(nm) VA[[which(sapply(VA, function(a) a$name) == nm)]]
gate("ten values.json ablation rows, each mapped once", c(length(VA), sapply(VN, function(nm) sum(sapply(VA, function(a) a$name) == nm))), c(10, rep(1, 10)))
gate("c.csv rows = the ten names", sort(R$row), sort(names(VN)))
R1 <- vrow(VN[["Round 1"]]); IG1 <- R1$ig$value; ED1 <- R1$pop_ed$value
gate("round 1: D1-r1-L3, information gain 0.125, energy distance 0.0246", c(R1$score_row, sprintf("%.3f", IG1), sprintf("%.4f", ED1)), c("D1-r1-L3", "0.125", "0.0246"))
V <- R[R$row != "Round 1", ]
gate("c.csv = values.json: ig, delta and its ci95 (1e-6)", c(V$ig, V$d_ig, V$d_ig_lo, V$d_ig_hi),
     unlist(lapply(c("ig", "d", "lo", "hi"), function(q) sapply(V$row, function(r) { a <- vrow(VN[[r]])
       switch(q, ig = a$ig$value, d = a$delta$value, lo = a$delta$ci95[[1]], hi = a$delta$ci95[[2]]) }))), tol = 1e-6)
E <- V[!is.na(V$d_ed), ]
gate("c.csv = values.json: pop_ed and pop_ed_minus_round1 with ci95 (1e-6); n/a only for the reconstruction encoder", c(E$ed, E$d_ed, E$d_ed_lo, E$d_ed_hi, nrow(E)),
     c(unlist(lapply(c("ed", "d", "lo", "hi"), function(q) sapply(E$row, function(r) { a <- vrow(VN[[r]])
       switch(q, ed = a$pop_ed$value, d = a$pop_ed_minus_round1$value, lo = a$pop_ed_minus_round1$ci95[[1]], hi = a$pop_ed_minus_round1$ci95[[2]]) }))), 8), tol = 1e-6)
gate("n/a row", V$row[is.na(V$d_ed)], "Reconstruction encoder")
gate("dot = round 1 + paired difference (information gain 1e-6, energy distance 1e-6)", c(V$ig - IG1 - V$d_ig, E$ed - ED1 - E$d_ed), rep(0, nrow(V) + nrow(E)), tol = 1e-6)
ORD <- c("Shuffled targets", "Population objective", "Deterministic", "No cell-cycle regression", "No day 4", "Nearest-neighbour targets",
         "Reconstruction encoder", "No rotation term", "Sinkhorn divergence")
V <- V[order(V$ig), ]
gate("variants in ascending information gain", V$row, ORD)
gi <- ifelse(V$d_ig_hi < 0, 1, 2)
gate("group 1 (intervals below zero) = the first four; group 2 (intervals across zero) = the last five",
     c(gi, V$d_ig_lo[gi == 2] < 0 & V$d_ig_hi[gi == 2] > 0), c(1, 1, 1, 1, 2, 2, 2, 2, 2, rep(TRUE, 5)))
V$lo <- IG1 + V$d_ig_lo; V$hi <- IG1 + V$d_ig_hi; V$elo <- ED1 + V$d_ed_lo; V$ehi <- ED1 + V$d_ed_hi
ROWN <- c("Round 1", V$row)
B <- BAND(); W <- as.numeric(Sys.getenv("C_W", "92.403"))
RN_R <- 0.3 + max(tw(ROWN, FM)); PL0 <- RN_R + 1.4
RW <- as.numeric(Sys.getenv("C_RW", "0.42")); avail <- W - 2.0 - PL0 - 4.3; PR1 <- W - 2.0; PR0 <- PR1 - avail * RW; PL1 <- PR0 - 4.3
LMIN <- -0.12; LMAX <- 0.21; RMIN <- -0.04; RMAX <- 0.26
xl <- function(v) PL0 + (v - LMIN) / (LMAX - LMIN) * (PL1 - PL0); xr <- function(v) PR0 + (v - RMIN) / (RMAX - RMIN) * (PR1 - PR0)
PAD <- 1.4; GGAP <- 1.4
PITCH <- (B$PT - B$PB - 2 * PAD - 2 * GGAP) / 9
y1 <- B$PT - PAD; V$y <- y1 - GGAP - seq_len(nrow(V)) * PITCH - (gi - 1) * GGAP
gate("row pitch holds 6-pt names", PITCH >= 2.4, TRUE)
gate("every dot and interval inside its axis", all(c(V$lo, V$ig, IG1) > LMIN & c(V$hi, V$ig, IG1) < LMAX &
     (is.na(V$elo) | (V$elo > RMIN & V$ehi < RMAX)) & (is.na(V$ed) | (V$ed > RMIN & V$ed < RMAX))), TRUE)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75); PS <- 1.3 * SC
g <- ggplot()
g <- g + annotate("segment", x = xl(0), xend = xl(0), y = B$PT, yend = B$PB, linewidth = lw(0.3), colour = COL$ref_line) +             # population composition
         annotate("segment", x = xl(IG1), xend = xl(IG1), y = B$PT, yend = B$PB, linewidth = lw(0.3), colour = COL$ref_line, linetype = "22") +
         annotate("segment", x = xr(ED1), xend = xr(ED1), y = B$PT, yend = B$PB, linewidth = lw(0.3), colour = COL$ref_line, linetype = "22")
g <- g + annotate("segment", x = xl(V$lo), xend = xl(V$hi), y = V$y, yend = V$y, linewidth = lw(0.45), colour = INK) +
         annotate("point", x = xl(c(IG1, V$ig)), y = c(y1, V$y), shape = 21, size = PS, fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST)
EV <- V[!is.na(V$ed), ]
g <- g + annotate("segment", x = xr(EV$elo), xend = xr(EV$ehi), y = EV$y, yend = EV$y, linewidth = lw(0.45), colour = INK) +
         annotate("point", x = xr(c(ED1, EV$ed)), y = c(y1, EV$y), shape = 21, size = PS, fill = COL$chreode, colour = rim62(COL$chreode), stroke = PST)
XNA <- 0.07; na <- V[is.na(V$ed), ]; g <- g + txt(xr(XNA), na$y, "n/a", size = FT)
axis_block <- function(x0, x1, tx, labs) {
  list(annotate("segment", x = x0, xend = x1, y = B$PB, yend = B$PB, linewidth = lw(0.4), colour = INK, lineend = "square"),
       annotate("segment", x = x0, xend = x0, y = B$PB, yend = B$PT, linewidth = lw(0.4), colour = INK, lineend = "square"),
       annotate("segment", x = tx, xend = tx, y = B$PB, yend = B$PB - 0.3, linewidth = lw(0.4), colour = INK),
       txt(tx, B$YTK, labs, size = FT, vjust = 1))
}
tl <- function(v) sapply(v, function(x) if (x == 0) "0" else num(x, if (abs(x * 10 - round(x * 10)) > 1e-9) 2 else 1))
lt <- c(-0.1, 0, 0.1, 0.2); rt <- c(0, 0.1, 0.2)
PC <- "population composition"
g <- g + axis_block(PL0, PL1, xl(lt), tl(lt)) + axis_block(PR0, PR1, xr(rt), tl(rt)) +
         txt(xl(0), B$YAX, PC, size = FT, vjust = 1) +
         txt((PL0 + PL1) / 2, B$YTI, "Information gain", size = FT, vjust = 0) + txt((PR0 + PR1) / 2, B$YTI, "Energy distance", size = FT, vjust = 0) +
         txt(RN_R, c(y1, V$y), ROWN, size = FM, hjust = 1)
gate("n/a clear of round 1's dashed line by 1 mm", xr(XNA) - tw("n/a", FT) / 2 - xr(ED1) >= 1.0, TRUE)
gate("'population composition' under the IG axis, inside the panel and clear of the ED tick labels", c(xl(0) - tw(PC, FT) / 2 >= 0.3,
     xl(0) + tw(PC, FT) / 2 + 1.0 <= xr(0) - tw("0", FT) / 2), c(TRUE, TRUE))
sep <- function(x, l) min(diff(x) - (tw(l[-1], FT) + tw(l[-length(l)], FT)) / 2)
gate("adjacent tick labels at least 1 mm apart; IG's last and ED's first apart", c(sep(xl(lt), tl(lt)) >= 1.0, sep(xr(rt), tl(rt)) >= 1.0,
     xr(0) - tw("0", FT) / 2 - (xl(0.2) + tw("0.2", FT) / 2) >= 1.0), c(TRUE, TRUE, TRUE))
gate("last right tick label inside the canvas", xr(0.2) + tw("0.2", FT) / 2 <= W - 0.2, TRUE)
gate("column titles fit their plots", c(tw("Information gain", FT) <= PL1 - PL0 + 2, tw("Energy distance", FT) <= PR1 - PR0 + 3), c(TRUE, TRUE))
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, B$Y0, 0)
cat(sprintf("W %.2f H %.2f pitch %.2f PL %.1f-%.1f PR %.1f-%.1f\n", W, -B$Y0, PITCH, PL0, PL1, PR0, PR1))
