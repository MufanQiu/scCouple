# Step of the figure replay (figures/README.md).
# Extended Data Fig. 5: draws panel c.
source(file.path(Sys.getenv("CW_FIG_ROOT"), "scripts/common/cw_common.R"))
tw <- function(s, size = FT, face = "plain") {                     # fullread copy: in-memory device (as edN_common.R), same metrics
  ragg::agg_capture(width = 50, height = 50, units = "mm", res = 72); on.exit(dev.off())
  grid::pushViewport(grid::viewport(gp = grid::gpar(fontfamily = FAM, fontsize = size, fontface = face)))
  unname(sapply(s, function(x) grid::convertWidth(grid::stringWidth(disp(x)), "mm", valueOnly = TRUE)))
}
OUTD <- file.path(Sys.getenv("CW_FIG_ROOT"), "out/edN/panels"); NAME <- Sys.getenv("C_NAME", "fr_ed5_c_v3")
RW <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed5_rows.csv"), stringsAsFactors = FALSE)
BLK_V2 <- list(c("exact", "perm:exact"), c("otcfm", "prescient", "pisde", "scdiffeq", "tigon", "mioflow"),
            "wot", c("chreode-r2", "chreode-r1", "chreode-r0"), "prior")
CH <- c("chreode-r0", "chreode-r1", "chreode-r2")
BLK <- list(BLK_V2[[1]], CH, BLK_V2[[2]], BLK_V2[[3]], BLK_V2[[5]])   # v3: the blocks of v2 that are drawn   # fullread: Chreode's rounds after Shuffled, before OT-CFM
VJ <- file.path(Sys.getenv("CW_REPO"), "values.json")
J <- jsonlite::fromJSON(VJ, simplifyVector = FALSE)$toy; EX64 <- J$exact_share$value[["64"]]
jv <- function(k) { r <- J$rows[[k]]
  list(ed_seed = sapply(r$population$value$per_seed, function(s) s$mean_over_t), ed_mean = r$population$value$mean_over_t$mean,
       ig_seed = 100 * unlist(r$ig_cal_share_of_ceiling$per_seed), ig_mean = 100 * r$ig_cal_share_of_ceiling$value,
       sh_seed = 100 * (unlist(r$share64_minus_exact$per_seed) + EX64), sh_mean = 100 * (r$share64_minus_exact$value + EX64)) }
JV <- setNames(lapply(CH, jv), CH)
for (k in CH) { i <- which(RW$key == k)                                     # the Chreode rows' values: values_origin_dc71bfa.json only
  RW$ed_mean[i] <- JV[[k]]$ed_mean; RW$ig_expl_pct[i] <- JV[[k]]$ig_mean; RW$share64_pct[i] <- JV[[k]]$sh_mean }
FILL <- c(exact = COL$ref_line, "perm:exact" = COL$ref_line, wot = COL$wot, "chreode-r2" = COL$chreode, "chreode-r1" = COL$chreode_mid,
          "chreode-r0" = COL$chreode_light, prior = COL$reference)
R <- RW[match(unlist(BLK), RW$key), ]; R$fill <- ifelse(R$key %in% names(FILL), FILL[R$key], COL$baseline)
R$rim <- ifelse(R$fill %in% c(COL$chreode_mid, COL$chreode_light), COL$chreode, rim62(R$fill))
gate("13 rows drawn", nrow(R), 13L)
gate("row order", R$name, c("Ground truth", "Shuffled", "Chreode (round 0)", "Chreode (round 1)", "Chreode (round 2)", "OT-CFM", "PRESCIENT",
     "PI-SDE", "scDiffEq", "TIGON", "MIOFlow", "WOT", "Population composition"))
gate("Chreode fills: round 0, 1, 2 colours of Fig. 3c", unname(R$fill[match(CH, R$key)]), c(COL$chreode_light, COL$chreode_mid, COL$chreode))
gate("rows without generated cells: WOT and the population composition", R$key[is.na(R$ed_mean)], c("wot", "prior"))
KP <- 0.936; W <- 180; PITCH <- 2.6 * SC * KP; GGAP <- 1.6 * SC * KP; PAD <- 1.5 * SC   # v2: row pitch and group gap x KP
RN_R <- 0.3 + max(tw(R$name, FM)); GPC <- 5.0; PWD <- (W - RN_R - 1.4 - 2 * GPC - 1.0) / 3   # row-name column over the names of the rows drawn
X0 <- RN_R + 1.4 + (0:2) * (PWD + GPC); X1 <- X0 + PWD
EMIN <- 1e-3; EMAX <- 2; EAX <- 4e-4                                        # floor for values, axis start
xe <- function(v) X0[1] + (log10(pmax(v, EMIN)) - log10(EAX)) / (log10(EMAX) - log10(EAX)) * PWD
xi <- function(v) X0[2] + (v - (-10)) / 115 * PWD
xs <- function(v) X0[3] + v / 105 * PWD
YT <- -3.0 * SC; gi <- rep(seq_along(BLK), lengths(BLK))
R$y <- YT - PAD - (seq_len(nrow(R)) - 1) * PITCH - (gi - 1) * GGAP; YB <- min(R$y) - PAD
gate("every information gain explained inside -10..100 %", all(R$ig_expl_pct > -10 & R$ig_expl_pct < 100), TRUE)
gate("every energy distance below 2", all(R$ed_mean[!is.na(R$ed_mean)] < EMAX), TRUE)
PST <- 0.5 / (ggplot2::.stroke / 2 * 0.75)
g <- ggplot()
exs <- RW$share64_pct[RW$key == "exact"]
g <- g + annotate("segment", x = xi(0), xend = xi(0), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$grid) +
         annotate("segment", x = xs(exs), xend = xs(exs), y = YT, yend = YB, linewidth = lw(0.3), colour = COL$ref_line, linetype = "22")
SD <- read.csv(file.path(Sys.getenv("CW_FIG_ROOT"), "data/edR/ed5_seeds.csv"), stringsAsFactors = FALSE)
SD <- SD[!SD$key %in% CH, ]                                                 # Chreode seeds from values_origin_dc71bfa.json only
for (k in CH) SD <- rbind(SD, data.frame(key = k, measure = rep(c("ed", "ig_expl_pct", "share64_pct"), each = 3), seed = rep(0:2, 3),
                                         value = c(JV[[k]]$ed_seed, JV[[k]]$ig_seed, JV[[k]]$sh_seed)))
SD <- SD[SD$key %in% R$key, ]
SD$y <- R$y[match(SD$key, R$key)]; SD$fill <- R$fill[match(SD$key, R$key)]; SD$rim <- R$rim[match(SD$key, R$key)]
gate("seed values for every row", all(R$key %in% SD$key), TRUE)
SDS <- 1.05 * SC; TKH <- 0.9 * SC
dots <- function(g, d, xf) { lo <- d$measure == "ed" & d$value < EMIN
  g + annotate("point", x = xf(d$value[!lo]), y = d$y[!lo], shape = 21, size = SDS, fill = d$fill[!lo], colour = d$rim[!lo], stroke = PST) +
      annotate("point", x = xf(pmax(d$value[lo], EMIN)), y = d$y[lo], shape = 21, size = SDS, fill = "#FFFFFF", colour = d$rim[lo], stroke = PST) }
g <- dots(g, SD[SD$measure == "ed", ], xe); g <- dots(g, SD[SD$measure == "ig_expl_pct", ], xi); g <- dots(g, SD[SD$measure == "share64_pct", ], xs)
E <- R[!is.na(R$ed_mean), ]; low <- E$ed_mean < EMIN
tick <- function(g, x, y) g + annotate("segment", x = x, xend = x, y = y - TKH, yend = y + TKH, linewidth = lw(0.45), colour = INK)
g <- tick(g, xe(E$ed_mean), E$y); g <- tick(g, xi(R$ig_expl_pct), R$y); g <- tick(g, xs(R$share64_pct), R$y)
gate("rows drawn at the energy floor (below 0.001)", sort(E$key[low]), sort(c("exact", "perm:exact", CH)))
J2 <- jsonlite::fromJSON(VJ, simplifyVector = FALSE)$toy                     # fresh read for the gates
for (k in CH) { r <- J2$rows[[k]]; ex <- J2$exact_share$value[["64"]]
  gate(paste(k, "name"), R$name[R$key == k], c("chreode-r0" = "Chreode (round 0)", "chreode-r1" = "Chreode (round 1)", "chreode-r2" = "Chreode (round 2)")[[k]])
  gate(paste(k, "energy distance tick = population.mean_over_t.mean"), R$ed_mean[R$key == k], r$population$value$mean_over_t$mean, 0)
  gate(paste(k, "energy distance dots = per-seed mean_over_t"), SD$value[SD$key == k & SD$measure == "ed"], sapply(r$population$value$per_seed, function(s) s$mean_over_t), 0)
  gate(paste(k, "information gain explained tick = 100 x ig_cal_share_of_ceiling"), R$ig_expl_pct[R$key == k], 100 * r$ig_cal_share_of_ceiling$value, 0)
  gate(paste(k, "information gain explained dots = 100 x per_seed"), SD$value[SD$key == k & SD$measure == "ig_expl_pct"], 100 * unlist(r$ig_cal_share_of_ceiling$per_seed), 0)
  gate(paste(k, "single-fate tick = 100 x (share64_minus_exact + exact share)"), R$share64_pct[R$key == k], 100 * (r$share64_minus_exact$value + ex), 0)
  gate(paste(k, "single-fate dots = 100 x (per_seed + exact share)"), SD$value[SD$key == k & SD$measure == "share64_pct"], 100 * (unlist(r$share64_minus_exact$per_seed) + ex), 0)
  gate(paste(k, "seed means = the ticks (1e-9; share 1e-9)"), c(mean(SD$value[SD$key == k & SD$measure == "ig_expl_pct"]), mean(SD$value[SD$key == k & SD$measure == "share64_pct"])),
       c(R$ig_expl_pct[R$key == k], R$share64_pct[R$key == k]), 1e-9) }
VAL <- do.call(rbind, lapply(CH, function(k) rbind(
  data.frame(row = R$name[R$key == k], measure = c("energy distance", "information gain explained (%)", "all samples in one fate (%)"), what = "mean (tick)",
             seed = NA, value = c(R$ed_mean[R$key == k], R$ig_expl_pct[R$key == k], R$share64_pct[R$key == k]),
             drawn_at = c(ifelse(R$ed_mean[R$key == k] < EMIN, "floor 0.001 (open dot rule)", "value"), "value", "value")),
  data.frame(row = R$name[R$key == k], measure = rep(c("energy distance", "information gain explained (%)", "all samples in one fate (%)"), each = 3),
             what = "seed (dot)", seed = rep(0:2, 3), value = c(SD$value[SD$key == k & SD$measure == "ed"], SD$value[SD$key == k & SD$measure == "ig_expl_pct"],
             SD$value[SD$key == k & SD$measure == "share64_pct"]),
             drawn_at = c(ifelse(SD$value[SD$key == k & SD$measure == "ed"] < EMIN, "floor 0.001, open dot", "value"), rep("value", 6))))))
stopifnot(!file.exists(file.path(dirname(OUTD), sprintf("%s_values.csv", NAME))))
utils::write.csv(VAL, file.path(dirname(OUTD), sprintf("%s_values.csv", NAME)), row.names = FALSE)
axis_block <- function(x0, x1, tx, labs) list(
  annotate("segment", x = x0, xend = x1, y = YB, yend = YB, linewidth = lw(0.4), colour = INK, lineend = "square"),
  annotate("segment", x = x0, xend = x0, y = YB, yend = YT, linewidth = lw(0.4), colour = INK, lineend = "square"),
  annotate("segment", x = tx, xend = tx, y = YB, yend = YB - 0.3, linewidth = lw(0.4), colour = INK),
  txt(tx, YB - 0.65, labs, size = FT, vjust = 1))
et <- c(1e-3, 1e-2, 0.1, 1); it <- c(0, 50, 100); st <- c(0, 50, 100)
g <- g + axis_block(X0[1], X1[1], xe(et), c("≤0.001", "0.01", "0.1", "1")) + axis_block(X0[2], X1[2], xi(it), c("0", "50", "100")) +
         axis_block(X0[3], X1[3], xs(st), c("0", "50", "100"))
TT <- c("Energy distance", "Information gain explained (%)", "All samples in one fate (%)")
for (j in 1:3) g <- g + txt((X0[j] + X1[j]) / 2, YT + 1.0, TT[j], size = FT, vjust = 0)
gate("titles fit their plots", all(tw(TT, FT) <= PWD + GPC - 0.5), TRUE)
g <- g + txt(RN_R, R$y, R$name, size = FM, hjust = 1)
Y0 <- YB - 0.65 - 1.75 * SC - 0.6
write_gates(dirname(OUTD), NAME)
save_panel(g, OUTD, NAME, 0, W, Y0, 0)
cat(sprintf("W %.1f H %.1f plot %.1f\n", W, -Y0, PWD))
