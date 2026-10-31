package thesis.selection;

import org.apache.commons.math3.distribution.ChiSquaredDistribution;

import java.util.Arrays;

/**
 * Data-driven feature-count rules. Given per-feature significance p-values (from
 * {@link AbstractFrequencyRanker#featurePValues(int)}) or Information Gain scores, these methods
 * decide HOW MANY features to keep, replacing the fixed budget K = ceil(sqrt(d)).
 *
 * <p>Two significance-based rules select a variable-size set:
 * <ul>
 *   <li>{@link #selectByFDR} — Benjamini-Hochberg false-discovery-rate control at level q, the same
 *       procedure the two-level detector already uses at Level 2. Default rule for S1-S4.</li>
 *   <li>{@link #selectByHCT} — Higher Criticism thresholding (Donoho and Jin, 2008), optimal when
 *       useful features are rare and weak. Optional variant.</li>
 * </ul>
 * and {@link #effectiveCount} gives the participation ratio used to size DA-SRP/DA-ARF subspaces.
 */
public final class AdaptiveFeatureCount {

    private AdaptiveFeatureCount() {}

    /**
     * Benjamini-Hochberg FDR selection. Returns the sorted indices of features whose p-value passes
     * BH at level {@code q}, clamped to [kMin, kMax]. Never returns an empty set: if BH keeps
     * nothing, the single most-significant feature (smallest p) is retained.
     */
    public static int[] selectByFDR(double[] p, double q, int kMin, int kMax) {
        int d = p.length;
        Integer[] order = ascendingOrder(p);
        int imax = 0;
        for (int rank = 1; rank <= d; rank++) {
            if (p[order[rank - 1]] <= (rank / (double) d) * q) imax = rank;
        }
        return take(order, clampKeep(imax, kMin, kMax, d));
    }

    /**
     * BH-FDR selection with hysteresis, to damp width churn in the periodic selectors (S3/S4). A
     * feature ENTERS the active set only if it clears BH at the strict level {@code q}; a currently
     * active feature is RETAINED as long as it still clears the looser level {@code qKeep} (>= q).
     * This two-threshold band stops features near the significance boundary from flipping the input
     * arity every cycle (which would force a model rebuild). Clamped to [kMin, kMax], never empty.
     */
    public static int[] selectByFDRHysteresis(double[] p, double q, double qKeep,
                                              int[] current, int kMin, int kMax) {
        int d = p.length;
        boolean[] strict = mask(selectByFDR(p, q, 1, d), d);
        boolean[] loose = mask(selectByFDR(p, Math.min(1.0, qKeep), 1, d), d);
        boolean[] keep = new boolean[d];
        int n = 0;
        for (int f = 0; f < d; f++) if (strict[f]) { keep[f] = true; n++; }
        if (current != null) {
            for (int f : current) if (f >= 0 && f < d && loose[f] && !keep[f]) { keep[f] = true; n++; }
        }
        Integer[] order = ascendingOrder(p); // most significant (smallest p) first
        int lo = Math.max(1, kMin);
        int hi = Math.min(d, Math.max(lo, kMax));
        // grow to kMin with the most-significant not-yet-kept features
        for (int i = 0; i < d && n < lo; i++) {
            int f = order[i];
            if (!keep[f]) { keep[f] = true; n++; }
        }
        // shrink to kMax by dropping the least-significant kept features
        for (int i = d - 1; i >= 0 && n > hi; i--) {
            int f = order[i];
            if (keep[f]) { keep[f] = false; n--; }
        }
        int[] out = new int[n];
        int j = 0;
        for (int f = 0; f < d; f++) if (keep[f]) out[j++] = f;
        Arrays.sort(out);
        return out;
    }

    private static boolean[] mask(int[] idx, int d) {
        boolean[] m = new boolean[d];
        for (int f : idx) if (f >= 0 && f < d) m[f] = true;
        return m;
    }

    /**
     * Higher Criticism thresholding. Scans thresholds over the smallest {@code alpha0} fraction of
     * p-values and keeps the prefix that maximises the HC statistic
     * sqrt(d) (i/d - p_(i)) / sqrt((i/d)(1 - i/d)). Clamped to [kMin, kMax], never empty.
     */
    public static int[] selectByHCT(double[] p, double alpha0, int kMin, int kMax) {
        int d = p.length;
        Integer[] order = ascendingOrder(p);
        int lim = Math.max(1, (int) Math.floor(alpha0 * d));
        double bestHC = Double.NEGATIVE_INFINITY;
        int bestI = 1;
        for (int i = 1; i <= lim; i++) {
            double pi = p[order[i - 1]];
            double frac = i / (double) d;
            double denom = Math.sqrt(frac * (1.0 - frac));
            if (denom <= 0.0) continue;
            double hc = Math.sqrt(d) * (frac - pi) / denom;
            if (hc > bestHC) { bestHC = hc; bestI = i; }
        }
        return take(order, clampKeep(bestI, kMin, kMax, d));
    }

    /**
     * Participation ratio n_eff = (sum s)^2 / sum s^2 over non-negative scores. Equals the number of
     * features when the distribution is flat and approaches 1 when it is concentrated on one feature.
     */
    public static double effectiveCount(double[] scores) {
        double sum = 0.0, sumSq = 0.0;
        for (double s : scores) {
            double v = (Double.isFinite(s) && s > 0.0) ? s : 0.0;
            sum += v;
            sumSq += v * v;
        }
        if (sumSq <= 0.0) return scores.length;
        return (sum * sum) / sumSq;
    }

    /** Subspace size from the IG-score distribution: clamp(ceil(c * n_eff), floor, d). */
    public static int subspaceSize(double[] igScores, double c, int floor, int d) {
        double neff = effectiveCount(igScores);
        int m = (int) Math.ceil(c * neff);
        return Math.max(Math.max(1, floor), Math.min(d, m));
    }

    /**
     * G-test p-value for feature-vs-class independence, computed from an UNSUPERVISED (equal-width)
     * bin x class count table. The equal-width Layer-1 bins have label-independent boundaries, so this
     * test has no leakage (unlike a test on the class-informed Layer-2 merge). The {@code b1}
     * fine bins are first aggregated into at most {@code targetBins} contiguous equal-width groups to
     * limit sparse-cell inflation of the chi-square approximation. Returns 1.0 (not significant) when
     * the feature has fewer than {@code minSamples} observations or a degenerate table.
     */
    public static double gTestPValue(int[] binTotals, int[][] binClass, int targetBins, int minSamples) {
        int b1 = binTotals.length;
        if (b1 == 0 || binClass.length == 0) return 1.0;
        int nClasses = binClass[0].length;
        int groups = Math.max(2, Math.min(targetBins, b1));

        long[] rowTot = new long[groups];
        long[][] cell = new long[groups][nClasses];
        long n = 0;
        for (int i = 0; i < b1; i++) {
            int g = (int) ((long) i * groups / b1);
            rowTot[g] += binTotals[i];
            for (int c = 0; c < nClasses; c++) cell[g][c] += binClass[i][c];
            n += binTotals[i];
        }
        if (n < minSamples) return 1.0;

        long[] colTot = new long[nClasses];
        for (int g = 0; g < groups; g++)
            for (int c = 0; c < nClasses; c++) colTot[c] += cell[g][c];

        int occRow = 0; double sumInvRow = 0.0;
        for (int g = 0; g < groups; g++) if (rowTot[g] > 0) { occRow++; sumInvRow += 1.0 / rowTot[g]; }
        int occCol = 0; double sumInvCol = 0.0;
        for (int c = 0; c < nClasses; c++) if (colTot[c] > 0) { occCol++; sumInvCol += 1.0 / colTot[c]; }
        int df = (occRow - 1) * (occCol - 1);
        if (df < 1) return 1.0;

        double g = 0.0;
        for (int b = 0; b < groups; b++) {
            if (rowTot[b] <= 0) continue;
            for (int c = 0; c < nClasses; c++) {
                double o = cell[b][c];
                if (o <= 0.0) continue;
                double e = (double) rowTot[b] * colTot[c] / n;
                if (e <= 0.0) continue;
                g += o * Math.log(o / e);
            }
        }
        g *= 2.0;
        if (!(g > 0.0)) return 1.0;

        double qWil = 1.0 + ((n * sumInvRow - 1.0) * (n * sumInvCol - 1.0)) / (6.0 * n * df);
        double gAdj = (qWil > 0.0) ? g / qWil : g;
        try {
            double p = 1.0 - new ChiSquaredDistribution(df).cumulativeProbability(gAdj);
            return Double.isNaN(p) ? 1.0 : Math.max(0.0, Math.min(1.0, p));
        } catch (RuntimeException ex) {
            return 1.0;
        }
    }

    private static Integer[] ascendingOrder(double[] p) {
        Integer[] order = new Integer[p.length];
        for (int i = 0; i < p.length; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> {
            int cmp = Double.compare(p[a], p[b]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });
        return order;
    }

    private static int clampKeep(int keep, int kMin, int kMax, int d) {
        int lo = Math.max(1, kMin);
        int hi = Math.min(d, Math.max(lo, kMax));
        return Math.max(lo, Math.min(hi, keep));
    }

    private static int[] take(Integer[] order, int keep) {
        int[] out = new int[keep];
        for (int i = 0; i < keep; i++) out[i] = order[i];
        Arrays.sort(out);
        return out;
    }
}
