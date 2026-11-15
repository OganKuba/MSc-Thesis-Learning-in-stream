package thesis.selection.ranking;

import org.apache.commons.math3.distribution.ChiSquaredDistribution;

import java.util.Arrays;

/** Data-driven feature count: G-test p-values on Layer-1 histograms + Benjamini-Hochberg FDR. */
public final class AdaptiveFeatureCount {

    private AdaptiveFeatureCount() {}

    /** Sorted indices passing BH at level q, clamped to [kMin, kMax]; never empty. */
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
     * BH with hysteresis: new features must pass level q, active ones stay while they pass qKeep >= q.
     * Damps selection-width churn (each width change forces a model rebuild).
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
        // Clamp the size to [kMin, kMax]: add the smallest p-values, drop the largest.
        Integer[] order = ascendingOrder(p);
        int lo = Math.max(1, kMin);
        int hi = Math.min(d, Math.max(lo, kMax));
        for (int i = 0; i < d && n < lo; i++) {
            int f = order[i];
            if (!keep[f]) { keep[f] = true; n++; }
        }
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
     * Williams-corrected G-test p-value of feature-vs-class independence on label-free equal-width
     * bins merged into at most {@code targetBins} groups; 1.0 below {@code minSamples}.
     */
    public static double gTestPValue(int[] binTotals, int[][] binClass, int targetBins, int minSamples) {
        int b1 = binTotals.length;
        if (b1 == 0 || binClass.length == 0) return 1.0;
        int nClasses = binClass[0].length;
        int groups = Math.max(2, Math.min(targetBins, b1));

        // 1. Merge the Layer 1 bins into `groups` equal-size groups (no class information used).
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

        // 2. Degrees of freedom from the occupied rows and columns only.
        long[] colTot = new long[nClasses];
        for (int g = 0; g < groups; g++)
            for (int c = 0; c < nClasses; c++) colTot[c] += cell[g][c];

        int occRow = 0; double sumInvRow = 0.0;
        for (int g = 0; g < groups; g++) if (rowTot[g] > 0) { occRow++; sumInvRow += 1.0 / rowTot[g]; }
        int occCol = 0; double sumInvCol = 0.0;
        for (int c = 0; c < nClasses; c++) if (colTot[c] > 0) { occCol++; sumInvCol += 1.0 / colTot[c]; }
        int df = (occRow - 1) * (occCol - 1);
        if (df < 1) return 1.0;

        // 3. G = 2 * sum O ln(O / E), Williams-corrected, against chi-squared(df).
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
