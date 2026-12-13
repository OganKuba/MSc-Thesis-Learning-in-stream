package thesis.selection.ranking;

import org.apache.commons.math3.special.Gamma;

import java.util.Arrays;

/**
 * Data-driven feature count: G-test p-values on Layer-1 histograms + Benjamini-Hochberg FDR.
 * A NaN p-value marks a feature that was not tested (too few samples, e.g. right after its
 * counts were decayed): it does not count as a test in BH, is never added for its p-value, and
 * keeps its current status under hysteresis. Missing data is not evidence of irrelevance.
 */
public final class AdaptiveFeatureCount {

    private AdaptiveFeatureCount() {}

    /**
     * Sorted indices passing BH at level q among the tested (non-NaN) features, clamped to
     * [kMin, kMax]; never empty (untested features fill the floor only after all tested ones).
     */
    public static int[] selectByFDR(double[] p, double q, int kMin, int kMax) {
        return clamp(bhMask(p, q), p, kMin, kMax);
    }

    /**
     * BH with hysteresis: new features must pass level q, active ones stay while they pass qKeep >= q.
     * Damps selection-width churn (each width change forces a model rebuild). The kMin floor is
     * applied only to the final set, so no feature enters at q without passing it.
     */
    public static int[] selectByFDRHysteresis(double[] p, double q, double qKeep,
                                              int[] current, int kMin, int kMax) {
        int d = p.length;
        boolean[] keep = bhMask(p, q);
        boolean[] loose = bhMask(p, Math.min(1.0, qKeep));
        if (current != null) {
            for (int f : current) if (f >= 0 && f < d && (loose[f] || Double.isNaN(p[f]))) keep[f] = true;
        }
        return clamp(keep, p, kMin, kMax);
    }

    /**
     * BH step-up at level q over the m tested features: marks those with the imax smallest
     * p-values. NaN p-values sort last and are not counted in m.
     */
    private static boolean[] bhMask(double[] p, double q) {
        int d = p.length;
        int m = 0;
        for (double v : p) if (!Double.isNaN(v)) m++;
        Integer[] order = ascendingOrder(p);
        int imax = 0;
        for (int rank = 1; rank <= m; rank++) {
            if (p[order[rank - 1]] <= (rank / (double) m) * q) imax = rank;
        }
        boolean[] marked = new boolean[d];
        for (int i = 0; i < imax; i++) marked[order[i]] = true;
        return marked;
    }

    /**
     * Clamps the marked set to [kMin, kMax] (kMin at least 1): adds the smallest p-values, drops
     * the largest. Returns sorted indices.
     */
    private static int[] clamp(boolean[] keep, double[] p, int kMin, int kMax) {
        int d = p.length;
        int n = 0;
        for (boolean k : keep) if (k) n++;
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
        return out;
    }

    /**
     * Williams-corrected G-test p-value of feature-vs-class independence on label-free equal-width
     * bins merged into at most {@code targetBins} groups, neighbouring groups then merged until each
     * row has at least 5 x (number of classes) rows; NaN (not tested) below {@code minSamples}.
     */
    public static double gTestPValue(int[] binTotals, int[][] binClass, int targetBins, int minSamples) {
        int b1 = binTotals.length;
        if (b1 == 0 || binClass.length == 0) return Double.NaN;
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
        if (n < minSamples) return Double.NaN;

        // 1b. Merge neighbouring groups (still label-free) until every row holds at least 5 per
        // class column: on short windows sparse rows make the Williams-corrected G far too
        // conservative (e.g. 200 rows, 10 classes).
        int minRow = 5 * nClasses;
        long[] mTot = new long[groups];
        long[][] mCell = new long[groups][nClasses];
        int rows = 0;
        long accTot = 0;
        long[] acc = new long[nClasses];
        for (int g = 0; g < groups; g++) {
            if (rowTot[g] == 0) continue;
            accTot += rowTot[g];
            for (int c = 0; c < nClasses; c++) acc[c] += cell[g][c];
            if (accTot >= minRow) {
                mTot[rows] = accTot;
                System.arraycopy(acc, 0, mCell[rows], 0, nClasses);
                rows++;
                accTot = 0;
                acc = new long[nClasses];
            }
        }
        if (accTot > 0) {   // a short tail joins the last row (or is the only row)
            int r = rows > 0 ? rows - 1 : rows++;
            mTot[r] += accTot;
            for (int c = 0; c < nClasses; c++) mCell[r][c] += acc[c];
        }
        groups = rows;
        rowTot = mTot;
        cell = mCell;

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
            // Upper tail directly (chi2 survival = Q(df/2, x/2)); 1 - cdf underflows to 0 for strong features.
            double p = Gamma.regularizedGammaQ(df / 2.0, gAdj / 2.0);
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
}
