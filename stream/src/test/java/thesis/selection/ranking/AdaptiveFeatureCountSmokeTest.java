package thesis.selection.ranking;

import java.util.Arrays;
import java.util.Random;

/**
 * Standalone sanity check for the adaptive feature-count foundation (G-test p-values + BH-FDR / HCT
 * / n_eff). Builds a controlled stream with 2 informative features (bin correlated with class) and
 * several pure-noise features, then verifies the count rules recover the informative ones.
 * Run: java -cp <cp> thesis.selection.AdaptiveFeatureCountSmokeTest
 */
public class AdaptiveFeatureCountSmokeTest {

    public static void main(String[] args) {
        int d = 6, bins = 8, classes = 2, n = 4000;
        int[][][] cnt = new int[d][bins][classes];
        Random rng = new Random(1);
        for (int i = 0; i < n; i++) {
            int y = rng.nextInt(2);
            int[] x = new int[d];
            // feature 0: strongly informative (bins 0..2 -> class0, bins 5..7 -> class1)
            x[0] = (y == 0) ? rng.nextInt(3) : 5 + rng.nextInt(3);
            // feature 1: moderately informative (80% separated)
            x[1] = (y == 0)
                    ? (rng.nextDouble() < 0.8 ? rng.nextInt(4) : 4 + rng.nextInt(4))
                    : (rng.nextDouble() < 0.8 ? 4 + rng.nextInt(4) : rng.nextInt(4));
            // features 2..5: pure noise, independent of class
            for (int f = 2; f < d; f++) x[f] = rng.nextInt(bins);
            for (int f = 0; f < d; f++) cnt[f][x[f]][y]++;
        }

        double[] p = new double[d];   // the G-test on each feature's table, unmerged
        InformationGainRanker r = new InformationGainRanker(d, bins, classes);
        for (int f = 0; f < d; f++) {
            int[] tot = new int[bins];
            for (int b = 0; b < bins; b++) for (int c = 0; c < classes; c++) tot[b] += cnt[f][b][c];
            p[f] = AdaptiveFeatureCount.gTestPValue(tot, cnt[f], bins, 200);
            r.setFeatureCounts(f, cnt[f]);
        }
        double[] ig = r.getFeatureScores();
        System.out.println("IG scores : " + fmt(ig));
        System.out.println("p-values  : " + fmt(p));

        int[] fdr = AdaptiveFeatureCount.selectByFDR(p, 0.10, 1, d);

        System.out.println("FDR (q=0.10) selected : " + Arrays.toString(fdr) + "   expected ~ [0, 1]");

        boolean ok = contains(fdr, 0) && contains(fdr, 1) && !contains(fdr, 2)
                && !contains(fdr, 3) && !contains(fdr, 4) && !contains(fdr, 5);
        System.out.println(ok ? "SMOKE PASS: FDR recovered exactly the 2 informative features"
                              : "SMOKE FAIL: unexpected FDR selection");
        if (!ok) System.exit(1);

        // Hysteresis: nothing passes q = 0.05; feature 2 is selected and passes 2q, so it stays.
        // Feature 0 also passes 2q but is not selected, so it must not enter.
        int[] hyst = AdaptiveFeatureCount.selectByFDRHysteresis(
                new double[]{0.03, 0.9, 0.04, 0.9}, 0.05, 0.10, new int[]{2}, 1, 4);
        boolean hystOk = Arrays.equals(hyst, new int[]{2});
        System.out.println(hystOk ? "SMOKE PASS: hysteresis adds no feature that failed q (got " + Arrays.toString(hyst) + ")"
                                  : "SMOKE FAIL: hysteresis added a feature that failed q (got " + Arrays.toString(hyst) + ")");
        if (!hystOk) System.exit(1);

        // Untested features (NaN p): not counted in BH, kept if selected, not added otherwise.
        int[] bh = AdaptiveFeatureCount.selectByFDR(new double[]{0.02, 0.03, Double.NaN, Double.NaN}, 0.05, 1, 4);
        int[] keep = AdaptiveFeatureCount.selectByFDRHysteresis(
                new double[]{0.5, Double.NaN, 0.5, Double.NaN}, 0.05, 0.10, new int[]{1, 2}, 1, 4);
        double low = AdaptiveFeatureCount.gTestPValue(new int[]{10, 10}, new int[][]{{9, 1}, {1, 9}}, 2, 200);
        boolean nanOk = Arrays.equals(bh, new int[]{0, 1}) && Arrays.equals(keep, new int[]{1}) && Double.isNaN(low);
        System.out.println((nanOk ? "SMOKE PASS" : "SMOKE FAIL") + ": untested features (bh=" + Arrays.toString(bh)
                + ", hysteresis=" + Arrays.toString(keep) + ", p below minSamples=" + low + ")");
        if (!nanOk) System.exit(1);

        // Sparse rows are merged with neighbours until each holds >= 5 x classes (10 here): the
        // 8-row table with four rows of 3 equals the 5-row table with those four rows summed.
        int[][] sparse = {{25, 5}, {1, 2}, {2, 1}, {1, 2}, {2, 1}, {10, 20}, {15, 15}, {5, 25}};
        int[] sparseTot = new int[8];
        for (int b = 0; b < 8; b++) sparseTot[b] = sparse[b][0] + sparse[b][1];
        int[][] merged = {{25, 5}, {6, 6}, {10, 20}, {15, 15}, {5, 25}};
        int[] mergedTot = {30, 12, 30, 30, 30};
        double pSparse = AdaptiveFeatureCount.gTestPValue(sparseTot, sparse, 8, 1);
        double pMerged = AdaptiveFeatureCount.gTestPValue(mergedTot, merged, 5, 1);
        boolean mergeOk = Math.abs(pSparse - pMerged) < 1e-15;
        System.out.println((mergeOk ? "SMOKE PASS" : "SMOKE FAIL") + ": sparse rows merged (p=" + pSparse
                + " vs " + pMerged + ")");
        if (!mergeOk) System.exit(1);
    }

    private static boolean contains(int[] a, int v) {
        for (int x : a) if (x == v) return true;
        return false;
    }

    private static String fmt(double[] a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(String.format("%.4g", a[i]));
        }
        return sb.append("]").toString();
    }
}
