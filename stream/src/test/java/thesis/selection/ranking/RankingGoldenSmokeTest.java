package thesis.selection.ranking;

import java.util.Arrays;

/**
 * Golden-value tests for the G-test p-value, the Benjamini-Hochberg selection and the
 * information-gain ranker. Every expected value was computed outside the code under test:
 * scipy.stats (chi2_contingency(lambda_="log-likelihood") for G, chi2.sf for p,
 * false_discovery_control(method="bh") for BH) and numpy plug-in mutual information with the
 * Miller-Madow correction (B-1)(C-1)/(2 n ln 2), floored at 0. Williams q is the textbook
 * q = 1 + (n*sum(1/row)-1)(n*sum(1/col)-1)/(6 n df).
 */
public class RankingGoldenSmokeTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=".repeat(70));
        System.out.println("RANKING GOLDEN SMOKE TESTS");
        System.out.println("=".repeat(70));

        testGTestAgainstScipy();
        testGTestVeryStrongNoUnderflow();
        testGTestSparseRowMerge();
        testGTestGroupMerge();
        testBenjaminiHochbergAgainstScipy();
        testBenjaminiHochbergClamping();
        testInformationGainGolden();

        System.out.println("=".repeat(70));
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        System.out.println("=".repeat(70));
        if (failed > 0) System.exit(1);
    }

    private static int[] rowTotals(int[][] t) {
        int[] r = new int[t.length];
        for (int i = 0; i < t.length; i++) for (int v : t[i]) r[i] += v;
        return r;
    }

    private static double gp(int[][] t) {
        return AdaptiveFeatureCount.gTestPValue(rowTotals(t), t, t.length, 1);
    }

    private static boolean relNear(double a, double b, double rel) {
        return Math.abs(a - b) <= rel * Math.abs(b);
    }

    private static void testGTestAgainstScipy() {
        // Every row holds >= 5 x numClasses counts, so the sparse-row merge does not apply.
        // scipy: Williams-corrected G, p = chi2.sf(G/q, df).
        int[][][] tabs = {
            {{21,25,14},{23,24,13},{20,15,25},{20,21,19},{18,21,21},{20,16,24}},              // G 11.5414 q 1.01297 df 10
            {{61,19},{58,22},{55,25},{44,36},{35,45},{20,60},{22,58},{21,59}},                // G 110.0006 q 1.00703 df 7
            {{46,19,20,15},{24,45,18,13},{19,23,43,15},{18,23,13,46},{42,19,21,18}},          // G 90.0055 q 1.01017 df 12
            {{27,13,10},{24,17,9},{21,19,10},{29,11,10},{28,15,7},{26,16,8},{29,13,8},{27,16,7},{27,16,7},{23,16,11}}, // df 18
            {{40,0,30},{20,0,50},{35,0,35},{60,0,10}},                                        // empty class column, df 3
        };
        double[] want = {0.3276816274048285, 1.3248935030571157e-20, 7.374256784037036e-14,
                0.9807704015246894, 5.7775404436651613e-11};
        boolean ok = true;
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < tabs.length; i++) {
            double got = gp(tabs[i]);
            sb.append(String.format(" %.6g/%.6g", got, want[i]));
            ok &= relNear(got, want[i], 1e-6);
        }
        report("G-test p-values equal scipy Williams-G (got/want):" + sb, ok);
    }

    private static void testGTestVeryStrongNoUnderflow() {
        // scipy: G = 214.5775, q = 1.0091513, df = 10, chi2.sf = 3.717882298256903e-40
        int[][] t = {{56,15,14},{15,56,14},{14,15,56},{55,16,14},{16,54,15},{14,16,55}};
        double got = gp(t);
        report("G-test p ~ 3.7e-40 does not underflow to 0 (got " + got + ")",
                got > 0.0 && relNear(got, 3.717882298256903e-40, 1e-6));
    }

    private static void testGTestSparseRowMerge() {
        // 12 Layer-1 bins x 3 classes, minRow = 15; rows are merged label-free in order until >= 15
        // (empty bin skipped, short tail joins the last row). numpy/scipy on the merged 5x3 table
        // {{6,7,5},{6,5,7},{8,6,4},{3,7,8},{14,5,8}}: G 8.4617, q 1.04189, df 8, p 0.4216935844655751.
        // The unmerged 12x3 table would give 0.4040395676673288, so the two are distinguishable.
        int[][] sp = {{2,4,3},{4,3,2},{1,3,5},{0,0,0},{5,2,2},{4,4,1},{4,2,3},{2,3,4},{1,4,4},{4,3,2},{3,1,5},{7,1,1}};
        double got = gp(sp);
        report("G-test sparse-row merge equals scipy on merged table (got " + got + ")",
                relNear(got, 0.4216935844655751, 1e-6) && !relNear(got, 0.4040395676673288, 1e-3));
    }

    private static void testGTestGroupMerge() {
        // 20 Layer-1 bins merged into targetBins = 5 equal groups (group = i*5/20, i.e. 4 bins each).
        // scipy on the grouped 5x2 table {{22,26},{25,23},{28,20},{26,22},{23,25}}:
        // G 1.907, q 1.012519, df 4, p 0.7571869145086516 (rows are 48 >= 10, no sparse merge).
        int[][] b = {{3,9},{6,6},{7,5},{6,6},{8,4},{5,7},{9,3},{3,9},{8,4},{8,4},{5,7},{7,5},{9,3},{5,7},{7,5},{5,7},{4,8},{7,5},{4,8},{8,4}};
        double got = AdaptiveFeatureCount.gTestPValue(rowTotals(b), b, 5, 1);
        report("G-test targetBins grouping equals scipy on grouped table (got " + got + ")",
                relNear(got, 0.7571869145086516, 1e-6));
    }

    private static final double[][] FDR_P = {
        {0.611714,0.702746,0.115222,0.000494,0.000467,0.440117,0.683725,0.536033},
        {0.448746,0.848943,7.9e-05,0.000328,0.000374,0.000801,0.143042,0.080926,0.964353,0.584296,0.622074,0.012041},
        {0.950679,0.00072,0.000344,0.675684,0.000948,0.000751,0.000361,0.87142,0.392819,0.544228,0.016483,0.560941,0.665065,0.818738,0.117981,0.633924,0.45047,0.479845,0.331789,0.000274},
        {0.734841,0.0002,0.499109,0.565099,0.000999,0.000626,0.241893,7.4e-05,0.810023,0.689834,0.90832,0.99521,0.870948,0.741332,0.00026},
    };
    private static final double[] FDR_Q = {0.05, 0.05, 0.05, 0.2};
    // scipy.stats.false_discovery_control(p, method="bh") <= q  ->  rejected indices
    private static final int[][] FDR_WANT = {{3,4},{2,3,4,5,11},{1,2,4,5,6,10,19},{1,4,5,7,14}};

    private static void testBenjaminiHochbergAgainstScipy() {
        boolean ok = true;
        for (int i = 0; i < FDR_P.length; i++) {
            int[] got = AdaptiveFeatureCount.selectByFDR(FDR_P[i], FDR_Q[i], 1, FDR_P[i].length);
            boolean same = Arrays.equals(got, FDR_WANT[i]);
            if (!same) System.out.println("    case " + i + ": got " + Arrays.toString(got)
                    + " want " + Arrays.toString(FDR_WANT[i]));
            ok &= same;
        }
        report("selectByFDR equals scipy false_discovery_control BH set on 4 p vectors", ok);
    }

    private static void testBenjaminiHochbergClamping() {
        // kMax=3 on case 2 (7 rejected): the 3 smallest p-values are 0.000274 (19), 0.000344 (2), 0.000361 (6).
        int[] hi = AdaptiveFeatureCount.selectByFDR(FDR_P[2], 0.05, 1, 3);
        // kMin=3 on case 0 (2 rejected {3,4}): the next smallest p is 0.115222 (index 2).
        int[] lo = AdaptiveFeatureCount.selectByFDR(FDR_P[0], 0.05, 3, 8);
        report("selectByFDR kMax/kMin clamping (hi " + Arrays.toString(hi) + ", lo " + Arrays.toString(lo) + ")",
                Arrays.equals(hi, new int[]{2, 6, 19}) && Arrays.equals(lo, new int[]{2, 3, 4}));
    }

    private static void testInformationGainGolden() {
        // numpy: plug-in MI (bits) - (B-1)(C-1)/(2 n ln 2), floored at 0 (B, C occupied bins/classes).
        int[][][] tabs = {
            {{13,12},{16,9},{14,11},{11,14},{11,14},{15,10},{6,19},{15,10}},                       // 0.01877660617876465
            {{40,5},{30,10},{20,20},{10,30},{5,40},{0,0},{0,0},{0,0}},                             // 0.2710433801508729
            {{30,10,5},{5,30,10},{10,5,30},{8,8,8},{0,0,0},{2,2,2},{20,5,5},{3,25,3}},             // 0.3040315548259659
            {{100,0},{0,100},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0}},                                 // 0.9963932623977776
            {{13,12},{12,13},{12,13},{13,12},{12,12},{13,13},{12,13},{13,12}},                     // plug-in 0.00087 < bias 0.0252 -> 0
        };
        double[] want = {0.01877660617876465, 0.2710433801508729, 0.3040315548259659, 0.9963932623977776, 0.0};
        boolean ok = true;
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < tabs.length; i++) {
            int nc = tabs[i][0].length;
            InformationGainRanker r = new InformationGainRanker(1, 8, nc);
            r.setFeatureCounts(0, tabs[i]);
            double got = r.getFeatureScores()[0];
            sb.append(String.format(" %.6f/%.6f", got, want[i]));
            ok &= Math.abs(got - want[i]) < 1e-9;
        }
        report("InformationGainRanker equals numpy Miller-Madow MI (got/want):" + sb, ok);
    }

    private static void report(String name, boolean ok) {
        if (ok) { passed++; System.out.println("  [PASSED] " + name); }
        else    { failed++; System.out.println("  [FAILED] " + name); }
    }
}
