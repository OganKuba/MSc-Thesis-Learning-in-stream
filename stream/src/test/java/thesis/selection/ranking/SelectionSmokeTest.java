package thesis.selection.ranking;

import java.util.Arrays;
import java.util.Random;

/** InformationGainRanker: IG from (bin, class) counts. */
public class SelectionSmokeTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=".repeat(70));
        System.out.println("INFORMATION GAIN RANKER SMOKE TESTS");
        System.out.println("=".repeat(70));

        testKnownValues();
        testShortWindowNoiseIsCorrected();
        testNoiseNearZeroInformativeHigh();
        testEmptyBinsDoNotInflateScore();
        testRareClassStaysFinite();
        testIsReadyAtFiftySamples();
        testSetFeatureCountsReplacesAndValidates();

        System.out.println("=".repeat(70));
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        System.out.println("=".repeat(70));
        if (failed > 0) System.exit(1);
    }

    /** Counts [bin][class] of n samples drawn by {@code binOf(class, rnd)}. */
    interface BinOf { int bin(int cls, Random r); }

    private static int[][] counts(int bins, int classes, int n, long seed, BinOf binOf, double[] classP) {
        Random r = new Random(seed);
        int[][] c = new int[bins][classes];
        for (int i = 0; i < n; i++) {
            double u = r.nextDouble();
            int cls = 0;
            double acc = classP[0];
            while (u > acc && cls < classes - 1) acc += classP[++cls];
            c[binOf.bin(cls, r)][cls]++;
        }
        return c;
    }

    private static void testKnownValues() {
        InformationGainRanker r = new InformationGainRanker(2, 2, 2);
        r.setFeatureCounts(0, new int[][]{{50, 0}, {0, 50}});    // the bin decides the class: 1 bit
        r.setFeatureCounts(1, new int[][]{{25, 25}, {25, 25}});  // independent: 0 bits
        double[] s = r.getFeatureScores();
        // Miller-Madow: 1 bit minus (2-1)(2-1) / (2 * 100 * ln 2).
        double expected = 1.0 - 1.0 / (2.0 * 100 * Math.log(2.0));
        report("IG = 1 bit (minus the Miller-Madow bias) for a perfect split, 0 for independence (s="
                        + Arrays.toString(s) + ")",
                Math.abs(s[0] - expected) < 1e-12 && s[1] == 0.0);
    }

    /** 200 rows, 8 bins, 5 classes, no dependence: the plug-in IG averages ~0.1 bit, corrected ~0. */
    private static void testShortWindowNoiseIsCorrected() {
        int reps = 200;
        double sum = 0.0;
        java.util.Random rnd = new java.util.Random(11);
        for (int t = 0; t < reps; t++) {
            int[][] c = new int[8][5];
            for (int i = 0; i < 200; i++) c[rnd.nextInt(8)][rnd.nextInt(5)]++;
            InformationGainRanker r = new InformationGainRanker(1, 8, 5);
            r.setFeatureCounts(0, c);
            sum += r.getFeatureScores()[0];
        }
        double mean = sum / reps;
        report("noise IG on 200 rows is ~0 after Miller-Madow (mean=" + mean + ")", mean < 0.03);
    }

    private static void testNoiseNearZeroInformativeHigh() {
        InformationGainRanker r = new InformationGainRanker(2, 4, 2);
        double[] half = {0.5, 0.5};
        r.setFeatureCounts(0, counts(4, 2, 5000, 1, (c, rnd) -> c == 0 ? rnd.nextInt(2) : 2 + rnd.nextInt(2), half));
        r.setFeatureCounts(1, counts(4, 2, 5000, 2, (c, rnd) -> rnd.nextInt(4), half));
        double[] s = r.getFeatureScores();
        report("IG high for an informative feature, ~0 for noise (s=" + Arrays.toString(s) + ")",
                s[0] > 0.9 && s[1] < 0.02);
    }

    private static void testEmptyBinsDoNotInflateScore() {
        InformationGainRanker r = new InformationGainRanker(2, 8, 2);
        double[] half = {0.5, 0.5};
        r.setFeatureCounts(0, counts(8, 2, 2000, 3, (c, rnd) -> c == 0 ? 0 : 7, half));
        r.setFeatureCounts(1, counts(8, 2, 2000, 4, (c, rnd) -> rnd.nextInt(2), half));
        double[] s = r.getFeatureScores();
        report("empty bins do not inflate IG (s=" + Arrays.toString(s) + ")", s[0] > s[1] + 0.05);
    }

    private static void testRareClassStaysFinite() {
        InformationGainRanker r = new InformationGainRanker(1, 4, 3);
        r.setFeatureCounts(0, counts(4, 3, 5000, 5, (c, rnd) -> c == 0 ? 0 : (c == 1 ? 3 : 1), new double[]{0.495, 0.495, 0.01}));
        double v = r.getFeatureScores()[0];
        report("a rare class gives a finite, non-negative IG (s=" + v + ")", Double.isFinite(v) && v >= 0.0);
    }

    private static void testIsReadyAtFiftySamples() {
        InformationGainRanker r = new InformationGainRanker(2, 2, 2);
        r.setFeatureCounts(0, new int[][]{{25, 25}, {0, 0}});
        r.setFeatureCounts(1, new int[][]{{24, 25}, {0, 0}});
        boolean before = r.isReady();
        r.setFeatureCounts(1, new int[][]{{25, 25}, {0, 0}});
        report("isReady once every feature has 50 samples", !before && r.isReady());
    }

    private static void testSetFeatureCountsReplacesAndValidates() {
        InformationGainRanker r = new InformationGainRanker(1, 2, 2);
        r.setFeatureCounts(0, new int[][]{{50, 0}, {0, 50}});
        r.setFeatureCounts(0, new int[][]{{25, 25}, {25, 25}});   // replaces, does not add
        boolean replaced = r.getFeatureScores()[0] == 0.0;
        boolean t1 = false, t2 = false;
        try { r.setFeatureCounts(0, new int[3][2]); } catch (IllegalArgumentException e) { t1 = true; }
        try { r.setFeatureCounts(0, new int[2][3]); } catch (IllegalArgumentException e) { t2 = true; }
        report("setFeatureCounts replaces the table and checks its shape", replaced && t1 && t2);
    }

    private static void report(String name, boolean ok) {
        if (ok) { passed++; System.out.println("  [PASSED] " + name); }
        else    { failed++; System.out.println("  [FAILED] " + name); }
    }
}
