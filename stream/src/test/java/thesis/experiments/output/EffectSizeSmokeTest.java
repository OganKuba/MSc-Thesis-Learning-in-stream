package thesis.experiments.output;

/** Matched-pairs rank-biserial correlation used as the Wilcoxon effect size. */
public class EffectSizeSmokeTest {

    private static int passed = 0, failed = 0;

    private static void check(String name, double got, double expected) {
        boolean ok = Double.isNaN(expected) ? Double.isNaN(got) : Math.abs(got - expected) < 1e-12;
        if (ok) passed++; else failed++;
        System.out.printf("  [%s] %s (got %.6f, expected %.6f)%n", ok ? "PASSED" : "FAILED", name, got, expected);
    }

    public static void main(String[] args) {
        // differences 1, 2, -3, 4: ranks 1..4, T+ = 7, T- = 3, r = 0.4
        check("mixed signs", BlockStatisticalAnalysis.computeRankBiserial(
                new double[]{1, 2, 0, 4}, new double[]{0, 0, 3, 0}), 0.4);
        // all positive -> 1, zeros dropped
        check("all positive with a zero difference", BlockStatisticalAnalysis.computeRankBiserial(
                new double[]{1, 2, 3}, new double[]{0, 2, 1}), 1.0);
        // tied magnitudes 1, -1, 2: ranks 1.5, 1.5, 3 -> T+ = 4.5, T- = 1.5, r = 0.5
        check("tied magnitudes", BlockStatisticalAnalysis.computeRankBiserial(
                new double[]{1, 0, 2}, new double[]{0, 1, 0}), 0.5);
        // a large loss outweighs several small wins: d = 0.1, 0.1, 0.1, -5 -> T+ = 6, T- = 4, r = 0.2
        check("magnitude matters (sign count would give 0.5)", BlockStatisticalAnalysis.computeRankBiserial(
                new double[]{0.1, 0.1, 0.1, 0}, new double[]{0, 0, 0, 5}), 0.2);
        check("no non-zero difference", BlockStatisticalAnalysis.computeRankBiserial(
                new double[]{1, 2}, new double[]{1, 2}), Double.NaN);
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        if (failed > 0) System.exit(1);
    }
}
