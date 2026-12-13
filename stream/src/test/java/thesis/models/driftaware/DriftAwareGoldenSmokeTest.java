package thesis.models.driftaware;

import moa.classifiers.core.driftdetection.ADWIN;
import moa.classifiers.core.driftdetection.ADWINChangeDetector;

import java.util.Arrays;
import java.util.Random;

/**
 * Golden tests for the drift-aware ensembles' building blocks.
 * 1. WeightedSubspaceSampler: Efraimidis-Spirakis (2006) theory says a size-1 weighted sample picks
 *    item i with probability w_i / sum(w); checked by a chi-square goodness of fit with the critical
 *    value from scipy.stats.chi2.isf(1e-3, df). Size-k samples never repeat an index.
 * 2. The intrinsic ADWIN rule of DriftAwareEnsemble (private errorRose: ADWIN cut AND the estimate
 *    rose) against MOA's own ADWINChangeDetector (same rule in MOA) on error sequences that only
 *    drop, plus a rising control sequence. The private method is not callable, so the rule is
 *    replicated here on MOA's ADWIN (the ensemble's tree-error stream is not controllable).
 */
public class DriftAwareGoldenSmokeTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=".repeat(70));
        System.out.println("DRIFT-AWARE GOLDEN SMOKE TESTS");
        System.out.println("=".repeat(70));
        testSizeOneInclusionFrequencies();
        testSizeOneWithExclusionAndZeroWeight();
        testNoRepeatedIndices();
        testAdwinRuleIgnoresErrorDrops();
        testAdwinRuleFiresOnErrorRise();
        System.out.println("=".repeat(70));
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        System.out.println("=".repeat(70));
        if (failed > 0) System.exit(1);
    }

    private static void testSizeOneInclusionFrequencies() {
        double[] w = {1, 2, 3, 4};
        int draws = 40000;
        int[] cnt = new int[4];
        Random rng = new Random(20261121L);
        for (int i = 0; i < draws; i++) cnt[WeightedSubspaceSampler.sample(w, 1, rng, null)[0]]++;
        double chi = 0.0;
        for (int i = 0; i < 4; i++) {
            double e = draws * w[i] / 10.0;
            chi += (cnt[i] - e) * (cnt[i] - e) / e;
        }
        // scipy.stats.chi2.isf(1e-3, df=3) = 16.26623619623813
        report("size-1 inclusion frequencies ~ w/sum (counts " + Arrays.toString(cnt) + ", chi2=" + chi
                + " < 16.266)", chi < 16.26623619623813);
    }

    private static void testSizeOneWithExclusionAndZeroWeight() {
        // Weights {5, 0, 3, 2, 10}; index 4 excluded, index 1 has weight 0: eligible {0,2,3} with
        // probabilities 0.5, 0.3, 0.2. scipy.stats.chi2.isf(1e-3, df=2) = 13.815510557964274.
        double[] w = {5, 0, 3, 2, 10};
        int draws = 30000;
        int[] cnt = new int[5];
        Random rng = new Random(77L);
        for (int i = 0; i < draws; i++) cnt[WeightedSubspaceSampler.sample(w, 1, rng, java.util.Set.of(4))[0]]++;
        double[] p = {0.5, 0, 0.3, 0.2, 0};
        double chi = 0.0;
        for (int i : new int[]{0, 2, 3}) {
            double e = draws * p[i];
            chi += (cnt[i] - e) * (cnt[i] - e) / e;
        }
        report("size-1 with excluded/zero-weight items (counts " + Arrays.toString(cnt) + ", chi2=" + chi + ")",
                cnt[1] == 0 && cnt[4] == 0 && chi < 13.815510557964274);
    }

    private static void testNoRepeatedIndices() {
        Random rng = new Random(5L);
        double[] w = {0.1, 5, 2, 0.5, 9, 1, 3, 0.01};
        boolean ok = true;
        for (int k = 1; k <= 8 && ok; k++) {
            for (int rep = 0; rep < 2000 && ok; rep++) {
                int[] s = WeightedSubspaceSampler.sample(w, k, rng, null);
                ok = s.length == k;
                for (int i = 1; i < s.length && ok; i++) ok = s[i] > s[i - 1] && s[i] < w.length;
                if (s.length > 0) ok &= s[0] >= 0;
            }
        }
        report("size-k samples (k=1..8) have k distinct ascending in-range indices", ok);
    }

    /** DriftAwareEnsemble.errorRose: ADWIN cut its window AND the estimated error went up. */
    private static boolean ensembleRule(ADWIN adwin, int err) {
        double before = adwin.getEstimation();
        return adwin.setInput(err) && adwin.getEstimation() > before;
    }

    private static int[] bernoulliSequence(long seed, int[] lens, double[] rates) {
        Random r = new Random(seed);
        int n = 0;
        for (int l : lens) n += l;
        int[] e = new int[n];
        int pos = 0;
        for (int s = 0; s < lens.length; s++)
            for (int i = 0; i < lens[s]; i++) e[pos++] = r.nextDouble() < rates[s] ? 1 : 0;
        return e;
    }

    private static void testAdwinRuleIgnoresErrorDrops() {
        double[] deltas = {0.002, 0.01, 1e-5};
        int[][] seqs = {
            bernoulliSequence(1, new int[]{1500, 1500}, new double[]{0.5, 0.05}),   // 0.5 -> 0.05
            bernoulliSequence(2, new int[]{1000, 1000, 1000}, new double[]{0.6, 0.3, 0.05}),
            bernoulliSequence(3, new int[]{800, 2000}, new double[]{1.0, 0.0}),     // all errors, then none
        };
        boolean ok = true;
        StringBuilder sb = new StringBuilder();
        int adwinCuts = 0;
        for (double delta : deltas) {
            for (int[] seq : seqs) {
                ADWIN a = new ADWIN(delta);
                ADWINChangeDetector moa = new ADWINChangeDetector();
                moa.deltaAdwinOption.setValue(delta);
                moa.prepareForUse();
                moa.resetLearning();
                int rule = 0, moaChanges = 0, cuts = 0;
                for (int e : seq) {
                    double before = a.getEstimation();
                    boolean cut = a.setInput(e);
                    if (cut) cuts++;
                    if (cut && a.getEstimation() > before) rule++;
                    moa.input(e);
                    if (moa.getChange()) moaChanges++;
                }
                adwinCuts += cuts;
                ok &= rule == 0 && moaChanges == 0;
                sb.append(" ").append(rule).append("/").append(moaChanges);
            }
        }
        // Sanity: ADWIN itself did detect the drops (cut its window), so the rule is not trivially silent.
        report("ADWIN rule never fires on drop-only error sequences, MOA ADWINChangeDetector agrees"
                + " (rule/MOA changes per case:" + sb + "; raw ADWIN cuts " + adwinCuts + " > 0)",
                ok && adwinCuts > 0);
    }

    private static void testAdwinRuleFiresOnErrorRise() {
        int[] seq = bernoulliSequence(4, new int[]{1500, 1500}, new double[]{0.05, 0.5});
        ADWIN a = new ADWIN(0.002);
        ADWINChangeDetector moa = new ADWINChangeDetector();
        moa.deltaAdwinOption.setValue(0.002);
        moa.prepareForUse();
        moa.resetLearning();
        int rule = 0, moaChanges = 0;
        for (int e : seq) {
            if (ensembleRule(a, e)) rule++;
            moa.input(e);
            if (moa.getChange()) moaChanges++;
        }
        report("control: both fire on a 0.05 -> 0.5 error rise (rule " + rule + ", MOA " + moaChanges + ")",
                rule > 0 && moaChanges > 0 && rule == moaChanges);
    }

    private static void report(String name, boolean ok) {
        if (ok) { passed++; System.out.println("  [PASSED] " + name); }
        else    { failed++; System.out.println("  [FAILED] " + name); }
    }
}
