package thesis.stream;

import com.yahoo.labs.samoa.instances.Instance;
import moa.streams.InstanceStream;

import java.util.ArrayList;
import java.util.List;

/**
 * Checks where the concept actually changes in the SEA, STAGGER and LED streams (EXP-2, GEN-2).
 *
 * <p>For every window the concept that best explains the labels is identified from the known
 * generator functions. The window starts at which that concept changes must match the configured
 * drift positions, and the concepts must follow the configured cycle.
 */
public class DriftPositionSmokeTest {

    private static final int WINDOW = 500;
    private static int passed = 0, failed = 0;

    // SEA (MOA): class 1 when x0 + x1 > threshold; thresholds of functions 1..4.
    private static final double[] SEA_THRESHOLDS = {8, 9, 7, 9.5};

    private static int seaLabel(Instance x, int f) {
        return x.value(0) + x.value(1) > SEA_THRESHOLDS[f] ? 1 : 0;
    }

    // STAGGER: size {small, medium, large}, color {red, blue, green}, shape {circle, square, triangle}.
    private static int staggerLabel(Instance x, int f) {
        int size = (int) x.value(0), color = (int) x.value(1), shape = (int) x.value(2);
        return switch (f) {
            case 0 -> (size == 0 && color == 0) ? 1 : 0;
            case 1 -> (color == 2 || shape == 0) ? 1 : 0;
            default -> (size == 1 || size == 2) ? 1 : 0;
        };
    }

    // LED segments (a..g) of digits 0..9 in MOA's LEDGenerator.
    private static final int[][] LED_SEGMENTS = {
            {1,1,1,0,1,1,1}, {0,0,1,0,0,1,0}, {1,0,1,1,1,0,1}, {1,0,1,1,0,1,1}, {0,1,1,1,0,1,0},
            {1,1,0,1,0,1,1}, {1,1,0,1,1,1,1}, {1,0,1,0,0,1,0}, {1,1,1,1,1,1,1}, {1,1,1,1,0,1,1}};
    private static final int LED_DRIFT_ATTRS = 4;

    /** Digit nearest (Hamming) to the segments read from their positions under concept f (0 = plain, 1 = swapped). */
    private static int ledLabel(Instance x, int f) {
        int best = 0, bestDist = Integer.MAX_VALUE;
        for (int digit = 0; digit < 10; digit++) {
            int dist = 0;
            for (int seg = 0; seg < 7; seg++) {
                int pos = (f == 1 && seg < LED_DRIFT_ATTRS) ? 7 + seg : seg;
                if ((x.value(pos) > 0.5 ? 1 : 0) != LED_SEGMENTS[digit][seg]) dist++;
            }
            if (dist < bestDist) { bestDist = dist; best = digit; }
        }
        return best;
    }

    @FunctionalInterface
    private interface Labeler { int label(Instance x, int function); }

    /**
     * Returns [windowStart, function] for each change of the best-fitting concept. A change counts
     * only when the new concept also fits the next window, so a single noisy window (SEA thresholds
     * are close and labels carry 10% noise) is not reported as a drift.
     */
    private static List<long[]> conceptChanges(InstanceStream s, int n, int numFunctions, Labeler lab) {
        List<Integer> best = new ArrayList<>();
        int[] agree = new int[numFunctions];
        for (int i = 0; i < n && s.hasMoreInstances(); i++) {
            Instance x = s.nextInstance().getData();
            int y = (int) x.classValue();
            for (int f = 0; f < numFunctions; f++) if (lab.label(x, f) == y) agree[f]++;
            if ((i + 1) % WINDOW == 0) {
                int b = 0;
                for (int f = 1; f < numFunctions; f++) if (agree[f] > agree[b]) b = f;
                best.add(b);
                agree = new int[numFunctions];
            }
        }
        List<long[]> out = new ArrayList<>();
        int current = -1;
        for (int w = 0; w < best.size(); w++) {
            int b = best.get(w);
            boolean stable = w + 1 >= best.size() || best.get(w + 1) == b;
            if (b != current && stable) {
                out.add(new long[]{(long) w * WINDOW, b + 1});
                current = b;
            }
        }
        return out;
    }

    /**
     * expectedPositions are drift centres; the detected window start must lie within tolerance.
     * expectedFunctions has one more entry than expectedPositions (the initial concept).
     */
    private static void check(String name, InstanceStream s, int n, int numFunctions, Labeler lab,
                              long[] expectedPositions, int[] expectedFunctions, long tolerance) {
        List<long[]> changes = conceptChanges(s, n, numFunctions, lab);
        StringBuilder got = new StringBuilder();
        for (long[] c : changes) got.append(c[0]).append(":f").append(c[1]).append(' ');
        boolean ok = changes.size() == expectedFunctions.length;
        for (int i = 0; ok && i < changes.size(); i++) {
            if (changes.get(i)[1] != expectedFunctions[i]) ok = false;
            if (i > 0 && Math.abs(changes.get(i)[0] - expectedPositions[i - 1]) > tolerance) ok = false;
        }
        if (ok) passed++; else failed++;
        System.out.printf("  %-34s %s  changes: %s%n", name, ok ? "PASS" : "FAIL", got.toString().trim());
    }

    private static int[] cycle(int numDrifts, int numFunctions) {
        int[] f = new int[numDrifts + 1];
        for (int i = 0; i <= numDrifts; i++) f[i] = (i % numFunctions) + 1;
        return f;
    }

    /** Among rows where functions 1 and 2 disagree, the share labelled as function 2 (noise-corrected). */
    private static double function2Share(InstanceStream s, int from, int to) {
        int f2 = 0, total = 0;
        for (int i = 0; i < to && s.hasMoreInstances(); i++) {
            Instance x = s.nextInstance().getData();
            if (i < from || seaLabel(x, 0) == seaLabel(x, 1)) continue;
            total++;
            if ((int) x.classValue() == seaLabel(x, 1)) f2++;
        }
        double raw = total == 0 ? 0 : (double) f2 / total;
        // 10% label noise maps a pure concept to 0.1 / 0.9; rescale to the generating mix.
        return Math.max(0, Math.min(1, (raw - 0.1) / 0.8));
    }

    /**
     * FeatureDrift: exactly {@code k} features move their mean from 0.5 to 0.75 in the recalibrated
     * segments (2nd and 4th), from the drift centre on; every other feature keeps mean 0.5.
     */
    private static void checkFeatureDrift(int seed, int n, int k) {
        InstanceStream s = SyntheticStreamFactory.createMultiDriftFeatureDrift(seed, n, 3, 1, k);
        long[] centres = SyntheticStreamFactory.multiDriftPositions(n, 3);
        int d = 20;
        double[][] mean = new double[4][d];
        int[] count = new int[4];
        java.util.Set<Integer> drifting = new java.util.TreeSet<>();
        for (int i = 0; i < n && s.hasMoreInstances(); i++) {
            Instance x = s.nextInstance().getData();
            int seg = 0;
            while (seg < 3 && i >= centres[seg]) seg++;
            count[seg]++;
            for (int f = 0; f < d; f++) mean[seg][f] += x.value(f);
        }
        boolean ok = true;
        for (int f = 0; f < d; f++) {
            boolean moved = mean[1][f] / count[1] > 0.6;
            if (moved) drifting.add(f);
            for (int g = 0; g < 4; g++) {
                double want = moved && g % 2 == 1 ? 0.75 : 0.5;
                if (Math.abs(mean[g][f] / count[g] - want) > 0.02) ok = false;
            }
        }
        ok &= drifting.size() == k;
        if (ok) passed++; else failed++;
        System.out.printf("  %-34s %s  drifting features: %s%n",
                "FeatureDrift k=" + k + " seed=" + seed, ok ? "PASS" : "FAIL", drifting);
    }

    public static void main(String[] args) {
        int n = 100_000;
        long tol = WINDOW;
        for (int seed : new int[]{1, 3}) {
            check("SEA seed=" + seed, SyntheticStreamFactory.createSEA(seed, n), n, 4,
                    DriftPositionSmokeTest::seaLabel,
                    new long[]{25_000, 50_000, 75_000}, new int[]{1, 2, 3, 4}, tol);
            check("STAGGER seed=" + seed, SyntheticStreamFactory.createSTAGGER(seed, n), n, 3,
                    DriftPositionSmokeTest::staggerLabel,
                    new long[]{20_000, 40_000, 60_000}, new int[]{1, 2, 3, 1}, tol);
            for (int d : new int[]{3, 10}) {
                check("SEA num_drifts=" + d + " seed=" + seed,
                        SyntheticStreamFactory.createMultiDriftSEA(seed, n, d), n, 4,
                        DriftPositionSmokeTest::seaLabel,
                        SyntheticStreamFactory.multiDriftPositions(n, d), cycle(d, 4), tol);
            }
            check("STAGGER num_drifts=10 seed=" + seed,
                    SyntheticStreamFactory.createMultiDriftSTAGGER(seed, n, 10), n, 3,
                    DriftPositionSmokeTest::staggerLabel,
                    SyntheticStreamFactory.multiDriftPositions(n, 10), cycle(10, 3), tol);
            check("LED num_drifts=3 seed=" + seed,
                    SyntheticStreamFactory.createMultiDriftLED(seed, n, 3, 1, LED_DRIFT_ATTRS), n, 2,
                    DriftPositionSmokeTest::ledLabel,
                    SyntheticStreamFactory.multiDriftPositions(n, 3), cycle(3, 2), tol);
            for (int k : new int[]{2, 5, 10}) checkFeatureDrift(seed, n, k);
            // Gradual: the best-fitting concept flips near the drift centre.
            check("SEA num_drifts=4 width=5000 seed=" + seed,
                    SyntheticStreamFactory.createMultiDriftSEA(seed, n, 4, 5000), n, 4,
                    DriftPositionSmokeTest::seaLabel,
                    SyntheticStreamFactory.multiDriftPositions(n, 4), cycle(4, 4), 2L * WINDOW);
        }

        // Gradual drift must mix both concepts around the centre (20k), unlike an abrupt drift.
        double gradual = function2Share(SyntheticStreamFactory.createMultiDriftSEA(1, n, 4, 5000), 19_000, 19_500);
        double abrupt  = function2Share(SyntheticStreamFactory.createMultiDriftSEA(1, n, 4, 1), 19_000, 19_500);
        boolean mixed = gradual > 0.2 && gradual < 0.8 && abrupt < 0.2;
        if (mixed) passed++; else failed++;
        System.out.printf("  %-34s %s  (share of function-2 labels in [19.0k,19.5k): width=5000 %.2f, width=1 %.2f)%n",
                "SEA width=5000 mixes concepts", mixed ? "PASS" : "FAIL", gradual, abrupt);

        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        if (failed > 0) System.exit(1);
    }
}
