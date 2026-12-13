package thesis.selection;

import thesis.discretization.Layer1Histogram;
import thesis.discretization.PiDDiscretizer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.function.Supplier;

/**
 * S1-S4 on a relevance-swap stream: 12 Gaussian features, the class shifts features {0,1,2}
 * before the drift and {7,8,9} after it (all others are noise).
 */
public class SelectorsSmokeTest {

    private static int passed = 0;
    private static int failed = 0;

    static final int D = 12, C = 2, WARMUP = 1500, DRIFT_AT = 4000, TOTAL = 10_000;
    static final int PERIOD = 1000, W_POST = 1000;
    static final int[] BEFORE = {0, 1, 2}, AFTER = {7, 8, 9};

    public static void main(String[] args) {
        System.out.println("=".repeat(70));
        System.out.println("SELECTORS S1-S4 SMOKE TESTS");
        System.out.println("=".repeat(70));

        testS1PicksInformativeAndNeverChanges();
        testRejectsBadConstruction();
        testRejectsBadWarmup();
        testLifecycleChecks();
        testS2CollectsExactlyWRowsAndIgnoresAlarmsMeanwhile();
        testS2FollowsTheDrift();
        testS3ChangesOnlyAtPeriodBoundaries();
        testS3FollowsTheDrift();
        testS4AlarmGates();
        testS4AcceptedAlarmReselectsAfterW();
        testS4ResetMakesOnlyTheDriftingFeaturesForget();
        testS4FollowsTheDrift();
        testLayer1Scale();

        System.out.println("=".repeat(70));
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        System.out.println("=".repeat(70));
        if (failed > 0) System.exit(1);
    }

    // ---------------------------------------------------------------- data and builders

    static double[] row(Random r, int y, int[] informative) {
        double[] x = new double[D];
        for (int i = 0; i < D; i++) x[i] = r.nextGaussian();
        for (int f : informative) x[f] += (y == 1 ? 2.0 : -2.0);
        return x;
    }

    static double[][] warmup(Random r, int[] labels) {
        double[][] w = new double[labels.length][];
        for (int i = 0; i < labels.length; i++) {
            labels[i] = r.nextInt(2);
            w[i] = row(r, labels[i], BEFORE);
        }
        return w;
    }

    static AdaptiveCount count() { return new AdaptiveCount(0.10, 200, 1); }
    static PiDDiscretizer pid() { return new PiDDiscretizer(D, C); }

    static StaticFeatureSelector s1() { return new StaticFeatureSelector(D, C, pid(), count()); }
    static AlarmTriggeredSelector s2() {
        return new AlarmTriggeredSelector(D, C, W_POST, pid(), count());
    }
    static PeriodicSelector s3() { return new PeriodicSelector(D, C, PERIOD, pid(), count()); }
    static DriftAwareSelector s4() {
        return new DriftAwareSelector(D, C, PERIOD, W_POST, pid(), count());
    }

    static <T extends FeatureSelector> T initialized(T sel, long seed) {
        int[] y = new int[WARMUP];
        sel.initialize(warmup(new Random(seed), y), y);
        return sel;
    }

    /**
     * Feeds the relevance-swap stream; an alarm with {@code alarmFeatures} is given at the drift.
     * Returns the stream rows (after the warm-up) at which the selection changed.
     */
    static List<Integer> run(FeatureSelector sel, long seed, Set<Integer> alarmFeatures) {
        Random r = new Random(seed);
        List<Integer> changes = new ArrayList<>();
        int[] prev = sel.getSelectedFeatures();
        for (int t = 0; t < TOTAL; t++) {
            int y = r.nextInt(2);
            boolean alarm = t == DRIFT_AT;
            sel.update(row(r, y, t < DRIFT_AT ? BEFORE : AFTER), y, alarm, alarm ? alarmFeatures : Set.of());
            int[] now = sel.getSelectedFeatures();
            if (!Arrays.equals(prev, now)) changes.add(t);
            prev = now;
        }
        return changes;
    }

    static boolean containsAll(int[] sel, int[] wanted) {
        for (int w : wanted) if (Arrays.stream(sel).noneMatch(s -> s == w)) return false;
        return true;
    }

    static boolean containsNone(int[] sel, int[] unwanted) {
        for (int w : unwanted) if (Arrays.stream(sel).anyMatch(s -> s == w)) return false;
        return true;
    }

    static int overlap(int[] sel, int[] other) {
        int n = 0;
        for (int o : other) if (Arrays.stream(sel).anyMatch(s -> s == o)) n++;
        return n;
    }

    static boolean throwsAny(Runnable r) {
        try { r.run(); return false; } catch (RuntimeException e) { return true; }
    }

    // ---------------------------------------------------------------- tests

    private static void testS1PicksInformativeAndNeverChanges() {
        StaticFeatureSelector s = initialized(s1(), 1);
        int[] init = s.getSelectedFeatures();
        List<Integer> changes = run(s, 2, Set.of());
        report("S1 selects the informative features on the warm-up (got " + Arrays.toString(init) + ")",
                containsAll(init, BEFORE) && init.length <= BEFORE.length + 1);
        report("S1 never changes after the warm-up (changes " + changes + ")", changes.isEmpty());
    }

    private static void testRejectsBadConstruction() {
        boolean ok = throwsAny(() -> new StaticFeatureSelector(0, C, pid(), count()))
                && throwsAny(() -> new StaticFeatureSelector(D, 1, pid(), count()))
                && throwsAny(() -> new StaticFeatureSelector(D, C, null, count()))
                && throwsAny(() -> new StaticFeatureSelector(D, C, pid(), null))
                && throwsAny(() -> new StaticFeatureSelector(D + 1, C, pid(), count()))
                && throwsAny(() -> new AlarmTriggeredSelector(D, C, 10, pid(), count()))
                && throwsAny(() -> new PeriodicSelector(D, C, 50, pid(), count()))
                && throwsAny(() -> new DriftAwareSelector(D, C, PERIOD, 10, pid(), count()))
                && throwsAny(() -> new DriftAwareSelector(D, C, PERIOD, W_POST, 0.0, true, pid(), count()))
                && throwsAny(() -> new DriftAwareSelector(D, C, PERIOD, W_POST, 1.5, true, pid(), count()));
        report("constructors reject bad arguments", ok);
    }

    private static void testRejectsBadWarmup() {
        int[] y = new int[WARMUP];
        double[][] w = warmup(new Random(3), y);
        int[] badLabel = y.clone();
        badLabel[5] = 7;
        double[][] badRow = w.clone();
        badRow[5] = new double[D - 1];
        boolean ok = throwsAny(() -> s1().initialize(null, y))
                && throwsAny(() -> s1().initialize(new double[0][], new int[0]))
                && throwsAny(() -> s1().initialize(w, badLabel))
                && throwsAny(() -> s1().initialize(badRow, y))
                && throwsAny(() -> s1().initialize(Arrays.copyOf(w, 100), Arrays.copyOf(y, 100)));  // PiD not ready
        double[][] withNaN = w.clone();
        withNaN[10] = withNaN[10].clone();
        withNaN[10][3] = Double.NaN;
        StaticFeatureSelector s = s1();
        s.initialize(withNaN, y);
        report("warm-up is validated; too short fails; a non-finite row is skipped", ok && s.isInitialized());
    }

    private static void testLifecycleChecks() {
        List<Supplier<FeatureSelector>> makers = List.of(SelectorsSmokeTest::s1, SelectorsSmokeTest::s2,
                SelectorsSmokeTest::s3, SelectorsSmokeTest::s4);
        boolean ok = true;
        for (Supplier<FeatureSelector> m : makers) {
            FeatureSelector fresh = m.get();
            ok &= throwsAny(() -> fresh.update(new double[D], 0, false, Set.of()));
            ok &= throwsAny(fresh::getSelectedFeatures);
            FeatureSelector s = initialized(m.get(), 4);
            int[] y = new int[WARMUP];
            double[][] w = warmup(new Random(5), y);
            ok &= throwsAny(() -> s.initialize(w, y));
            ok &= throwsAny(() -> s.update(new double[D - 1], 0, false, Set.of()));
            ok &= throwsAny(() -> s.update(new double[D], 2, false, Set.of()));
            int[] a = s.getSelectedFeatures();
            a[0] = -1;
            ok &= s.getSelectedFeatures()[0] != -1;
        }
        report("S1-S4: use before initialize, double initialize and bad rows throw; selection is a copy", ok);
    }

    private static void testS2CollectsExactlyWRowsAndIgnoresAlarmsMeanwhile() {
        AlarmTriggeredSelector s = initialized(s2(), 6);
        Random r = new Random(7);
        boolean ok = true;
        for (int t = 0; t < 2 * W_POST; t++) {
            int y = r.nextInt(2);
            boolean alarm = t == 10 || t == 500;   // the second one falls inside the collection
            s.update(row(r, y, BEFORE), y, alarm, Set.of());
            boolean expected = t >= 10 && t < 10 + W_POST - 1;
            if (s.isCollecting() != expected) ok = false;
        }
        report("S2 collects W rows from the alarm row on and ignores an alarm meanwhile", ok
                && s.lastSelectionTrigger().equals("drift_alarm"));
    }

    private static void testS2FollowsTheDrift() {
        AlarmTriggeredSelector s = initialized(s2(), 8);
        List<Integer> changes = run(s, 9, Set.of());
        int[ ] fin = s.getSelectedFeatures();
        // Hysteresis may keep one old (now noise) feature that passes BH at 2q by chance.
        report("S2 re-selects once, on the W rows after the alarm: new features in, old ones out (changes "
                        + changes + ", final " + Arrays.toString(fin) + ")",
                changes.equals(List.of(DRIFT_AT + W_POST - 1)) && containsAll(fin, AFTER) && overlap(fin, BEFORE) <= 1);
    }

    private static void testS3ChangesOnlyAtPeriodBoundaries() {
        PeriodicSelector s = initialized(s3(), 10);
        List<Integer> changes = run(s, 11, Set.of());
        boolean onBoundaries = !changes.isEmpty() && changes.stream().allMatch(t -> (t + 1) % PERIOD == 0);
        report("S3 changes the selection only every " + PERIOD + " rows (changes " + changes + ")", onBoundaries);
    }

    private static void testS3FollowsTheDrift() {
        PeriodicSelector s = initialized(s3(), 12);
        run(s, 13, Set.of());
        int[] fin = s.getSelectedFeatures();
        report("S3 tests the last " + PERIOD + " rows: takes the new features and drops the old ones (final "
                + Arrays.toString(fin) + ")", containsAll(fin, AFTER) && containsNone(fin, BEFORE));
    }

    private static void testS4AlarmGates() {
        DriftAwareSelector s = initialized(s4(), 14);
        Random r = new Random(15);
        boolean ok = true;
        int y = r.nextInt(2);
        s.update(row(r, y, BEFORE), y, true, Set.of());                      // no drifting features
        ok &= !s.isCollecting();
        s.update(row(r, y, BEFORE), y, true, Set.of(10, 11));                // none of them selected
        ok &= !s.isCollecting();
        s.update(row(r, y, BEFORE), y, true, Set.of(-1, 99));                // out of range only
        ok &= !s.isCollecting();
        s.update(row(r, y, BEFORE), y, true, Set.of(0, 11));                 // feature 0 is selected
        ok &= s.isCollecting();
        report("S4 accepts an alarm only if a selected feature drifts", ok);
    }

    private static void testS4AcceptedAlarmReselectsAfterW() {
        DriftAwareSelector s = initialized(s4(), 16);
        Random r = new Random(17);
        boolean ok = true;
        int start = 300;   // between periodic ticks (rows 999, 1999, ...)
        for (int t = 0; t < 2 * PERIOD; t++) {
            int y = r.nextInt(2);
            boolean alarm = t == start || t == start + 200;
            s.update(row(r, y, BEFORE), y, alarm, alarm ? Set.of(0) : Collections.emptySet());
            boolean expected = t >= start && t < start + W_POST - 1;
            if (s.isCollecting() != expected) ok = false;
        }
        report("S4 collects W rows after an accepted alarm and ignores an alarm meanwhile", ok);
    }

    /** Selection of S4 just before the alarm (300 rows after the drift) and right after its re-selection. */
    private static int[][] s4AroundAlarm(boolean reset, Set<Integer> d) {
        // A long period (5000) keeps the periodic channel out of the way until row 4999.
        DriftAwareSelector s = initialized(new DriftAwareSelector(D, C, 5000, W_POST, 0.9, reset, pid(), count()), 18);
        Random r = new Random(19);
        int alarmAt = DRIFT_AT + 300;
        int[] before = null, after = null;
        for (int t = 0; t < alarmAt + W_POST; t++) {
            int y = r.nextInt(2);
            boolean alarm = t == alarmAt;
            s.update(row(r, y, t < DRIFT_AT ? BEFORE : AFTER), y, alarm, alarm ? d : Set.of());
            if (t == alarmAt - 1) before = s.getSelectedFeatures();
            if (t == alarmAt + W_POST - 1) after = s.getSelectedFeatures();
        }
        return new int[][]{before, after};
    }

    private static void testS4ResetMakesOnlyTheDriftingFeaturesForget() {
        // D = {0, 7}: 0 was informative before the drift, 7 is after it. Zeroing their counts makes
        // them judged on post-drift rows only: 0 leaves, 7 enters. 1 and 2 are not in D and keep
        // their pre-drift history, so they stay; without the reset 0 stays as well.
        int[][] withReset = s4AroundAlarm(true, Set.of(0, 7));
        int[][] control = s4AroundAlarm(false, Set.of(0, 7));
        int[] after = withReset[1];
        report("S4 alarm zeroes only the features in D (" + Arrays.toString(withReset[0]) + " -> "
                        + Arrays.toString(after) + "; without reset " + Arrays.toString(control[1]) + ")",
                containsAll(withReset[0], BEFORE)
                        && containsNone(after, new int[]{0}) && containsAll(after, new int[]{1, 2, 7})
                        && containsAll(control[1], new int[]{0}));
    }

    private static void testS4FollowsTheDrift() {
        DriftAwareSelector s = initialized(s4(), 20);
        List<Integer> changes = run(s, 21, Set.of());
        int[] fin = s.getSelectedFeatures();
        boolean onBoundaries = changes.stream().allMatch(t -> (t + 1) % PERIOD == 0);
        report("S4 without alarms changes only every " + PERIOD + " rows and its decaying counts take the new"
                + " features (changes " + changes + ", final " + Arrays.toString(fin) + ")",
                onBoundaries && containsAll(fin, AFTER));
    }

    private static void testLayer1Scale() {
        Layer1Histogram h = new Layer1Histogram(8, 2, 0.0, 8.0);
        for (int i = 0; i < 7; i++) h.update(0.5, 0);    // bin 0: 7 x class 0
        for (int i = 0; i < 3; i++) h.update(0.5, 1);    //        3 x class 1
        h.update(5.5, 1);                                // bin 5: 1 x class 1
        h.scale(0.5);
        boolean ok = h.getClassCounts()[0][0] == 4 && h.getClassCounts()[0][1] == 2 && h.getBinCounts()[0] == 6
                && h.getClassCounts()[5][1] == 1 && h.getBinCounts()[5] == 1 && h.totalCount() == 7;
        h.scale(0.0);
        ok &= h.totalCount() == 0 && h.getMin() == 0.0 && h.getMax() == 8.0;
        ok &= throwsAny(() -> h.scale(-0.1)) && throwsAny(() -> h.scale(1.1));
        report("Layer 1 scale: class counts rounded, bin = sum of its class counts; 0 empties, grid kept", ok);
    }

    private static void report(String name, boolean ok) {
        if (ok) { passed++; System.out.println("  [PASSED] " + name); }
        else    { failed++; System.out.println("  [FAILED] " + name); }
    }
}
