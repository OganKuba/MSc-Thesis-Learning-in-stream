package thesis.detection;

import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.function.Supplier;

public class DetectionSmokeTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=".repeat(70));
        System.out.println("DETECTION SMOKE TESTS");
        System.out.println("=".repeat(70));

        testAdwinDetectsAbruptDrift();
        testAdwinNoDriftOnStationary();
        testAdwinResetClearsState();
        testAdwinRejectsBadDelta();
        testLevel1DetectorsIgnoreFallingError();

        testDdmDetectsErrorRateIncrease();
        testDdmLevel1InTwoLevelDetector();

        testPerFeatureKswinFlagsOnlyDriftingFeatures();
        testPerFeatureKswinNoFlagsOnStationary();
        testPerFeatureKswinBhStricterThanRaw();
        testPerFeatureKswinShortOrMissingWindows();
        testPerFeatureKswinRejectsBadInputs();
        testPerFeatureKswinStatistics();
        testFeatureBuffersReferenceEndsOneWindowBeforeAlarm();

        System.out.println("=".repeat(70));
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        System.out.println("=".repeat(70));
        if (failed > 0) System.exit(1);
    }

    private static void testAdwinDetectsAbruptDrift() {
        ADWINChangeDetector d = new ADWINChangeDetector(0.002);
        Random r = new Random(1);
        for (int i = 0; i < 2000; i++) d.update(r.nextGaussian() * 0.1);
        boolean detected = false;
        for (int i = 0; i < 2000; i++) {
            d.update(5.0 + r.nextGaussian() * 0.1);
            if (d.isChangeDetected()) { detected = true; break; }
        }
        report("ADWIN detects abrupt drift", detected);
    }

    private static void testAdwinNoDriftOnStationary() {
        ADWINChangeDetector d = new ADWINChangeDetector(0.002);
        Random r = new Random(2);
        int detections = 0;
        for (int i = 0; i < 5000; i++) {
            d.update(r.nextGaussian());
            if (d.isChangeDetected()) detections++;
        }
        report("ADWIN no false drift on stationary stream (got " + detections + ")", detections <= 2);
    }

    private static void testAdwinResetClearsState() {
        ADWINChangeDetector d = new ADWINChangeDetector(0.002);
        for (int i = 0; i < 500; i++) d.update(0.0);
        d.reset();
        int detections = 0;   // without the reset the jump 0 -> 1 would be detected
        for (int i = 0; i < 500; i++) {
            d.update(1.0);
            if (d.isChangeDetected()) detections++;
        }
        report("ADWIN reset clears state (detections after reset " + detections + ")", detections == 0);
    }

    private static void testAdwinRejectsBadDelta() {
        boolean threw = false;
        try { new ADWINChangeDetector(0.0); } catch (IllegalArgumentException e) { threw = true; }
        boolean threw2 = false;
        try { new ADWINChangeDetector(1.0); } catch (IllegalArgumentException e) { threw2 = true; }
        report("ADWIN rejects invalid delta", threw && threw2);
    }

    /** Error rate 0.5 then 0.1: every detector catches the rise in the mirrored stream, none the fall. */
    private static void testLevel1DetectorsIgnoreFallingError() {
        // Built one at a time: MOA's HDDM_W keeps its state in static fields.
        List<Supplier<DriftDetector>> makers = List.of(
                () -> new ADWINChangeDetector(0.002),
                () -> HDDMChangeDetector.ofA(0.002, 0.01),
                () -> HDDMChangeDetector.ofW(0.002, 0.01, 0.05),
                DDMChangeDetector::new);
        String[] names = {"ADWIN", "HDDM_A", "HDDM_W", "DDM"};
        StringBuilder got = new StringBuilder();
        boolean ok = true;
        for (int k = 0; k < names.length; k++) {
            int falls = feed(makers.get(k).get(), new Random(5), 0.5, 0.1);
            int rises = feed(makers.get(k).get(), new Random(5), 0.1, 0.5);
            got.append(names[k]).append(' ').append(falls).append('/').append(rises).append("  ");
            ok &= falls == 0 && rises > 0;
        }
        report("Level 1 detectors alarm on a rising error only (fall/rise alarms: " + got.toString().trim() + ")", ok);
    }

    /** Alarms in the second half of 3000 + 3000 values with error rates {@code p1} then {@code p2}. */
    private static int feed(DriftDetector d, Random r, double p1, double p2) {
        for (int i = 0; i < 3000; i++) d.update(r.nextDouble() < p1 ? 1.0 : 0.0);
        int alarms = 0;
        for (int i = 0; i < 3000; i++) {
            d.update(r.nextDouble() < p2 ? 1.0 : 0.0);
            if (d.isChangeDetected()) alarms++;
        }
        return alarms;
    }

    /** Windows {@code [feature][row]} of N(0,1), with {@code shift} added to the given features. */
    private static double[][] window(Random r, int F, int n, double shift, int... shifted) {
        double[][] w = new double[F][n];
        for (int f = 0; f < F; f++) {
            boolean s = false;
            for (int x : shifted) if (x == f) s = true;
            for (int i = 0; i < n; i++) w[f][i] = r.nextGaussian() + (s ? shift : 0.0);
        }
        return w;
    }

    private static void testPerFeatureKswinFlagsOnlyDriftingFeatures() {
        int F = 10;
        PerFeatureKSWIN det = new PerFeatureKSWIN(F, 0.05);
        Random r = new Random(6);
        Set<Integer> flagged = det.testWindows(window(r, F, 200, 0.0), window(r, F, 200, 4.0, 2, 7));
        boolean hits = flagged.contains(2) && flagged.contains(7);
        long fp = flagged.stream().filter(i -> i != 2 && i != 7).count();
        report("PerFeatureKSWIN flags drifting features (flagged=" + flagged + ")",
                hits && fp <= 1);
    }

    private static void testPerFeatureKswinNoFlagsOnStationary() {
        int F = 8;
        PerFeatureKSWIN det = new PerFeatureKSWIN(F, 0.05);
        Random r = new Random(7);
        Set<Integer> flagged = det.testWindows(window(r, F, 200, 0.0), window(r, F, 200, 0.0));
        report("PerFeatureKSWIN no flags on stationary (flagged=" + flagged + ")",
                flagged.isEmpty());
    }

    private static void testPerFeatureKswinBhStricterThanRaw() {
        int F = 20;
        double q = 0.05;
        PerFeatureKSWIN det = new PerFeatureKSWIN(F, q);
        Random r = new Random(8);
        Set<Integer> bh = det.testWindows(window(r, F, 100, 0.0), window(r, F, 100, 0.3, 0, 1, 2));
        double[] p = det.getLastPValues();
        int raw = 0;
        for (double v : p) if (v <= q) raw++;
        boolean subset = true;
        for (int f : bh) if (p[f] > q) subset = false;
        report("PerFeatureKSWIN BH-FDR <= raw (raw=" + raw + ", bh=" + bh.size() + ")",
                bh.size() <= raw && subset);
    }

    private static void testPerFeatureKswinShortOrMissingWindows() {
        PerFeatureKSWIN det = new PerFeatureKSWIN(2, 0.10);
        boolean nullEmpty = det.testWindows(null, new double[2][5]).isEmpty();
        Set<Integer> flagged = det.testWindows(new double[][]{{1.0}, {0, 0, 0}}, new double[][]{{9.0}, {5, 5, 5}});
        double[] p = det.getLastPValues();
        report("PerFeatureKSWIN null window -> none, short window -> p = 1",
                nullEmpty && p[0] == 1.0 && !flagged.contains(0));
    }

    private static void testPerFeatureKswinRejectsBadInputs() {
        PerFeatureKSWIN det = new PerFeatureKSWIN(5, 0.05);
        boolean threw = false;
        try { det.testWindows(new double[3][10], new double[3][10]); } catch (IllegalArgumentException e) { threw = true; }
        boolean threw2 = false;
        try { new PerFeatureKSWIN(0, 0.05); } catch (IllegalArgumentException e) { threw2 = true; }
        boolean threw3 = false;
        try { new PerFeatureKSWIN(5, 0.0); } catch (IllegalArgumentException e) { threw3 = true; }
        report("PerFeatureKSWIN rejects bad inputs", threw && threw2 && threw3);
    }

    private static void testPerFeatureKswinStatistics() {
        PerFeatureKSWIN det = new PerFeatureKSWIN(2, 0.10);
        double[][] ref = {{1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}};
        double[][] cur = {{1, 2, 3, 4, 5}, {11, 12, 13, 14, 15}};
        det.testWindows(ref, cur);
        double[] d = det.getLastStatistics();
        report("PerFeatureKSWIN KS statistic: same window D=0, separated D=1 (got "
                + d[0] + ", " + d[1] + ")", d[0] == 0.0 && d[1] == 1.0);
    }

    private static void testFeatureBuffersReferenceEndsOneWindowBeforeAlarm() {
        int w = 10;
        FeatureBuffers b = new FeatureBuffers(1, w);
        for (int i = 0; i < w - 1; i++) b.push(new double[]{i});
        boolean tooFew = b.referenceWindow() == null && b.latestWindow() == null;
        for (int i = w - 1; i < w + 4; i++) b.push(new double[]{i});            // 14 rows: gap 4
        boolean shrunk = b.referenceWindow()[0][0] == 0 && b.referenceWindow()[0][w - 1] == w - 1;
        for (int i = w + 4; i < 3 * w; i++) b.push(new double[]{i});            // 30 rows, keeps 20
        double[] ref = b.referenceWindow()[0], last = b.latestWindow()[0];
        boolean full = ref[0] == w && ref[w - 1] == 2 * w - 1 && last[0] == 2 * w && last[w - 1] == 3 * w - 1;
        report("FeatureBuffers reference ends one window before the newest row", tooFew && shrunk && full);
    }

    private static void testDdmDetectsErrorRateIncrease() {
        DDMChangeDetector d = new DDMChangeDetector();
        Random r = new Random(3);
        int falseAlarms = 0;
        for (int i = 0; i < 3000; i++) {
            d.update(r.nextDouble() < 0.1 ? 1.0 : 0.0);
            if (d.isChangeDetected()) falseAlarms++;
        }
        int delay = -1;
        for (int i = 0; i < 2000; i++) {
            d.update(r.nextDouble() < 0.5 ? 1.0 : 0.0);
            if (d.isChangeDetected()) { delay = i; break; }
        }
        report("DDM detects error rate 0.1 -> 0.5 (delay " + delay + ", false alarms " + falseAlarms + ")",
                delay >= 0 && delay < 500 && falseAlarms <= 1);
    }

    private static void testDdmLevel1InTwoLevelDetector() {
        TwoLevelDriftDetector.Config c = new TwoLevelDriftDetector.Config(2);
        c.level1Type = TwoLevelDriftDetector.Level1Type.DDM;
        TwoLevelDriftDetector t = new TwoLevelDriftDetector(c);
        Random r = new Random(4);
        for (int i = 0; i < 3000; i++)
            t.update(r.nextDouble() < 0.1 ? 1.0 : 0.0, new double[]{r.nextGaussian(), r.nextGaussian()});
        long before = t.getGlobalAlarms();
        for (int i = 0; i < 3000; i++)
            t.update(r.nextDouble() < 0.5 ? 1.0 : 0.0, new double[]{r.nextGaussian(), r.nextGaussian()});
        report("TwoLevelDriftDetector with DDM raises a global alarm after the change (before "
                + before + ", after " + t.getGlobalAlarms() + ")", t.getGlobalAlarms() > before);
    }

    private static void report(String name, boolean ok) {
        if (ok) {
            passed++;
            System.out.println("  [PASSED] " + name);
        } else {
            failed++;
            System.out.println("  [FAILED] " + name);
        }
    }
}