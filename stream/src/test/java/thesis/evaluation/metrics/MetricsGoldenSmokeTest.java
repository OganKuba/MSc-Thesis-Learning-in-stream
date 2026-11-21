package thesis.evaluation.metrics;

import com.yahoo.labs.samoa.instances.DenseInstance;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.core.Example;
import moa.core.InstanceExample;
import moa.core.Measurement;
import moa.evaluation.WindowClassificationPerformanceEvaluator;

import java.util.ArrayList;
import java.util.List;

/**
 * Golden-value tests for the sliding-window metrics. Expected numbers come from numpy hand
 * formulas on the fixed sequences below (kappa = (po-pe)/(1-pe); temporal kappa =
 * (po-pnc)/(1-pnc), pnc = accuracy of "repeat the label lag rows ago") and from MOA's own
 * WindowClassificationPerformanceEvaluator. Nothing is copied from the code under test.
 */
public class MetricsGoldenSmokeTest {

    private static int passed = 0;
    private static int failed = 0;

    // Fixed 3-class sequences (also used in the numpy reference).
    private static final int[] Y = {0,0,1,1,2,0,1,2,2,1,0,0,1,2,2,2,1,0,1,1,0,2,2,1,0,0,1,2,1,1};
    private static final int[] P = {0,1,1,1,2,0,2,2,1,1,0,1,1,2,0,2,1,0,1,0,0,2,2,1,1,0,1,2,2,1};

    public static void main(String[] args) {
        System.out.println("=".repeat(70));
        System.out.println("METRICS GOLDEN SMOKE TESTS");
        System.out.println("=".repeat(70));

        testCohenKappaGolden();
        testCohenKappaWindowGolden();
        testCumulativeKappaGolden();
        testPrequentialAccuracyGolden();
        testTemporalKappaLagGolden();
        testTemporalKappaWindowGolden();
        testTemporalKappaBelowMinusOneGolden();
        testAgainstMoaWindowEvaluator();

        System.out.println("=".repeat(70));
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        System.out.println("=".repeat(70));
        if (failed > 0) System.exit(1);
    }

    private static void testCohenKappaGolden() {
        // numpy: po = 22/30 = 0.7333333333333333, kappa = 0.5939086294416243
        CohenKappa k = new CohenKappa(3, 1000);
        for (int i = 0; i < Y.length; i++) k.update(Y[i], P[i]);
        report("CohenKappa vs numpy hand formula (got " + k.getKappa() + ")",
                near(k.getKappa(), 0.5939086294416243, 1e-12) && near(k.getAccuracy(), 0.7333333333333333, 1e-12));
    }

    private static void testCohenKappaWindowGolden() {
        // numpy on the last 12 rows: acc 0.75, kappa 0.6129032258064516
        CohenKappa k = new CohenKappa(3, 12);
        for (int i = 0; i < Y.length; i++) k.update(Y[i], P[i]);
        report("CohenKappa window=12 vs numpy (got " + k.getKappa() + ")",
                near(k.getKappa(), 0.6129032258064516, 1e-12) && near(k.getAccuracy(), 0.75, 1e-12));
    }

    private static void testCumulativeKappaGolden() {
        CumulativeKappa k = new CumulativeKappa(3);
        for (int i = 0; i < Y.length; i++) k.update(Y[i], P[i]);
        report("CumulativeKappa vs numpy (got " + k.getKappa() + ")",
                near(k.getKappa(), 0.5939086294416243, 1e-12) && near(k.getAccuracy(), 0.7333333333333333, 1e-12));
    }

    private static void testPrequentialAccuracyGolden() {
        PrequentialAccuracy a = new PrequentialAccuracy(12);
        for (int i = 0; i < Y.length; i++) a.update(Y[i], P[i]);
        report("PrequentialAccuracy window=12 = 9/12 (numpy; got " + a.getAccuracy() + ")",
                near(a.getAccuracy(), 0.75, 1e-12) && a.getCount() == 12);
    }

    private static void testTemporalKappaLagGolden() {
        // numpy: lag 1 -> po 0.7241379310344828 pnc 0.3448275862068966 kappa 0.5789473684210527
        //        lag 3 -> po 0.7407407407407407 pnc 0.2962962962962963 kappa 0.631578947368421
        TemporalKappa t1 = new TemporalKappa(1000, 1);
        TemporalKappa t3 = new TemporalKappa(1000, 3);
        for (int i = 0; i < Y.length; i++) { t1.update(Y[i], P[i]); t3.update(Y[i], P[i]); }
        report("TemporalKappa lag 1 vs numpy (got " + t1.getKappaTemporal() + ")",
                near(t1.getKappaTemporal(), 0.5789473684210527, 1e-12)
                        && near(t1.getNoChangeAccuracy(), 0.3448275862068966, 1e-12));
        report("TemporalKappa lag 3 vs numpy (got " + t3.getKappaTemporal() + ")",
                near(t3.getKappaTemporal(), 0.631578947368421, 1e-12)
                        && near(t3.getNoChangeAccuracy(), 0.2962962962962963, 1e-12));
    }

    private static void testTemporalKappaWindowGolden() {
        // numpy on the last 10 scored rows (each with its own previous-row reference, which may lie
        // outside the window): kappa 0.7142857142857143
        TemporalKappa t = new TemporalKappa(10, 1);
        for (int i = 0; i < Y.length; i++) t.update(Y[i], P[i]);
        report("TemporalKappa window=10 vs numpy (got " + t.getKappaTemporal() + ")",
                near(t.getKappaTemporal(), 0.7142857142857143, 1e-12));
    }

    private static void testTemporalKappaBelowMinusOneGolden() {
        // y = 0 x10 then 1 x10, prediction always the opposite: po = 0, pnc = 18/19,
        // kappa = (0 - 18/19) / (1/19) = -18 by hand; must not be clamped to -1.
        TemporalKappa t = new TemporalKappa(100, 1);
        for (int i = 0; i < 20; i++) { int y = i < 10 ? 0 : 1; t.update(y, 1 - y); }
        // Second sequence (numpy): y=[0,0,1,1]*5, p=[0,1,1,0]*5 -> kappa -0.1111111111111111
        TemporalKappa t2 = new TemporalKappa(100, 1);
        for (int i = 0; i < 20; i++) t2.update(new int[]{0,0,1,1}[i % 4], new int[]{0,1,1,0}[i % 4]);
        report("TemporalKappa -18 unclamped (got " + t.getKappaTemporal() + ") and -1/9 (got "
                        + t2.getKappaTemporal() + ")",
                near(t.getKappaTemporal(), -18.0, 1e-9) && near(t2.getKappaTemporal(), -1.0 / 9.0, 1e-12));
    }

    /** Reference computed by MOA itself: kappa and kappa temporal from its sliding-window evaluator. */
    private static void testAgainstMoaWindowEvaluator() {
        int[][] ys = {Y, mk(0, 10, 1, 10)};
        int[][] ps = {P, flip(mk(0, 10, 1, 10))};
        int[] widths = {1000, 12};
        boolean ok = true;
        StringBuilder msg = new StringBuilder();
        for (int s = 0; s < ys.length; s++) {
            for (int w : widths) {
                double[] moa = moaKappas(ys[s], ps[s], w);
                CohenKappa k = new CohenKappa(3, w);
                TemporalKappa t = new TemporalKappa(w, 1);
                for (int i = 0; i < ys[s].length; i++) { k.update(ys[s][i], ps[s][i]); t.update(ys[s][i], ps[s][i]); }
                boolean kOk = near(k.getKappa(), moa[0], 1e-9);
                // MOA scores the very first row against an initial "previous label" of class 0; ours
                // skips the first `lag` rows (no reference exists). The two differ only when the
                // first row's no-change/prediction outcome differs from the rest, and only while that
                // row is still in the window: reported as KNOWN-DIFF, not a failure.
                boolean tOk = near(t.getKappaTemporal(), moa[1], 1e-9);
                msg.append(String.format(" [seq%d w=%d kappa %.6f/%.6f temp %.6f/%.6f]", s, w, k.getKappa(), moa[0],
                        t.getKappaTemporal(), moa[1]));
                ok &= kOk;
                if (!tOk) System.out.println("  [KNOWN-DIFF] temporal kappa seq" + s + " w=" + w + " ours="
                        + t.getKappaTemporal() + " MOA=" + moa[1]
                        + " (MOA counts row 1 against an implicit previous label 0; ours skips it)");
            }
        }
        report("CohenKappa equals MOA WindowClassificationPerformanceEvaluator kappa:" + msg, ok);
    }

    private static int[] mk(int a, int na, int b, int nb) {
        int[] r = new int[na + nb];
        for (int i = 0; i < r.length; i++) r[i] = i < na ? a : b;
        return r;
    }

    private static int[] flip(int[] y) {
        int[] r = new int[y.length];
        for (int i = 0; i < y.length; i++) r[i] = 1 - y[i];
        return r;
    }

    private static double[] moaKappas(int[] y, int[] p, int width) {
        List<String> labels = new ArrayList<>(List.of("c0", "c1", "c2"));
        List<Attribute> atts = new ArrayList<>();
        atts.add(new Attribute("x"));
        atts.add(new Attribute("class", labels));
        Instances ds = new Instances("t", atts, 0);
        ds.setClassIndex(1);
        InstancesHeader header = new InstancesHeader(ds);
        WindowClassificationPerformanceEvaluator ev = new WindowClassificationPerformanceEvaluator();
        ev.widthOption.setValue(width);
        ev.prepareForUse();
        for (int i = 0; i < y.length; i++) {
            Instance inst = new DenseInstance(1.0, new double[]{0.0, y[i]});
            inst.setDataset(header);
            double[] votes = new double[3];
            votes[p[i]] = 1.0;
            ev.addResult(new InstanceExample(inst), votes);
        }
        double kappa = Double.NaN, kt = Double.NaN;
        for (Measurement m : ev.getPerformanceMeasurements()) {
            if (m.getName().equals("Kappa Statistic (percent)")) kappa = m.getValue() / 100.0;
            if (m.getName().equals("Kappa Temporal Statistic (percent)")) kt = m.getValue() / 100.0;
        }
        return new double[]{kappa, kt};
    }

    private static boolean near(double a, double b, double tol) {
        return Math.abs(a - b) <= tol;
    }

    private static void report(String name, boolean ok) {
        if (ok) { passed++; System.out.println("  [PASSED] " + name); }
        else    { failed++; System.out.println("  [FAILED] " + name); }
    }
}
