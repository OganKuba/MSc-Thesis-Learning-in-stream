package thesis.experiments.output;

import thesis.metrics.MetricsCollector;

import java.util.List;
import java.util.Set;

public final class RecoveryMetricSmokeTest {

    private static final int WINDOW = 100;
    private static int passed;
    private static int failed;

    public static void main(String[] args) {
        testNoDropIsNotReportedAsInstantRecovery();
        testRealDropRecoversAndIsMeasuredInInstances();
        testNewAlarmCancelsOpenEpisode();
        testUnrecoveredIsDistinctFromNoDrop();
        testKnownDriftsGiveSameEpisodesWithoutAlarms();
        testMeanSelectedFeatureCountIsTimeWeighted();

        System.out.println("======================================================================");
        System.out.println("RESULT: " + passed + " passed, " + failed + " failed");
        System.out.println("======================================================================");
        if (failed > 0) System.exit(1);
    }

    private static final class Harness {
        final RunDetailedRecorder rec = new RunDetailedRecorder(3, WINDOW);
        final MetricsCollector metrics = new MetricsCollector(2, WINDOW, 1000);
        final int[] selection = {0, 1};
        long n;

        Harness() { rec.onInitialSelection(0, selection); }

        void feed(int count, boolean correct) { feed(count, correct, false); }

        void feed(int count, boolean correct, boolean alarmOnFirst) {
            for (int i = 0; i < count; i++) {
                int yTrue = 1;
                int yPred = correct ? 1 : 0;
                boolean alarm = alarmOnFirst && i == 0;
                n++;
                metrics.update(yTrue, yPred, 1000L);   // runner order: metrics first, then recorder
                rec.onInstance(n, yTrue, yPred, selection, alarm, Set.of(), metrics);
            }
        }

        List<RunDetailedRecorder.RecoveryRow> episodes() { return rec.recoveries; }
        List<RunDetailedRecorder.RecoveryRow> trueEpisodes() { return rec.trueDriftRecoveries; }
    }

    /** 2 features for 900 rows, then 5 for 100 rows: 2.3 on average, not (2 + 5) / 2. */
    private static void testMeanSelectedFeatureCountIsTimeWeighted() {
        RunDetailedRecorder rec = new RunDetailedRecorder(6, WINDOW);
        MetricsCollector metrics = new MetricsCollector(2, WINDOW, 1000);
        rec.onInitialSelection(0, new int[]{0, 1});
        int[] wide = {0, 1, 2, 3, 4};
        for (int n = 1; n <= 1000; n++) {
            metrics.update(1, 1, 1000L);
            rec.onInstance(n, 1, 1, n < 900 ? new int[]{0, 1} : wide, false, Set.of(), metrics);
        }
        rec.finalizeAtEnd(1000, metrics);
        report("mean selected feature count is weighted by rows (2.3)",
                Math.abs(rec.meanSelectedFeatureCount() - 2.3) < 1e-9);
    }

    /**
     * Known drifts at rows 301, 1001 and 1501, no alarm at all: a drop that recovers, a drift
     * without a drop (length 0), and a drop still open at the end (censored UNRECOVERED).
     */
    private static void testKnownDriftsGiveSameEpisodesWithoutAlarms() {
        Harness h = new Harness();
        h.rec.setTrueDrifts(new long[]{301, 1001, 1501}, 1);
        h.feed(300, true);
        h.feed(20, false);
        h.feed(680, true);                 // to row 1000
        h.feed(500, true);                 // drift 2: nothing changes
        h.feed(60, false);                 // drift 3 at 1501: still down when the stream ends
        h.rec.finalizeAtEnd(h.n, h.metrics);
        List<RunDetailedRecorder.RecoveryRow> eps = h.trueEpisodes();
        boolean ok = eps.size() == 3 && h.episodes().isEmpty()
                && eps.get(0).outcome == RunDetailedRecorder.RecoveryOutcome.RECOVERED
                && eps.get(0).driftInstance == 301 && eps.get(0).recoveryLength > 0
                && eps.get(1).outcome == RunDetailedRecorder.RecoveryOutcome.NO_DROP
                && eps.get(1).recoveryLength == 0
                && eps.get(2).outcome == RunDetailedRecorder.RecoveryOutcome.UNRECOVERED
                && eps.get(2).recoveryLength == h.n - 1501
                && Math.abs(h.rec.meanRecoveryLength()
                        - (eps.get(0).recoveryLength + 0 + eps.get(2).recoveryLength) / 3.0) < 1e-9;
        report("known drifts: RECOVERED / NO_DROP (0) / censored UNRECOVERED, no alarm needed"
                + detail(eps), ok);
    }

    private static void testNoDropIsNotReportedAsInstantRecovery() {
        Harness h = new Harness();
        h.feed(300, true);                 // steady state, accuracy 1.0
        h.feed(1, true, /*alarm=*/true);   // alarm fires but nothing actually degrades
        h.feed(400, true);

        List<RunDetailedRecorder.RecoveryRow> eps = h.episodes();
        boolean ok = eps.size() == 1
                && eps.get(0).outcome == RunDetailedRecorder.RecoveryOutcome.NO_DROP
                && eps.get(0).recoveryLength == -1;
        report("alarm without degradation -> NO_DROP (not 'recovered in 1 window')"
                + detail(eps), ok);
    }

    private static void testRealDropRecoversAndIsMeasuredInInstances() {
        Harness h = new Harness();
        h.feed(300, true);                 // baseline accuracy 1.0
        h.feed(1, true, /*alarm=*/true);
        h.feed(20, false);                 // real degradation: 20 errors inside a 100-wide window
        h.feed(400, true);                 // errors age out, accuracy climbs back

        List<RunDetailedRecorder.RecoveryRow> eps = h.episodes();
        boolean ok = eps.size() == 1;
        if (ok) {
            RunDetailedRecorder.RecoveryRow e = eps.get(0);
            ok = e.outcome == RunDetailedRecorder.RecoveryOutcome.RECOVERED
                    && e.recoveryLength > 1          // NOT the degenerate "1"
                    && e.recoveryLength < 10_000
                    && e.instancesToDrop >= 0
                    && e.dropInstance > e.driftInstance
                    && e.maxDrop > 0.0;              // the dip is actually recorded
        }
        report("real drop -> RECOVERED, length in instances, maxDrop > 0" + detail(eps), ok);
    }

    private static void testNewAlarmCancelsOpenEpisode() {
        Harness h = new Harness();
        h.feed(300, true);
        h.feed(1, true, /*alarm=*/true);
        h.feed(30, false);                 // episode is open and degraded
        h.feed(1, false, /*alarm=*/true);  // second alarm arrives before recovery
        h.feed(300, true);

        List<RunDetailedRecorder.RecoveryRow> eps = h.episodes();
        boolean ok = eps.size() == 2
                && eps.get(0).outcome == RunDetailedRecorder.RecoveryOutcome.CANCELLED
                && eps.get(0).recoveryLength == -1;
        report("second alarm -> first episode CANCELLED, distinct from UNRECOVERED"
                + detail(eps), ok);
    }

    private static void testUnrecoveredIsDistinctFromNoDrop() {
        Harness h = new Harness();
        h.feed(300, true);
        h.feed(1, true, /*alarm=*/true);
        h.feed(12_000, false);             // never comes back within the 10k-instance budget
        h.rec.finalizeAtEnd(h.n, h.metrics);

        List<RunDetailedRecorder.RecoveryRow> eps = h.episodes();
        boolean ok = !eps.isEmpty()
                && eps.get(0).outcome == RunDetailedRecorder.RecoveryOutcome.UNRECOVERED
                && eps.get(0).maxDrop > 0.5;
        report("permanent collapse -> UNRECOVERED with a large maxDrop" + detail(eps), ok);
    }

    private static String detail(List<RunDetailedRecorder.RecoveryRow> eps) {
        if (eps.isEmpty()) return " [brak epizodow]";
        RunDetailedRecorder.RecoveryRow e = eps.get(0);
        return String.format(" [n=%d, outcome=%s, len=%d, toDrop=%d, maxDrop=%.4f]",
                eps.size(), e.outcome, e.recoveryLength, e.instancesToDrop, e.maxDrop);
    }

    private static void report(String name, boolean ok) {
        if (ok) { passed++; System.out.println("  [PASSED] " + name); }
        else    { failed++; System.out.println("  [FAILED] " + name); }
    }
}
