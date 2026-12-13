package thesis.experiments.output;

import thesis.metrics.MetricsCollector;
import thesis.models.driftaware.DAARFWrapper;
import thesis.models.driftaware.DriftActionSummary;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.List;
import java.util.Set;

/**
 * Per-run event log behind the detailed CSVs: metric windows, drift alarms, selection changes,
 * importance snapshots, recovery after each alarm and after each known drift, and DA adaptation
 * events. The runner calls {@link #onInstance} once per labelled row; instance indices count rows
 * from the stream start, warm-up included. Each concern lives in its own helper of this package;
 * this class routes the events and owns the row lists the CSV writer reads.
 */
public final class RunDetailedRecorder {

    /** Accuracy below baseline - 0.05 counts as a drop; back above it counts as recovered. */
    private static final double RECOVERY_TOLERANCE = 0.05;

    // No run names here: a shared run's recorder serves several blocks; names come from RunResult.
    public final int numFeatures;
    public final int windowSize;

    public final List<WindowRow> windows = new ArrayList<>();
    public final List<DriftAlarmRow> driftAlarms = new ArrayList<>();
    public final List<SelectionRow> selections = new ArrayList<>();
    public final List<ImportanceRow> importanceSnapshots = new ArrayList<>();
    /** Recovery after each of the run's own alarms (descriptive: alarms differ between variants). */
    public final List<RecoveryRow> recoveries = new ArrayList<>();
    /**
     * Recovery after each known drift of the stream, the same episodes for every variant; these
     * feed the run's recovery metrics. Empty for streams without known drift points.
     */
    public final List<RecoveryRow> trueDriftRecoveries = new ArrayList<>();
    public final List<AdaptationRow> adaptations = new ArrayList<>();

    /** Last row of the run, set by {@link #finalizeAtEnd}. */
    private long lastInstance;

    private final WindowLog windowLog;
    private final AlarmLog alarmLog;
    private final SelectionLog selectionLog;
    private final AlarmRecoveryTracker alarmRecovery;
    private final KnownDriftRecoveryTracker knownDriftRecovery;

    /**
     * RECOVERED: accuracy fell below the threshold and came back. UNRECOVERED: it fell and did
     * not come back within the budget (or before the end). NO_DROP: it never fell within the
     * grace period. CANCELLED: a new alarm came first.
     */
    public enum RecoveryOutcome {
        RECOVERED,
        UNRECOVERED,
        NO_DROP,
        CANCELLED
    }

    public RunDetailedRecorder(int numFeatures, int windowSize) {
        this.numFeatures = numFeatures;
        this.windowSize = Math.max(1, windowSize);
        this.windowLog = new WindowLog(this.windowSize, windows);
        this.alarmLog = new AlarmLog(this.windowSize, driftAlarms);
        this.selectionLog = new SelectionLog(selections);
        this.alarmRecovery = new AlarmRecoveryTracker(this.windowSize, RECOVERY_TOLERANCE, recoveries);
        this.knownDriftRecovery = new KnownDriftRecoveryTracker(this.windowSize, RECOVERY_TOLERANCE,
                trueDriftRecoveries);
    }

    /**
     * Known drift points of the stream: {@code starts} are 1-based rows where each drift begins
     * (the centre minus half the width for a gradual drift), ascending.
     */
    public void setTrueDrifts(long[] starts, int width) {
        knownDriftRecovery.setDrifts(starts, width);
    }

    /** Records the selection after the warm-up and starts the first metric window there. */
    public void onInitialSelection(long instanceIndex, int[] selection) {
        selectionLog.initial(instanceIndex, selection);
        windowLog.startAfter(instanceIndex);
    }

    /** Shorthand for a selector that drives the model, without a trigger label (used by the tests). */
    public void onInstance(long instanceIndex, int yTrue, int yPred,
                           int[] currentSelection, boolean driftAlarm,
                           Set<Integer> driftingFeatures,
                           MetricsCollector metrics) {
        onInstance(instanceIndex, yTrue, yPred, currentSelection, driftAlarm,
                driftingFeatures, metrics, null, true);
    }

    /**
     * Logs one labelled row; {@code metrics} must already include it.
     *
     * @param selectionTrigger    the selector's last trigger, used to label a selection change
     * @param selectorDrivesModel false for DA ensembles: their changes are logged as "subspace_change"
     */
    public void onInstance(long instanceIndex, int yTrue, int yPred,
                           int[] currentSelection, boolean driftAlarm,
                           Set<Integer> driftingFeatures,
                           MetricsCollector metrics,
                           String selectionTrigger,
                           boolean selectorDrivesModel) {
        double windowAcc = metrics.getAccuracy().getAccuracy();

        // 1. Alarm row and recovery tracking (a new alarm cancels the running one).
        if (driftAlarm) {
            windowLog.onAlarm();
            alarmLog.record(instanceIndex, driftingFeatures, yTrue != yPred ? 1.0 : 0.0, windowAcc);
        }
        alarmRecovery.onRow(instanceIndex, driftAlarm, windowAcc);
        knownDriftRecovery.onRow(instanceIndex, windowAcc, metrics.getAccuracy().getCount());

        // 2. Fill in the accuracy one window after each earlier alarm.
        alarmLog.fillDue(instanceIndex, windowAcc);

        // 3. Selection change row.
        if (selectionLog.differs(currentSelection)) {
            String trigger;
            if (!selectorDrivesModel) {
                trigger = "subspace_change";
            } else if (selectionTrigger != null && !selectionTrigger.isEmpty()) {
                trigger = selectionTrigger;
            } else {
                trigger = driftAlarm ? "drift_alarm" : "selection_change";
            }
            selectionLog.change(instanceIndex, trigger, currentSelection, driftingFeatures);
        }

        // 4. Metric window row every windowSize rows.
        windowLog.closeIfDue(instanceIndex, metrics);
    }

    /** One row per feature: importance, its rank (0 = most important), selected and drifting flags. */
    public void onImportanceSnapshot(long instanceIndex, double[] importance,
                                     int[] selection, Set<Integer> drifting) {
        if (importance == null) return;
        BitSet selSet = new BitSet(numFeatures);
        if (selection != null) for (int s : selection) if (s >= 0 && s < numFeatures) selSet.set(s);
        BitSet driftSet = new BitSet(numFeatures);
        if (drifting != null) for (Integer d : drifting) if (d != null && d >= 0 && d < numFeatures) driftSet.set(d);
        Integer[] order = new Integer[importance.length];
        for (int i = 0; i < importance.length; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Double.compare(importance[b], importance[a]));
        int[] rankOf = new int[importance.length];
        for (int r = 0; r < order.length; r++) rankOf[order[r]] = r;
        for (int i = 0; i < importance.length; i++) {
            ImportanceRow row = new ImportanceRow();
            row.instanceIndex = instanceIndex;
            row.featureIndex = i;
            row.importance = importance[i];
            row.rank = rankOf[i];
            row.isSelected = selSet.get(i);
            row.isDrifting = driftSet.get(i);
            importanceSnapshots.add(row);
        }
    }

    /** One DA-SRP external reaction, with the action, overlap and subspace size per learner. */
    public void onDASRPEvent(long instanceIndex, DriftActionSummary summary) {
        AdaptationRow r = new AdaptationRow();
        r.instanceIndex = instanceIndex;
        r.eventType = "da_drift";
        r.keptCount = summary == null ? 0 : summary.getKeptCount();
        r.surgicalCount = summary == null ? 0 : summary.getSurgicalCount();
        r.fullReplacementCount = summary == null ? 0 : summary.getFullCount();
        r.noReplacementCount = summary == null ? 0 : summary.getNoReplacementCount();
        r.extKeepCount = 0;
        r.extFullCount = 0;
        r.perLearnerAction = encodeActions(summary);
        r.perLearnerOverlap = encodeInts(summary == null ? null : summary.getOverlapCounts());
        r.perLearnerSubspace = encodeInts(summary == null ? null : summary.getSubspaceSizes());
        adaptations.add(r);
    }

    /** Per-learner actions as "K|S|F|N..." (keep, surgical, full, no replacement). */
    private static String encodeActions(DriftActionSummary s) {
        if (s == null) return "";
        DriftActionSummary.Action[] actions = s.getPerLearner();
        StringBuilder sb = new StringBuilder(actions.length * 2);
        for (int i = 0; i < actions.length; i++) {
            if (i > 0) sb.append('|');
            switch (actions[i]) {
                case KEEP:           sb.append('K'); break;
                case SURGICAL:       sb.append('S'); break;
                case FULL:           sb.append('F'); break;
                case NO_REPLACEMENT: sb.append('N'); break;
            }
        }
        return sb.toString();
    }

    private static String encodeInts(int[] values) {
        if (values == null || values.length == 0) return "";
        StringBuilder sb = new StringBuilder(values.length * 3);
        for (int i = 0; i < values.length; i++) {
            if (i > 0) sb.append('|');
            sb.append(values[i]);
        }
        return sb.toString();
    }

    /**
     * DA-ARF counter changes since the previous event. The DA-SRP columns are reused:
     * kept = background promotions and full_replacement = intrinsic resets (both internal, per
     * learner ADWIN); ext_keep / ext_full are external reactions (surgical / no_replacement stay 0).
     */
    public void onDAARFEvent(long instanceIndex, DAARFWrapper.Counters delta) {
        AdaptationRow r = new AdaptationRow();
        r.instanceIndex = instanceIndex;
        r.eventType = "da_arf";
        r.keptCount = delta.bkgPromotions();
        r.fullReplacementCount = delta.intrinsicFullReset();
        r.extKeepCount = delta.extKeep();
        r.extFullCount = delta.extFull();
        adaptations.add(r);
    }

    /** Closes the open recoveries, the last partial window and alarms still waiting for "after". */
    public void finalizeAtEnd(long lastInstance, MetricsCollector metrics) {
        this.lastInstance = lastInstance;
        double windowAcc = metrics.getAccuracy().getAccuracy();
        knownDriftRecovery.finishAtEnd(lastInstance);
        alarmRecovery.finishAtEnd(lastInstance);
        windowLog.flush(lastInstance, metrics);
        alarmLog.fillRemaining(windowAcc);
    }

    /**
     * Mean number of selected features over the evaluated rows: each selection counts for the rows
     * after it, up to the next one (a selection logged at row i predicts from row i + 1 on).
     */
    public double meanSelectedFeatureCount() {
        double weighted = 0.0;
        long rows = 0;
        for (int i = 0; i < selections.size(); i++) {
            SelectionRow r = selections.get(i);
            long end = i + 1 < selections.size() ? selections.get(i + 1).instanceIndex : lastInstance;
            weighted += (double) r.selectedFeatureCount * (end - r.instanceIndex);
            rows += end - r.instanceIndex;
        }
        return rows <= 0 ? Double.NaN : weighted / rows;
    }

    /**
     * Mean recovery length over the known drifts (RECOVERED: rows to recovery, UNRECOVERED: the
     * censored rows until the next drift or the end, NO_DROP: 0); NaN without known drifts.
     */
    public double meanRecoveryLength() {
        if (trueDriftRecoveries.isEmpty()) return Double.NaN;
        double s = 0.0;
        for (RecoveryRow r : trueDriftRecoveries) s += r.recoveryLength;
        return s / trueDriftRecoveries.size();
    }

    /** Mean max accuracy drop over the known drifts; NaN without known drifts. */
    public double meanMaxDrop() {
        if (trueDriftRecoveries.isEmpty()) return Double.NaN;
        double s = 0.0;
        for (RecoveryRow r : trueDriftRecoveries) s += r.maxDrop;
        return s / trueDriftRecoveries.size();
    }

    /** Known drifts with this outcome. */
    public long recoveryOutcomeCount(RecoveryOutcome outcome) {
        long n = 0;
        for (RecoveryRow r : trueDriftRecoveries) if (r.outcome == outcome) n++;
        return n;
    }

    /** Selection changes after the initial selection. */
    public long selectionChangeCount() {
        long c = 0;
        for (SelectionRow r : selections) if (!"initial".equals(r.triggerType)) c++;
        return c;
    }

    /** Mean windowed accuracy over the run (see {@link #meanOverWindows}). */
    public double meanWindowedAccuracy() { return meanOverWindows(w -> w.accuracy); }

    /** Mean windowed kappa over the run (see {@link #meanOverWindows}). */
    public double meanWindowedKappa() { return meanOverWindows(w -> w.kappa); }

    /** Mean windowed temporal kappa over the run (see {@link #meanOverWindows}). */
    public double meanWindowedTemporalKappa() { return meanOverWindows(w -> w.kappaTemporal); }

    /**
     * Mean of a windowed metric over the run's full windows (windowSize rows each, so no row is
     * counted twice). The last, shorter window is left out: its value covers the last windowSize
     * rows, half of them already in the previous window. A run without a full window uses all.
     */
    private double meanOverWindows(java.util.function.ToDoubleFunction<WindowRow> metric) {
        double s = 0.0, sAll = 0.0;
        int n = 0, nAll = 0;
        for (WindowRow w : windows) {
            double v = metric.applyAsDouble(w);
            if (!Double.isFinite(v)) continue;
            sAll += v; nAll++;
            if (w.endInstance - w.startInstance + 1 >= windowSize) { s += v; n++; }
        }
        if (n > 0) return s / n;
        return nAll == 0 ? Double.NaN : sAll / nAll;
    }

    public double averageStabilityRatio() {
        return selectionLog.averageStabilityRatio();
    }

    /** Metrics at the end of one window of windowSize rows; accuracy and kappa are windowed. */
    public static final class WindowRow {
        public long windowId;
        public long startInstance;
        public long endInstance;
        public double accuracy;
        public double kappa;
        public double kappaTemporal;
        public double ramHoursGB;
        public double peakMB;
        /** Rows per second of step time (predict + learn), averaged over the run so far. */
        public double throughput;
        public double predictLatencyMicros;
        public long driftCountInWindow;
        public long totalDriftCount;
    }

    /** One global alarm; accuracies are windowed, "after" is taken windowSize rows later. */
    public static final class DriftAlarmRow {
        public long instanceIndex;
        public boolean globalAlarm;
        public int[] driftingFeatures;
        public int numDriftingFeatures;
        public double errorAtAlarm;
        public double windowAccuracyBefore;
        public double windowAccuracyAfter;
    }

    /** One selection change; stabilityRatio is the run average so far. */
    public static final class SelectionRow {
        public long instanceIndex;
        public String triggerType;
        public int[] selectedFeatures;
        public int selectedFeatureCount;
        public int[] changedFeatures;
        public double jaccardToPrevious;
        public double stabilityRatio;
    }

    public static final class ImportanceRow {
        public long instanceIndex;
        public int featureIndex;
        public double importance;
        public int rank;
        public boolean isSelected;
        public boolean isDrifting;
    }

    /** Recovery after one alarm; -1 marks values that do not apply to the outcome. */
    public static final class RecoveryRow {
        public long driftId;
        public long driftInstance;
        public long dropInstance;
        public long instancesToDrop;
        public long recoveredInstance;
        public long recoveryLength;
        public RecoveryOutcome outcome = RecoveryOutcome.NO_DROP;
        public double baselineAccuracyBeforeDrift;
        public double thresholdAccuracy;
        public double maxDrop;
        /** Sum over rows of max(0, baseline - window accuracy) until the outcome. */
        public double areaUnderRecoveryCurve;
    }

    /** One adaptation event of a DA ensemble (see onDASRPEvent / onDAARFEvent for the columns). */
    public static final class AdaptationRow {
        public long instanceIndex;
        public String eventType;
        public long keptCount;
        public long surgicalCount;
        public long fullReplacementCount;
        public long noReplacementCount;
        public long extKeepCount;
        public long extFullCount;
        public String perLearnerAction = "";
        public String perLearnerOverlap = "";
        public String perLearnerSubspace = "";
    }
}
