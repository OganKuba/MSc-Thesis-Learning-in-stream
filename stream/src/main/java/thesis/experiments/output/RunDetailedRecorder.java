package thesis.experiments.output;

import thesis.evaluation.metrics.FeatureStabilityRatio;
import thesis.evaluation.metrics.MetricsCollector;
import thesis.models.driftaware.DAARFWrapper;
import thesis.models.driftaware.DriftActionSummary;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;

/**
 * Per-run event log behind the detailed CSVs: metric windows, drift alarms, selection changes,
 * importance snapshots, recovery after each alarm, and DA adaptation events. The runner calls
 * {@link #onInstance} once per labelled row; instance indices count rows from the stream start,
 * warm-up included.
 */
public final class RunDetailedRecorder {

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

    public long totalDriftCount;
    public long windowsEmitted;

    private long lastWindowEnd;
    private long windowDriftCount;

    private int[] lastSelection;
    private final FeatureStabilityRatio stability = new FeatureStabilityRatio();
    private long lastSelectionChangeInstance = -1;
    private final List<long[]> pendingDriftAfter = new ArrayList<>();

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

    /** Accuracy below baseline - 0.05 counts as a drop; back above it counts as recovered. */
    private final double recoveryTolerance = 0.05;
    /** Rows after the alarm within which a drop must recover. */
    private final int recoveryBudgetInstances = 10_000;
    /** Rows after the alarm within which a drop must start (2 windows). */
    private final int dropGraceInstances;

    // Ring of the last windowSize window-accuracy values: the baseline is the accuracy one
    // window before the alarm, so it is not yet affected by the drift being detected.

    private final double[] accHistory;
    private int accHistoryIdx;
    private int accHistoryCount;

    private boolean recoveryTracking;
    private boolean dropObserved;
    private long currentDriftId;
    private long currentDriftInstance;
    private long currentDropInstance;
    private double currentBaselineAcc;
    private double currentThresholdAcc;
    private double currentMaxDrop;
    private double currentRecoveryArea;
    private long driftCounter;

    // Known drifts: 1-based row of the first row of each drift (its start), and its width.
    private long[] trueDriftStarts = new long[0];
    private int trueDriftWidth = 1;
    private int nextTrueDrift;
    private boolean tdTracking;
    private boolean tdDropObserved;
    private long tdId;
    private long tdStart;
    private long tdDropInstance;
    private double tdBaseline;
    private double tdThreshold;
    private double tdMaxDrop;
    private double tdArea;
    private long tdAboveSince = -1;   // first row of the current stretch at or above the threshold
    private double lastWindowAcc = Double.NaN;
    private long lastWindowCount;

    public RunDetailedRecorder(int numFeatures, int windowSize) {
        this.numFeatures = numFeatures;
        this.windowSize = Math.max(1, windowSize);
        this.accHistory = new double[this.windowSize];
        this.dropGraceInstances = 2 * this.windowSize;
    }

    /**
     * Known drift points of the stream: {@code starts} are 1-based rows where each drift begins
     * (the centre minus half the width for a gradual drift), ascending.
     */
    public void setTrueDrifts(long[] starts, int width) {
        this.trueDriftStarts = starts == null ? new long[0] : starts.clone();
        Arrays.sort(this.trueDriftStarts);
        this.trueDriftWidth = Math.max(1, width);
    }

    /** Records the selection after the warm-up and starts the first metric window there. */
    public void onInitialSelection(long instanceIndex, int[] selection) {
        stability.update(selection == null ? new int[0] : selection);
        recordSelection(instanceIndex, "initial", selection, null);
        if (selection != null) lastSelection = selection.clone();
        this.lastSelectionChangeInstance = instanceIndex;
        this.lastWindowEnd = instanceIndex;
    }

    public void onInstance(long instanceIndex, int yTrue, int yPred,
                           int[] currentSelection, boolean driftAlarm,
                           Set<Integer> driftingFeatures,
                           MetricsCollector metrics) {
        onInstance(instanceIndex, yTrue, yPred, currentSelection, driftAlarm,
                driftingFeatures, metrics, null);
    }

    public void onInstance(long instanceIndex, int yTrue, int yPred,
                           int[] currentSelection, boolean driftAlarm,
                           Set<Integer> driftingFeatures,
                           MetricsCollector metrics,
                           String selectionTrigger) {
        onInstance(instanceIndex, yTrue, yPred, currentSelection, driftAlarm,
                driftingFeatures, metrics, selectionTrigger, true);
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
            windowDriftCount++;
            totalDriftCount++;
            recordDriftAlarm(instanceIndex, driftingFeatures, yTrue != yPred ? 1.0 : 0.0, windowAcc);
            startRecoveryTracking(instanceIndex);
        } else if (recoveryTracking) {
            trackRecovery(instanceIndex, windowAcc);
        }
        pushAccHistory(windowAcc);
        trackTrueDrift(instanceIndex, windowAcc);
        lastWindowAcc = windowAcc;
        lastWindowCount = metrics.getAccuracy().getCount();

        // 2. Fill in the accuracy one window after each earlier alarm.
        if (!pendingDriftAfter.isEmpty()) {
            Iterator<long[]> it = pendingDriftAfter.iterator();
            while (it.hasNext()) {
                long[] e = it.next();
                if (instanceIndex >= e[1]) {
                    driftAlarms.get((int) e[0]).windowAccuracyAfter = windowAcc;
                    it.remove();
                }
            }
        }

        // 3. Selection change row.
        if (currentSelection != null && !sameSelection(currentSelection, lastSelection)) {
            stability.update(currentSelection);
            String trigger;
            if (lastSelectionChangeInstance < 0) {
                trigger = "initial";
            } else if (!selectorDrivesModel) {
                trigger = "subspace_change";
            } else if (selectionTrigger != null && !selectionTrigger.isEmpty()) {
                trigger = selectionTrigger;
            } else {
                trigger = driftAlarm ? "drift_alarm" : "selection_change";
            }
            recordSelection(instanceIndex, trigger, currentSelection, driftingFeatures);
            lastSelection = currentSelection.clone();
            lastSelectionChangeInstance = instanceIndex;
        }

        // 4. Metric window row every windowSize rows.
        if (instanceIndex - lastWindowEnd >= windowSize) {
            MetricsCollector.Snapshot snap = metrics.snapshot();
            double throughput = snap.avgStepMicros() > 0.0
                    ? 1_000_000.0 / snap.avgStepMicros()
                    : 0.0;
            recordWindow(lastWindowEnd + 1, instanceIndex,
                    snap.accuracyWindow(), snap.kappa(), snap.kappaTemporal(),
                    snap.ramHoursGB(), snap.peakMB(), throughput, snap.avgPredictMicros());
            lastWindowEnd = instanceIndex;
            windowDriftCount = 0;
        }
    }

    private boolean sameSelection(int[] a, int[] b) {
        if (a == null && b == null) return true;
        if (a == null || b == null) return false;
        if (a.length != b.length) return false;
        int[] aa = a.clone();
        int[] bb = b.clone();
        Arrays.sort(aa);
        Arrays.sort(bb);
        return Arrays.equals(aa, bb);
    }

    private void recordWindow(long start, long end,
                              double accuracy, double kappa, double kappaTemporal,
                              double ramHoursGB, double peakMB, double throughput,
                              double predictLatencyMicros) {
        WindowRow r = new WindowRow();
        r.windowId = windowsEmitted++;
        r.startInstance = start;
        r.endInstance = end;
        r.accuracy = accuracy;
        r.kappa = kappa;
        r.kappaTemporal = kappaTemporal;
        r.ramHoursGB = ramHoursGB;
        r.peakMB = peakMB;
        r.throughput = throughput;
        r.predictLatencyMicros = predictLatencyMicros;
        r.driftCountInWindow = windowDriftCount;
        r.totalDriftCount = totalDriftCount;
        windows.add(r);
    }

    private void recordDriftAlarm(long instanceIndex, Set<Integer> drifting,
                                  double error, double windowAccuracyBefore) {
        DriftAlarmRow r = new DriftAlarmRow();
        r.instanceIndex = instanceIndex;
        r.globalAlarm = true;
        r.driftingFeatures = drifting == null || drifting.isEmpty()
                ? new int[0] : toSortedArray(drifting);
        r.numDriftingFeatures = r.driftingFeatures.length;
        r.errorAtAlarm = error;
        r.windowAccuracyBefore = windowAccuracyBefore;
        r.windowAccuracyAfter = Double.NaN;
        driftAlarms.add(r);
        pendingDriftAfter.add(new long[]{driftAlarms.size() - 1, instanceIndex + windowSize});
    }

    private void recordSelection(long instanceIndex, String trigger,
                                 int[] selection, Set<Integer> drifting) {
        SelectionRow r = new SelectionRow();
        r.instanceIndex = instanceIndex;
        r.triggerType = trigger;
        r.selectedFeatures = selection == null ? new int[0] : selection.clone();
        Arrays.sort(r.selectedFeatures);
        r.selectedFeatureCount = r.selectedFeatures.length;
        if (lastSelection != null) {
            int[] changed = diff(lastSelection, r.selectedFeatures);
            r.changedFeatures = changed;
            r.jaccardToPrevious = jaccard(lastSelection, r.selectedFeatures);
        } else {
            r.changedFeatures = new int[0];
            r.jaccardToPrevious = Double.NaN;
        }
        double avgStab = stability.getAverageRatio();
        r.stabilityRatio = Double.isNaN(avgStab) ? 1.0 : avgStab;
        selections.add(r);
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

    private void pushAccHistory(double windowAcc) {
        accHistory[accHistoryIdx] = windowAcc;
        accHistoryIdx = (accHistoryIdx + 1) % accHistory.length;
        if (accHistoryCount < accHistory.length) accHistoryCount++;
    }

    /** Window accuracy windowSize rows ago (the oldest in the ring), or fallback if none yet. */
    private double laggedAccuracy(double fallback) {
        if (accHistoryCount == 0) return fallback;
        double v = (accHistoryCount < accHistory.length)
                ? accHistory[0]                 // ring not yet wrapped: index 0 is the oldest
                : accHistory[accHistoryIdx];    // ring full: the write head points at the oldest
        return Double.isFinite(v) ? v : fallback;
    }

    private void startRecoveryTracking(long instanceIndex) {
        if (recoveryTracking) {
            finishRecovery(instanceIndex, RecoveryOutcome.CANCELLED);
        }
        // Before a full window has passed there is no baseline one window back (the ring would
        // hand the accuracy after a single row, 0 or 1): such alarms get no episode.
        if (accHistoryCount < accHistory.length) return;
        double baseline = laggedAccuracy(0.0);
        driftCounter++;
        currentDriftId = driftCounter;
        currentDriftInstance = instanceIndex;
        currentDropInstance = -1;
        currentBaselineAcc = Double.isFinite(baseline) ? baseline : 0.0;
        currentThresholdAcc = currentBaselineAcc - recoveryTolerance;
        currentMaxDrop = 0.0;
        currentRecoveryArea = 0.0;
        dropObserved = false;
        recoveryTracking = true;
    }

    /**
     * Per row after an alarm: accumulate the drop below baseline (max and area), then wait first
     * for the drop to start, then for accuracy to return above the threshold.
     */
    private void trackRecovery(long instanceIndex, double currentAcc) {
        if (!recoveryTracking) return;
        if (Double.isFinite(currentAcc)) {
            double drop = Math.max(0.0, currentBaselineAcc - currentAcc);
            if (drop > currentMaxDrop) currentMaxDrop = drop;
            currentRecoveryArea += drop;
        }
        long elapsed = instanceIndex - currentDriftInstance;

        if (!dropObserved) {
            if (Double.isFinite(currentAcc) && currentAcc < currentThresholdAcc) {
                dropObserved = true;
                currentDropInstance = instanceIndex;
            } else if (elapsed >= dropGraceInstances) {
                finishRecovery(instanceIndex, RecoveryOutcome.NO_DROP);
            }
            return;
        }

        if (Double.isFinite(currentAcc) && currentAcc >= currentThresholdAcc) {
            finishRecovery(instanceIndex, RecoveryOutcome.RECOVERED);
        } else if (elapsed >= recoveryBudgetInstances) {
            finishRecovery(instanceIndex, RecoveryOutcome.UNRECOVERED);
        }
    }

    private void finishRecovery(long instanceIndex, RecoveryOutcome outcome) {
        RecoveryRow r = new RecoveryRow();
        r.driftId = currentDriftId;
        r.driftInstance = currentDriftInstance;
        r.outcome = outcome;
        r.dropInstance = currentDropInstance;
        r.instancesToDrop = (currentDropInstance < 0) ? -1 : currentDropInstance - currentDriftInstance;
        if (outcome == RecoveryOutcome.RECOVERED) {
            r.recoveredInstance = instanceIndex;
            r.recoveryLength = instanceIndex - currentDriftInstance;
        } else {
            r.recoveredInstance = -1;
            r.recoveryLength = -1;
        }
        r.baselineAccuracyBeforeDrift = currentBaselineAcc;
        r.thresholdAccuracy = currentThresholdAcc;
        r.maxDrop = currentMaxDrop;
        r.areaUnderRecoveryCurve = currentRecoveryArea;
        recoveries.add(r);
        recoveryTracking = false;
    }

    /**
     * Recovery from a known drift, tracked from its start until the next one starts: the
     * baseline is the full window accuracy just before the start. A drop (below baseline - 0.05)
     * must begin within two windows plus the drift width, else NO_DROP (recovery length 0). After
     * a drop, RECOVERED once accuracy stays at the threshold for a full window (recovery at the
     * start of that stretch; still above when the episode is cut short also counts); still down
     * when the next drift starts or the stream ends is UNRECOVERED, with the rows so far as a
     * censored length. A drift
     * before the first full window has no baseline and is skipped.
     */
    private void trackTrueDrift(long instanceIndex, double acc) {
        if (nextTrueDrift < trueDriftStarts.length && instanceIndex >= trueDriftStarts[nextTrueDrift]) {
            if (tdTracking) {
                RecoveryOutcome o = openTrueDriftOutcome();
                finishTrueDrift(o == RecoveryOutcome.RECOVERED ? tdAboveSince : instanceIndex - 1, o);
            }
            nextTrueDrift++;
            if (lastWindowCount >= windowSize && Double.isFinite(lastWindowAcc)) {
                tdTracking = true;
                tdDropObserved = false;
                tdId = nextTrueDrift;
                tdStart = instanceIndex;
                tdDropInstance = -1;
                tdBaseline = lastWindowAcc;
                tdThreshold = tdBaseline - recoveryTolerance;
                tdMaxDrop = 0.0;
                tdArea = 0.0;
                tdAboveSince = -1;
            }
        }
        if (!tdTracking || !Double.isFinite(acc)) return;
        double drop = Math.max(0.0, tdBaseline - acc);
        if (drop > tdMaxDrop) tdMaxDrop = drop;
        tdArea += drop;
        if (!tdDropObserved) {
            if (acc < tdThreshold) {
                tdDropObserved = true;
                tdDropInstance = instanceIndex;
            } else if (instanceIndex - tdStart >= 2L * windowSize + trueDriftWidth) {
                finishTrueDrift(instanceIndex, RecoveryOutcome.NO_DROP);
            }
        } else if (acc >= tdThreshold) {
            // Recovered only once accuracy stays at the threshold for a full window (hysteresis):
            // a curve hovering at the threshold does not count as back. Recovery time = start of
            // that stretch.
            if (tdAboveSince < 0) tdAboveSince = instanceIndex;
            if (instanceIndex - tdAboveSince + 1 >= windowSize) finishTrueDrift(tdAboveSince, RecoveryOutcome.RECOVERED);
        } else {
            tdAboveSince = -1;
        }
    }

    /** Outcome of an episode cut short (next drift or stream end): back above the threshold or not. */
    private RecoveryOutcome openTrueDriftOutcome() {
        if (!tdDropObserved) return RecoveryOutcome.NO_DROP;
        return tdAboveSince >= 0 ? RecoveryOutcome.RECOVERED : RecoveryOutcome.UNRECOVERED;
    }

    private void finishTrueDrift(long instanceIndex, RecoveryOutcome outcome) {
        RecoveryRow r = new RecoveryRow();
        r.driftId = tdId;
        r.driftInstance = tdStart;
        r.outcome = outcome;
        r.dropInstance = tdDropInstance;
        r.instancesToDrop = tdDropInstance < 0 ? -1 : tdDropInstance - tdStart;
        r.recoveredInstance = outcome == RecoveryOutcome.RECOVERED ? instanceIndex : -1;
        r.recoveryLength = outcome == RecoveryOutcome.NO_DROP ? 0 : instanceIndex - tdStart;
        r.baselineAccuracyBeforeDrift = tdBaseline;
        r.thresholdAccuracy = tdThreshold;
        r.maxDrop = tdMaxDrop;
        r.areaUnderRecoveryCurve = tdArea;
        trueDriftRecoveries.add(r);
        tdTracking = false;
    }

    /** Closes the open recoveries, the last partial window and alarms still waiting for "after". */
    public void finalizeAtEnd(long lastInstance, MetricsCollector metrics) {
        double windowAcc = metrics.getAccuracy().getAccuracy();
        if (tdTracking) {
            RecoveryOutcome o = openTrueDriftOutcome();
            finishTrueDrift(o == RecoveryOutcome.RECOVERED ? tdAboveSince : lastInstance, o);
        }
        if (recoveryTracking) {
            finishRecovery(lastInstance,
                    dropObserved ? RecoveryOutcome.UNRECOVERED : RecoveryOutcome.NO_DROP);
        }
        if (lastInstance > lastWindowEnd) {
            MetricsCollector.Snapshot snap = metrics.snapshot();
            double throughput = snap.avgStepMicros() > 0.0
                    ? 1_000_000.0 / snap.avgStepMicros()
                    : 0.0;
            recordWindow(lastWindowEnd + 1, lastInstance,
                    snap.accuracyWindow(), snap.kappa(), snap.kappaTemporal(),
                    snap.ramHoursGB(), snap.peakMB(), throughput, snap.avgPredictMicros());
            lastWindowEnd = lastInstance;
        }
        for (long[] e : pendingDriftAfter) {
            DriftAlarmRow row = driftAlarms.get((int) e[0]);
            if (Double.isNaN(row.windowAccuracyAfter)) {
                row.windowAccuracyAfter = windowAcc;
            }
        }
        pendingDriftAfter.clear();
    }

    private static int[] toSortedArray(Set<Integer> s) {
        int[] out = new int[s.size()];
        int i = 0;
        for (Integer v : s) out[i++] = v == null ? -1 : v;
        Arrays.sort(out);
        return out;
    }

    /** Features added or removed (symmetric difference), ascending. */
    private static int[] diff(int[] prev, int[] curr) {
        BitSet pa = new BitSet();
        BitSet pb = new BitSet();
        for (int v : prev) if (v >= 0) pa.set(v);
        for (int v : curr) if (v >= 0) pb.set(v);
        BitSet sym = (BitSet) pa.clone();
        sym.xor(pb);
        int[] out = new int[sym.cardinality()];
        int j = 0;
        for (int i = sym.nextSetBit(0); i >= 0; i = sym.nextSetBit(i + 1)) out[j++] = i;
        return out;
    }

    private static double jaccard(int[] a, int[] b) {
        if ((a == null || a.length == 0) && (b == null || b.length == 0)) return 1.0;
        BitSet pa = new BitSet();
        BitSet pb = new BitSet();
        if (a != null) for (int v : a) if (v >= 0) pa.set(v);
        if (b != null) for (int v : b) if (v >= 0) pb.set(v);
        BitSet inter = (BitSet) pa.clone(); inter.and(pb);
        BitSet union = (BitSet) pa.clone(); union.or(pb);
        return union.cardinality() == 0 ? 1.0 : (double) inter.cardinality() / union.cardinality();
    }

    public double meanSelectedFeatureCount() {
        if (selections.isEmpty()) return Double.NaN;
        double s = 0.0;
        for (SelectionRow r : selections) s += r.selectedFeatureCount;
        return s / selections.size();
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
        double v = stability.getAverageRatio();
        return Double.isNaN(v) ? 1.0 : v;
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
