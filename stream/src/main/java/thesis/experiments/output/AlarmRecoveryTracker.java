package thesis.experiments.output;

import thesis.experiments.output.RunDetailedRecorder.RecoveryOutcome;
import thesis.experiments.output.RunDetailedRecorder.RecoveryRow;

import java.util.List;

/**
 * Recovery after each of the run's own alarms (a new alarm cancels the running episode). The
 * baseline is the window accuracy one window before the alarm, so it is not yet affected by the
 * drift being detected.
 */
final class AlarmRecoveryTracker {
    /** Rows after the alarm within which a drop must recover. */
    private static final int BUDGET_INSTANCES = 10_000;

    private final double tolerance;
    /** Rows after the alarm within which a drop must start (2 windows). */
    private final int dropGraceInstances;
    private final List<RecoveryRow> out;

    // Ring of the last windowSize window-accuracy values.
    private final double[] history;
    private int historyIdx;
    private int historyCount;

    private RecoveryEpisode current;
    private long counter;

    AlarmRecoveryTracker(int windowSize, double tolerance, List<RecoveryRow> out) {
        this.history = new double[windowSize];
        this.dropGraceInstances = 2 * windowSize;
        this.tolerance = tolerance;
        this.out = out;
    }

    /** One labelled row: start an episode on an alarm, otherwise advance the running one. */
    void onRow(long instanceIndex, boolean alarm, double windowAcc) {
        if (alarm) start(instanceIndex);
        else if (current != null) track(instanceIndex, windowAcc);
        push(windowAcc);
    }

    /** Closes a still-open episode at the end of the stream. */
    void finishAtEnd(long lastInstance) {
        if (current == null) return;
        finish(lastInstance, current.dropObserved ? RecoveryOutcome.UNRECOVERED : RecoveryOutcome.NO_DROP);
    }

    private void push(double windowAcc) {
        history[historyIdx] = windowAcc;
        historyIdx = (historyIdx + 1) % history.length;
        if (historyCount < history.length) historyCount++;
    }

    /** Window accuracy windowSize rows ago (the oldest in the full ring), or fallback if not finite. */
    private double laggedAccuracy(double fallback) {
        double v = history[historyIdx];   // ring full: the write head points at the oldest
        return Double.isFinite(v) ? v : fallback;
    }

    private void start(long instanceIndex) {
        if (current != null) finish(instanceIndex, RecoveryOutcome.CANCELLED);
        // Before a full window has passed there is no baseline one window back (the ring would
        // hand the accuracy after a single row, 0 or 1): such alarms get no episode.
        if (historyCount < history.length) return;
        current = new RecoveryEpisode(++counter, instanceIndex, laggedAccuracy(0.0), tolerance);
    }

    /**
     * Per row after an alarm: accumulate the drop below baseline (max and area), then wait first
     * for the drop to start, then for accuracy to return above the threshold.
     */
    private void track(long instanceIndex, double acc) {
        RecoveryEpisode e = current;
        e.accumulate(acc);
        long elapsed = instanceIndex - e.start;

        if (!e.dropObserved) {
            if (Double.isFinite(acc) && acc < e.threshold) {
                e.markDrop(instanceIndex);
            } else if (elapsed >= dropGraceInstances) {
                finish(instanceIndex, RecoveryOutcome.NO_DROP);
            }
            return;
        }

        if (Double.isFinite(acc) && acc >= e.threshold) {
            finish(instanceIndex, RecoveryOutcome.RECOVERED);
        } else if (elapsed >= BUDGET_INSTANCES) {
            finish(instanceIndex, RecoveryOutcome.UNRECOVERED);
        }
    }

    private void finish(long instanceIndex, RecoveryOutcome outcome) {
        boolean recovered = outcome == RecoveryOutcome.RECOVERED;
        out.add(current.toRow(outcome,
                recovered ? instanceIndex : -1,
                recovered ? instanceIndex - current.start : -1));
        current = null;
    }
}
