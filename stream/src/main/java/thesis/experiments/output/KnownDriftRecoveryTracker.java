package thesis.experiments.output;

import thesis.experiments.output.RunDetailedRecorder.RecoveryOutcome;
import thesis.experiments.output.RunDetailedRecorder.RecoveryRow;

import java.util.Arrays;
import java.util.List;

/**
 * Recovery from a known drift, tracked from its start until the next one starts: the baseline is
 * the full window accuracy just before the start. A drop (below baseline - tolerance) must begin
 * within two windows plus the drift width, else NO_DROP (recovery length 0). After a drop,
 * RECOVERED once accuracy stays at the threshold for a full window (recovery at the start of that
 * stretch; still above when the episode is cut short also counts); still down when the next drift
 * starts or the stream ends is UNRECOVERED, with the rows so far as a censored length. A drift
 * before the first full window has no baseline and is skipped.
 */
final class KnownDriftRecoveryTracker {
    private final int windowSize;
    private final double tolerance;
    private final List<RecoveryRow> out;

    // 1-based row of the first row of each drift (its start), ascending, and the drift width.
    private long[] starts = new long[0];
    private int width = 1;
    private int next;

    private RecoveryEpisode current;
    private long aboveSince = -1;   // first row of the current stretch at or above the threshold
    private double lastWindowAcc = Double.NaN;
    private long lastWindowCount;

    KnownDriftRecoveryTracker(int windowSize, double tolerance, List<RecoveryRow> out) {
        this.windowSize = windowSize;
        this.tolerance = tolerance;
        this.out = out;
    }

    void setDrifts(long[] starts, int width) {
        this.starts = starts == null ? new long[0] : starts.clone();
        Arrays.sort(this.starts);
        this.width = Math.max(1, width);
    }

    /** {@code windowCount}: rows in the metrics window behind {@code acc}. */
    void onRow(long instanceIndex, double acc, long windowCount) {
        advance(instanceIndex, acc);
        lastWindowAcc = acc;
        lastWindowCount = windowCount;
    }

    /** Closes a still-open episode at the end of the stream. */
    void finishAtEnd(long lastInstance) {
        if (current != null) finishCutShort(lastInstance);
    }

    private void advance(long instanceIndex, double acc) {
        if (next < starts.length && instanceIndex >= starts[next]) {
            if (current != null) finishCutShort(instanceIndex - 1);
            next++;
            // The baseline is the window accuracy of the previous row, once it covered a full window.
            if (lastWindowCount >= windowSize && Double.isFinite(lastWindowAcc)) {
                current = new RecoveryEpisode(next, instanceIndex, lastWindowAcc, tolerance);
                aboveSince = -1;
            }
        }
        if (current == null || !Double.isFinite(acc)) return;
        RecoveryEpisode e = current;
        e.accumulate(acc);
        if (!e.dropObserved) {
            if (acc < e.threshold) {
                e.markDrop(instanceIndex);
            } else if (instanceIndex - e.start >= 2L * windowSize + width) {
                finish(instanceIndex, RecoveryOutcome.NO_DROP);
            }
        } else if (acc >= e.threshold) {
            // Recovered only once accuracy stays at the threshold for a full window (hysteresis):
            // a curve hovering at the threshold does not count as back. Recovery time = start of
            // that stretch.
            if (aboveSince < 0) aboveSince = instanceIndex;
            if (instanceIndex - aboveSince + 1 >= windowSize) finish(aboveSince, RecoveryOutcome.RECOVERED);
        } else {
            aboveSince = -1;
        }
    }

    /** Episode cut short (next drift or stream end): back above the threshold or not. */
    private void finishCutShort(long lastRow) {
        RecoveryOutcome o;
        if (!current.dropObserved) o = RecoveryOutcome.NO_DROP;
        else o = aboveSince >= 0 ? RecoveryOutcome.RECOVERED : RecoveryOutcome.UNRECOVERED;
        finish(o == RecoveryOutcome.RECOVERED ? aboveSince : lastRow, o);
    }

    /** {@code instanceIndex}: the recovery row for RECOVERED, else the last row of the episode. */
    private void finish(long instanceIndex, RecoveryOutcome outcome) {
        out.add(current.toRow(outcome,
                outcome == RecoveryOutcome.RECOVERED ? instanceIndex : -1,
                outcome == RecoveryOutcome.NO_DROP ? 0 : instanceIndex - current.start));
        current = null;
    }
}
