package thesis.experiments.output;

import thesis.experiments.output.RunDetailedRecorder.RecoveryOutcome;
import thesis.experiments.output.RunDetailedRecorder.RecoveryRow;

/**
 * One open recovery episode (after an alarm or a known drift): the baseline it is measured
 * against and the drop below it accumulated so far. Both recovery trackers use it, so the row
 * layout is built in one place.
 */
final class RecoveryEpisode {
    final long id;
    final long start;
    final double baseline;
    final double threshold;
    long dropInstance = -1;
    boolean dropObserved;
    double maxDrop;
    double area;

    RecoveryEpisode(long id, long start, double baseline, double tolerance) {
        this.id = id;
        this.start = start;
        this.baseline = baseline;
        this.threshold = baseline - tolerance;
    }

    /** Adds one row's drop below baseline to the max and the area; non-finite accuracy is skipped. */
    void accumulate(double acc) {
        if (!Double.isFinite(acc)) return;
        double drop = Math.max(0.0, baseline - acc);
        if (drop > maxDrop) maxDrop = drop;
        area += drop;
    }

    void markDrop(long instanceIndex) {
        dropObserved = true;
        dropInstance = instanceIndex;
    }

    RecoveryRow toRow(RecoveryOutcome outcome, long recoveredInstance, long recoveryLength) {
        RecoveryRow r = new RecoveryRow();
        r.driftId = id;
        r.driftInstance = start;
        r.outcome = outcome;
        r.dropInstance = dropInstance;
        r.instancesToDrop = dropInstance < 0 ? -1 : dropInstance - start;
        r.recoveredInstance = recoveredInstance;
        r.recoveryLength = recoveryLength;
        r.baselineAccuracyBeforeDrift = baseline;
        r.thresholdAccuracy = threshold;
        r.maxDrop = maxDrop;
        r.areaUnderRecoveryCurve = area;
        return r;
    }
}
