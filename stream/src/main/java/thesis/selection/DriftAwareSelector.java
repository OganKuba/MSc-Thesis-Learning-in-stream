package thesis.selection;

import thesis.discretization.PiDDiscretizer;

import java.util.Set;

/**
 * S4: the periodic channel of S3 plus an alarm channel. An alarm is accepted only if no
 * collection is running and a selected feature is among the drifting ones; then the next
 * wPostDrift rows are collected and the selection is replaced with their significance set.
 */
public class DriftAwareSelector extends AbstractPeriodicSelector {

    private final int wPostDrift;
    private final RowWindow postDrift;
    private boolean collecting;

    public DriftAwareSelector(int numFeatures, int numClasses, int periodN, int wPostDrift,
                              PiDDiscretizer discretizer, AdaptiveCount count) {
        super(numFeatures, numClasses, periodN, discretizer, count);
        if (wPostDrift < 50) throw new IllegalArgumentException("wPostDrift must be >= 50");
        this.wPostDrift = wPostDrift;
        this.postDrift = new RowWindow(wPostDrift);
    }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        initializeSelection(initialWindow, labels);
    }

    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        ensureInitialized();
        checkInstance(instance, classLabel);
        // 1. Alarm channel: start a post-drift collection if the alarm hits a selected feature.
        if (driftAlarm && !collecting && hitsSelection(driftingFeatures)) {
            postDrift.clear();
            collecting = true;
        }

        if (!observe(instance, classLabel)) return;

        // 2. After wPostDrift rows of a collection, replace the selection.
        if (collecting) {
            postDrift.push(instance, classLabel);
            if (postDrift.size() >= wPostDrift) {
                collecting = false;
                reselect(significantFeatures(windowPValues(postDrift)), "drift_alarm");
            }
        }

        // 3. Periodic channel: runs independently of the alarm channel.
        if (periodicTick()) reselectPeriodic();
    }

    @Override public boolean usesDriftAlarm() { return true; }

    /** True while the rows after an accepted alarm are being collected. */
    public boolean isCollecting() { return collecting; }

    /** True if one of the (valid) drifting features is currently selected. */
    private boolean hitsSelection(Set<Integer> driftingFeatures) {
        if (driftingFeatures == null) return false;
        for (int idx : selection) if (driftingFeatures.contains(idx)) return true;
        return false;
    }
}
