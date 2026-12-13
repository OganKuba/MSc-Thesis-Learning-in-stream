package thesis.selection;

import thesis.discretization.PiDDiscretizer;

import java.util.Set;

/**
 * S2: on an alarm, collects the next wPostDrift rows and then replaces the selection with the
 * significance set of those rows (G-test in the current Layer-1 grid, BH with hysteresis).
 * Alarms during a collection are ignored. The discretiser keeps learning from every row.
 */
public class AlarmTriggeredSelector extends AbstractSignificanceSelector {

    private final int wPostDrift;
    private final RowWindow postDrift;
    private boolean collecting;

    public AlarmTriggeredSelector(int numFeatures, int numClasses, int wPostDrift,
                                  PiDDiscretizer discretizer, AdaptiveCount count) {
        super(numFeatures, numClasses, discretizer, count);
        if (wPostDrift < 50) throw new IllegalArgumentException("wPostDrift must be >= 50, got " + wPostDrift);
        this.wPostDrift = wPostDrift;
        this.postDrift = new RowWindow(wPostDrift);
    }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        trainOnWarmup(initialWindow, labels, null);
        selection = significantFeatures();
        initialized = true;
    }

    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        ensureInitialized();
        checkInstance(instance, classLabel);

        // 1. An alarm is accepted only when no post-drift collection is running.
        if (driftAlarm && !collecting) {
            postDrift.clear();
            collecting = true;
        }

        // 2. The discretiser always learns; after wPostDrift rows the selection is replaced.
        if (allFinite(instance)) discretizer.update(instance, classLabel);
        if (!collecting) return;
        postDrift.push(instance, classLabel);
        if (postDrift.size() >= wPostDrift) {
            selection = significantFeatures(windowPValues(postDrift));
            collecting = false;
            lastSelectionTrigger = "drift_alarm";
        }
    }

    @Override public boolean usesDriftAlarm() { return true; }

    /** True while the rows after an accepted alarm are being collected. */
    public boolean isCollecting() { return collecting; }
}
