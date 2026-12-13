package thesis.selection;

import thesis.discretization.PiDDiscretizer;

import java.util.Set;

/**
 * S4: selection on the selector's own TV-PiD Layer 1 counts, which forget slowly, while the
 * features localised by an alarm forget at once.
 * <ul>
 *   <li>Periodic channel: every periodN rows all counts are multiplied by {@code decay} (so they
 *       cover about periodN / (1 - decay) recent rows) and the selection is replaced by their
 *       significance set.</li>
 *   <li>Alarm channel: an alarm is accepted only if no collection is running and a selected
 *       feature is among the drifting ones (D). The counts of every feature in D are then zeroed
 *       (the grid is kept), so these features are judged on post-drift rows only, and after
 *       wPostDrift rows the selection is replaced by the significance set of the counts.</li>
 * </ul>
 * With {@code resetDrifting = false} an accepted alarm zeroes nothing (control variant).
 */
public class DriftAwareSelector extends AbstractPeriodicSelector {

    public static final double DEFAULT_DECAY = 0.9;

    private final int wPostDrift;
    private final double decay;
    private final boolean resetDrifting;
    private boolean collecting;
    private int collected;

    public DriftAwareSelector(int numFeatures, int numClasses, int periodN, int wPostDrift,
                              PiDDiscretizer discretizer, AdaptiveCount count) {
        this(numFeatures, numClasses, periodN, wPostDrift, DEFAULT_DECAY, true, discretizer, count);
    }

    public DriftAwareSelector(int numFeatures, int numClasses, int periodN, int wPostDrift,
                              double decay, boolean resetDrifting,
                              PiDDiscretizer discretizer, AdaptiveCount count) {
        super(numFeatures, numClasses, periodN, discretizer, count);
        if (wPostDrift < 50) throw new IllegalArgumentException("wPostDrift must be >= 50");
        if (!(decay > 0.0 && decay <= 1.0)) throw new IllegalArgumentException("decay must be in (0,1]");
        this.wPostDrift = wPostDrift;
        this.decay = decay;
        this.resetDrifting = resetDrifting;
    }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        initializeSelection(initialWindow, labels);
    }

    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        ensureInitialized();
        checkInstance(instance, classLabel);
        // 1. Alarm channel: if the alarm hits a selected feature, the features in D forget their past.
        if (driftAlarm && !collecting && hitsSelection(driftingFeatures)) {
            collecting = true;
            collected = 0;
            if (resetDrifting) {
                for (int f : driftingFeatures) if (f >= 0 && f < numFeatures) scaleCounts(f, 0.0);
            }
        }

        if (!observe(instance, classLabel)) return;

        // 2. After wPostDrift rows of a collection, replace the selection.
        if (collecting && ++collected >= wPostDrift) {
            collecting = false;
            reselect(significantFeatures(layer1PValues()), "drift_alarm");
        }

        // 3. Periodic channel: all counts forget a little, then the selection is replaced.
        if (periodicTick()) {
            for (int f = 0; f < numFeatures; f++) scaleCounts(f, decay);
            reselect(significantFeatures(layer1PValues()), "periodic");
        }
    }

    private void scaleCounts(int feature, double factor) {
        var l1 = discretizer.getFeature(feature).getLayer1();
        if (l1 != null) l1.scale(factor);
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
