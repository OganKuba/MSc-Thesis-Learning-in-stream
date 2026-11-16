package thesis.selection;

import thesis.discretization.PiDDiscretizer;

import java.util.Set;

/**
 * S2: on an accepted alarm, decays the histograms of the drifting features (all features if none
 * are given), collects wPostDrift rows and then replaces the selection with the significance set.
 * Alarms during a collection are ignored.
 */
public class AlarmTriggeredSelector extends AbstractSignificanceSelector {

    public static final double DEFAULT_DRIFT_DECAY = 0.05;

    private final int wPostDrift;
    private final double driftDecay;

    private boolean collecting;
    private int collected;

    public AlarmTriggeredSelector(int numFeatures, int numClasses, int wPostDrift,
                                  PiDDiscretizer discretizer, double driftDecay, AdaptiveCount count) {
        super(numFeatures, numClasses, discretizer, count);
        if (wPostDrift < 50) throw new IllegalArgumentException("wPostDrift must be >= 50, got " + wPostDrift);
        if (!(driftDecay > 0.0 && driftDecay <= 1.0))
            throw new IllegalArgumentException("driftDecay must be in (0,1], got " + driftDecay);
        this.wPostDrift = wPostDrift;
        this.driftDecay = driftDecay;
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
            applyDriftDecay(driftingFeatures);
            collecting = true;
            collected = 0;
        }

        // 2. The discretiser always learns; after wPostDrift rows the selection is replaced.
        if (allFinite(instance)) discretizer.update(instance, classLabel);
        if (collecting && ++collected >= wPostDrift) {
            selection = significantFeatures();
            collecting = false;
            collected = 0;
            lastSelectionTrigger = "drift_alarm";
        }
    }

    /** True while the rows after an accepted alarm are being collected. */
    public boolean isCollecting() { return collecting; }

    /** Decays the histograms of the drifting features, or of all features if none are given. */
    private void applyDriftDecay(Set<Integer> driftingFeatures) {
        if (driftingFeatures != null && !driftingFeatures.isEmpty()) {
            for (int idx : driftingFeatures) {
                if (idx >= 0 && idx < numFeatures) discretizer.softResetFeature(idx, driftDecay);
            }
        } else {
            for (int i = 0; i < numFeatures; i++) {
                discretizer.softResetFeature(i, driftDecay);
            }
        }
    }
}
