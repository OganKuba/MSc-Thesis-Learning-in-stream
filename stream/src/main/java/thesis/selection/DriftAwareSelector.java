package thesis.selection;

import thesis.discretization.PiDDiscretizer;

import java.util.LinkedHashSet;
import java.util.Set;

/**
 * S4: the periodic channel of S3 plus an alarm channel. An alarm is accepted only if no
 * collection is running and a selected feature is among the drifting ones; then the histograms of
 * the drifting features are decayed and, after wPostDrift rows, the selection is replaced with the
 * significance set.
 */
public class DriftAwareSelector extends AbstractPeriodicSelector {

    public static final double DEFAULT_DRIFT_DECAY = 0.05;

    private final int wPostDrift;
    private final double driftDecay;

    private boolean collecting;
    private int collected;

    public DriftAwareSelector(int numFeatures, int numClasses, int periodN, int wPostDrift,
                              PiDDiscretizer discretizer, double driftDecay, AdaptiveCount count) {
        super(numFeatures, numClasses, periodN, discretizer, count);
        if (wPostDrift < 50) throw new IllegalArgumentException("wPostDrift must be >= 50");
        if (!(driftDecay > 0.0 && driftDecay <= 1.0))
            throw new IllegalArgumentException("driftDecay must be in (0,1]");
        this.wPostDrift = wPostDrift;
        this.driftDecay = driftDecay;
    }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        initializeSelection(initialWindow, labels);
    }

    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        ensureInitialized();
        checkInstance(instance, classLabel);
        // 1. Alarm channel: maybe start a post-drift collection.
        if (driftAlarm && !collecting) handleAlarm(driftingFeatures);

        if (!observe(instance, classLabel)) return;

        // 2. After wPostDrift rows of a collection, replace the selection.
        if (collecting && ++collected >= wPostDrift) {
            collecting = false;
            collected = 0;
            reselectSignificant("drift_alarm");
        }

        // 3. Periodic channel: runs independently of the alarm channel.
        if (periodicTick()) reselectSignificant("periodic");
    }

    /** True while the rows after an accepted alarm are being collected. */
    public boolean isCollecting() { return collecting; }

    /**
     * Accepts an alarm only if a selected feature drifts; then decays the histograms of all
     * drifting features and starts the post-drift collection.
     */
    private void handleAlarm(Set<Integer> driftingFeatures) {
        Set<Integer> drifting = new LinkedHashSet<>();
        if (driftingFeatures != null) {
            for (Integer idx : driftingFeatures) {
                if (idx != null && idx >= 0 && idx < numFeatures) drifting.add(idx);
            }
        }
        boolean selectedDrifts = false;
        for (int idx : selection) if (drifting.contains(idx)) selectedDrifts = true;
        if (!selectedDrifts) return;   // no drifting features, or none of them selected
        for (int idx : drifting) discretizer.softResetFeature(idx, driftDecay);
        collecting = true;
        collected = 0;
    }
}
