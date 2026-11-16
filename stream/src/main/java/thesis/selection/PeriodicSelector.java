package thesis.selection;

import thesis.discretization.PiDDiscretizer;

import java.util.Set;

/** S3: every periodN rows, replaces the selection with the significance set of the last periodN rows. */
public class PeriodicSelector extends AbstractPeriodicSelector {

    public PeriodicSelector(int numFeatures, int numClasses, int periodN,
                            PiDDiscretizer discretizer, AdaptiveCount count) {
        super(numFeatures, numClasses, periodN, discretizer, count);
    }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        initializeSelection(initialWindow, labels);
    }

    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        ensureInitialized();
        checkInstance(instance, classLabel);
        if (!observe(instance, classLabel)) return;
        if (periodicTick()) reselectPeriodic();
    }
}
