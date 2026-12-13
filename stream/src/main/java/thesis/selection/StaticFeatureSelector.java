package thesis.selection;

import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.AdaptiveFeatureCount;

import java.util.Arrays;
import java.util.Set;

/** S1: selects once on the warm-up window and never changes. */
public class StaticFeatureSelector extends AbstractSignificanceSelector {

    public StaticFeatureSelector(int numFeatures, int numClasses,
                                 PiDDiscretizer discretizer, AdaptiveCount count) {
        super(numFeatures, numClasses, discretizer, count);
    }

    /** Test hook: uses an explicit, non-empty selection instead of the warm-up test. */
    public void initializeWith(int[] explicitSelection) {
        if (initialized) throw new IllegalStateException("selector already initialized");
        if (explicitSelection == null || explicitSelection.length == 0)
            throw new IllegalArgumentException("explicit selection must not be empty");
        boolean[] seen = new boolean[numFeatures];
        for (int idx : explicitSelection) {
            if (idx < 0 || idx >= numFeatures)
                throw new IllegalArgumentException("selection index out of range: " + idx);
            if (seen[idx]) throw new IllegalArgumentException("duplicate selection index: " + idx);
            seen[idx] = true;
        }
        selection = explicitSelection.clone();
        Arrays.sort(selection);
        initialized = true;
    }

    /** The BH-significant features of the warm-up window (no hysteresis: no prior set). */
    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        trainOnWarmup(initialWindow, labels, null);
        selection = AdaptiveFeatureCount.selectByFDR(layer1PValues(), count.fdrQ(), count.kMin(), numFeatures);
        initialized = true;
    }

    /** Only validates the row: S1 never updates its discretiser or selection. */
    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        ensureInitialized();
        checkInstance(instance, classLabel);
    }
}
