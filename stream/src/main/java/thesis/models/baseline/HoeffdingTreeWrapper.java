package thesis.models.baseline;

import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.classifiers.trees.HoeffdingTree;
import thesis.selection.FeatureSelector;

/** MOA Hoeffding Tree on the selector's current feature subset. */
public class HoeffdingTreeWrapper extends FilteredModelWrapper {

    public HoeffdingTreeWrapper(FeatureSelector selector, InstancesHeader fullHeader,
                                int gracePeriod, double splitConfidence, int seed) {
        super(selector, fullHeader, true, "_ht",
                () -> newTree(gracePeriod, splitConfidence, seed));
    }

    private static HoeffdingTree newTree(int gracePeriod, double splitConfidence, int seed) {
        if (gracePeriod < 1) throw new IllegalArgumentException("gracePeriod must be >= 1");
        if (!(splitConfidence > 0.0 && splitConfidence < 1.0))
            throw new IllegalArgumentException("splitConfidence must be in (0,1)");
        HoeffdingTree t = new HoeffdingTree();
        t.gracePeriodOption.setValue(gracePeriod);
        t.splitConfidenceOption.setValue(splitConfidence);
        t.setRandomSeed(seed);
        t.prepareForUse();
        return t;
    }

}
