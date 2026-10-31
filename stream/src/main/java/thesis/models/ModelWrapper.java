package thesis.models;

import com.yahoo.labs.samoa.instances.Instance;
import thesis.selection.FeatureSelector;

import java.util.Set;

/** Classifier fed with full-feature instances; it applies its own feature projection. */
public interface ModelWrapper {

    double[] predictProba(Instance full);

    void train(Instance full, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures);

    FeatureSelector getSelector();

    int[] getCurrentSelection();

    void reset();

    default int predict(Instance full) { return argMax(predictProba(full)); }

    default void train(Instance full, int classLabel) { train(full, classLabel, false, Set.of()); }

    default long modelByteSize() { return ModelSize.UNAVAILABLE; }

    default String name() { return getClass().getSimpleName(); }

    /** Index of the first maximum; 0 for null/empty votes. */
    static int argMax(double[] v) {
        if (v == null || v.length == 0) return 0;
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }
}
