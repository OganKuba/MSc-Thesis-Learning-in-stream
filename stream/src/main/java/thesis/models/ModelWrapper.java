package thesis.models;

import com.yahoo.labs.samoa.instances.Instance;
import thesis.selection.FeatureSelector;

import java.util.Set;

/** Classifier fed with full-feature instances; it applies its own feature projection. */
public interface ModelWrapper {

    /** Class votes for the instance (not necessarily normalised); called before its label is known. */
    double[] predictProba(Instance full);

    /**
     * Trains on one labelled instance. The drift arguments are the detector's output for this
     * row; drift-aware models react to them, the others ignore them.
     */
    void train(Instance full, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures);

    FeatureSelector getSelector();

    /** Feature indices the model uses now (may lag the selector until the next predict/train). */
    int[] getCurrentSelection();

    void reset();

    /** Predicted class index; the runner calls it exactly once per row. */
    default int predict(Instance full) { return argMax(predictProba(full)); }

    default void train(Instance full, int classLabel) { train(full, classLabel, false, Set.of()); }

    /** Model memory in bytes, or {@link ModelSize#UNAVAILABLE}. */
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
