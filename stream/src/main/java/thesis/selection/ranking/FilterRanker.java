package thesis.selection.ranking;

/**
 * Filter ranking of features from discretised rows: keeps (feature, bin, class) counts and
 * scores each feature independently of the model.
 */
public interface FilterRanker {

    /**
     * Adds one row of bin indices; unknown or out-of-range bins are skipped feature by feature.
     * A row with an invalid label is counted as rejected.
     */
    void update(int[] discretizedInstance, int classLabel);

    /** One score per feature; higher means more informative about the class. */
    double[] getFeatureScores();

    /** Indices of the k best features, best first; ties go to the lower index. */
    int[] selectTopK(int k);

    /** As {@link #selectTopK(int)}, but ties go first to features earlier in preferredOrder. */
    int[] selectTopK(int k, int[] preferredOrder);

    void reset();

    void resetFeature(int featureIdx);

    /** Multiplies all counts by factor in (0, 1]. */
    void decay(double factor);

    void decayFeature(int featureIdx, double factor);

    /** True once every feature has at least the ranker's minimum number of samples. */
    boolean isReady();

    /** Rows that contributed to at least one feature. */
    long getTotalSamples();

    /** Rows with an invalid label or with no usable bin. */
    long getRejectedSamples();

    int getNumFeatures();

    default String name() { return getClass().getSimpleName(); }

    /**
     * As {@link #selectTopK(int, int[])}, but scores within tieEpsilon of each other count as
     * tied, so a preferred (e.g. already selected) feature is not displaced by a negligible gain.
     */
    default int[] selectTopK(int k, int[] preferredOrder, double tieEpsilon) {
        return selectTopK(k, preferredOrder);
    }

    /** Per-feature G-test p-values; supported by {@link AbstractFrequencyRanker}. */
    default double[] featurePValues(int minSamples) {
        throw new UnsupportedOperationException(
                "featurePValues not supported by " + getClass().getSimpleName());
    }
}