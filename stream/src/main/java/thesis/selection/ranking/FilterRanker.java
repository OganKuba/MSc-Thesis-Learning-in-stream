package thesis.selection.ranking;

/**
 * Filter ranking of features from discretised rows: keeps (feature, bin, class) counts and
 * scores each feature independently of the model.
 */
public interface FilterRanker {

    /**
     * Adds one row of bin indices; unknown or out-of-range bins are skipped feature by feature.
     * A row with an invalid label is skipped.
     */
    void update(int[] discretizedInstance, int classLabel);

    /** One score per feature; higher means more informative about the class. */
    double[] getFeatureScores();

    /** Indices of the k best features, best first; ties go to the lower index. */
    int[] selectTopK(int k);

    /**
     * As {@link #selectTopK(int)}, but scores are first rounded to the nearest multiple of
     * tieEpsilon; features whose scores round to the same multiple tie, and the tie goes first
     * to features earlier in preferredOrder (e.g. the current selection), then to the lower
     * index. This is a grid, not a distance: two scores closer than tieEpsilon may still fall
     * into neighbouring multiples. tieEpsilon = 0 compares exactly.
     */
    int[] selectTopK(int k, int[] preferredOrder, double tieEpsilon);

    /** True once every feature has at least the ranker's minimum number of samples. */
    boolean isReady();

    int getNumFeatures();
}
