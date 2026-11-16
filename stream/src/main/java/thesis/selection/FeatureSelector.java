package thesis.selection;

import thesis.selection.ranking.FilterRanker;

import java.util.Set;

/**
 * Online feature selector (S1-S4 or none). Life cycle: {@link #initialize} once on the warm-up
 * window, then {@link #update} once per labelled row; the model reads the selection after each
 * update. Feature indices refer to the full feature vector, without the class attribute.
 */
public interface FeatureSelector {

    /** Builds a fresh ranker; lets selectors re-rank from scratch on new data. */
    @FunctionalInterface
    interface RankerFactory {
        FilterRanker create(int numFeatures, int numBins, int numClasses);
    }

    /**
     * Trains on the warm-up window and sets the first selection.
     *
     * @param initialWindow rows {@code [row][feature]}
     * @param labels        class index of each row
     */
    void initialize(double[][] initialWindow, int[] labels);

    /**
     * Processes one labelled row, together with the detector's output for that row.
     *
     * @param driftAlarm       true if the detector raised a global alarm on this row
     * @param driftingFeatures features localized by the detector (empty if none)
     */
    void update(double[] instance, int classLabel,
                boolean driftAlarm, Set<Integer> driftingFeatures);

    /** A copy of the selected feature indices, in ascending order. */
    int[] getSelectedFeatures();

    int getNumFeatures();

    boolean isInitialized();

    /** What changed the selection last: "initial", "periodic", "drift_alarm" or "none". */
    default String lastSelectionTrigger() { return "initial"; }

    default String name() { return getClass().getSimpleName(); }
}