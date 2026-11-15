package thesis.selection;

import lombok.Getter;
import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.FilterRanker;
import thesis.selection.ranking.InformationGainRanker;

import java.util.Arrays;
import java.util.Set;

/** S2: on an accepted alarm, decays the drifting histograms and re-ranks on the next wPostDrift rows. */
public class AlarmTriggeredSelector extends AbstractRankingSelector {

    /** Callbacks for the detailed run log. */
    public interface EventListener {
        void onAlarm(long alarmIndex, boolean accepted, Set<Integer> driftingFeatures);
        void onCollectingStart(int wPostDrift, int[] currentSelection);
        void onReSelection(int[] oldSelection, int[] newSelection, double[] scores, boolean changed);
    }

    public static final double DEFAULT_DRIFT_DECAY = 0.05;
    public static final double DEFAULT_TIE_EPSILON = 0.01;

    @Getter private final int wPostDrift;
    @Getter private final double driftDecay;
    @Getter private final double tieEpsilon;

    private FilterRanker ranker;
    /** Finite rows since the accepted alarm, ranked under the current bins at re-selection. */
    private RowWindow postDriftRows;
    private double[] lastScores;
    @Getter private boolean collecting;
    @Getter private int collected;
    @Getter private long reSelections;
    @Getter private long alarmsObserved;
    @Getter private long alarmsAccepted;
    @Getter private long alarmsIgnoredWhileBusy;

    private EventListener listener;

    public AlarmTriggeredSelector(int numFeatures, int numClasses) {
        this(numFeatures, numClasses, StaticFeatureSelector.defaultK(numFeatures), 500,
                new PiDDiscretizer(numFeatures, numClasses), InformationGainRanker::new);
    }

    public AlarmTriggeredSelector(int numFeatures, int numClasses, int k, int wPostDrift,
                                  PiDDiscretizer discretizer, RankerFactory rankerFactory) {
        this(numFeatures, numClasses, k, wPostDrift, discretizer, rankerFactory,
                DEFAULT_DRIFT_DECAY, DEFAULT_TIE_EPSILON);
    }

    public AlarmTriggeredSelector(int numFeatures, int numClasses, int k, int wPostDrift,
                                  PiDDiscretizer discretizer, RankerFactory rankerFactory,
                                  double driftDecay) {
        this(numFeatures, numClasses, k, wPostDrift, discretizer, rankerFactory,
                driftDecay, DEFAULT_TIE_EPSILON);
    }

    public AlarmTriggeredSelector(int numFeatures, int numClasses, int k, int wPostDrift,
                                  PiDDiscretizer discretizer, RankerFactory rankerFactory,
                                  double driftDecay, double tieEpsilon) {
        this(numFeatures, numClasses, k, wPostDrift, discretizer, rankerFactory, driftDecay, tieEpsilon, null);
    }

    public AlarmTriggeredSelector(int numFeatures, int numClasses, int wPostDrift,
                                  PiDDiscretizer discretizer, RankerFactory rankerFactory,
                                  double driftDecay, double tieEpsilon, AdaptiveCount count) {
        this(numFeatures, numClasses, 0, wPostDrift, discretizer, rankerFactory, driftDecay, tieEpsilon, count);
    }

    private AlarmTriggeredSelector(int numFeatures, int numClasses, int k, int wPostDrift,
                                   PiDDiscretizer discretizer, RankerFactory rankerFactory,
                                   double driftDecay, double tieEpsilon, AdaptiveCount count) {
        super(numFeatures, numClasses, k, discretizer, rankerFactory, count);
        if (wPostDrift < 50) throw new IllegalArgumentException("wPostDrift must be >= 50, got " + wPostDrift);
        if (!(driftDecay > 0.0 && driftDecay <= 1.0))
            throw new IllegalArgumentException("driftDecay must be in (0,1], got " + driftDecay);
        if (!(tieEpsilon >= 0.0)) throw new IllegalArgumentException("tieEpsilon must be >= 0, got " + tieEpsilon);
        this.wPostDrift = wPostDrift;
        this.driftDecay = driftDecay;
        this.tieEpsilon = tieEpsilon;
        this.postDriftRows = new RowWindow(wPostDrift);
    }

    public void setEventListener(EventListener listener) {
        this.listener = listener;
    }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        ranker = trainOnWarmup(initialWindow, labels, null);
        lastScores = ranker.getFeatureScores();
        int[] top = adaptive() ? significantFeatures() : ranker.selectTopK(k);
        Arrays.sort(top);
        selection = top;
        initialized = true;
    }

    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        if (!initialized) {
            updatesBeforeInit++;
            return;
        }
        checkInstance(instance, classLabel);

        // 1. An alarm is accepted only when no post-drift collection is running.
        if (driftAlarm) {
            alarmsObserved++;
            if (collecting) {
                alarmsIgnoredWhileBusy++;
                if (listener != null) listener.onAlarm(alarmsObserved, false, driftingFeatures);
            } else {
                alarmsAccepted++;
                applyDriftDecay(driftingFeatures);
                postDriftRows.clear();
                collecting = true;
                collected = 0;
                if (listener != null) {
                    listener.onAlarm(alarmsObserved, true, driftingFeatures);
                    listener.onCollectingStart(wPostDrift, selection.clone());
                }
            }
        }

        // 2. The discretiser always learns; rows are kept only during collection.
        boolean finite = allFinite(instance);
        if (finite) discretizer.update(instance, classLabel);
        if (!collecting) return;

        if (finite && discretizer.isReady()) postDriftRows.push(instance, classLabel);
        if (++collected >= wPostDrift) reselect();
    }

    /**
     * Ends the collection: top-K on the post-drift ranker (ties keep the old features), or in
     * adaptive mode the significance set.
     */
    private void reselect() {
        int[] oldSel = selection;
        ranker = postDriftRows.rankInto(discretizer, newRanker());
        lastScores = ranker.getFeatureScores();
        int[] top = adaptive() ? significantFeatures() : ranker.selectTopK(k, oldSel, tieEpsilon);
        Arrays.sort(top);
        selection = top;
        collecting = false;
        collected = 0;
        reSelections++;
        lastSelectionTrigger = "drift_alarm";
        if (listener != null) {
            listener.onReSelection(oldSel, selection.clone(), lastScores.clone(), !Arrays.equals(oldSel, selection));
        }
    }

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

    @Override
    public String name() {
        return "AlarmTriggeredSelector(K=" + k + ", W=" + wPostDrift
                + ", decay=" + driftDecay + ", tieEps=" + tieEpsilon + ")";
    }
}
