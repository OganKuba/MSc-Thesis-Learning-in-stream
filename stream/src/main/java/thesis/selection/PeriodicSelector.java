package thesis.selection;

import lombok.Getter;
import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.InformationGainRanker;

import java.util.Set;

/** S3: every periodN updates, re-ranks the ring buffer and swaps a bounded number of features. */
public class PeriodicSelector extends AbstractSwapSelector {

    /** Callbacks for the detailed run log. */
    public interface EventListener {
        void onPeriodicTick(long instanceNum, boolean triggered);
        void onReSelection(long instanceNum, int[] oldSelection, int[] newSelection,
                           Set<Integer> replacedOut, Set<Integer> replacedIn,
                           double[] scores, long[] tenure, double stabilityRatio);
    }

    @Getter private long swapEvents;
    @Getter private long swappedFeatures;
    @Getter private long reSelectionTicks;

    private EventListener listener;

    public PeriodicSelector(int numFeatures, int numClasses) {
        this(numFeatures, numClasses, StaticFeatureSelector.defaultK(numFeatures), 1000, 500,
                new PiDDiscretizer(numFeatures, numClasses), InformationGainRanker::new,
                DEFAULT_TIE_EPSILON, DEFAULT_MAX_SWAP_FRACTION);
    }

    public PeriodicSelector(int numFeatures, int numClasses, int k, int periodN, int minTenure,
                            PiDDiscretizer discretizer, RankerFactory rankerFactory) {
        this(numFeatures, numClasses, k, periodN, minTenure, discretizer, rankerFactory,
                DEFAULT_TIE_EPSILON, DEFAULT_MAX_SWAP_FRACTION);
    }

    public PeriodicSelector(int numFeatures, int numClasses, int k, int periodN, int minTenure,
                            PiDDiscretizer discretizer, RankerFactory rankerFactory,
                            double tieEpsilon, double maxSwapFraction) {
        super(numFeatures, numClasses, k, periodN, minTenure, discretizer, rankerFactory,
                tieEpsilon, maxSwapFraction, null);
    }

    public PeriodicSelector(int numFeatures, int numClasses, int periodN, int minTenure,
                            PiDDiscretizer discretizer, RankerFactory rankerFactory,
                            double tieEpsilon, AdaptiveCount count) {
        super(numFeatures, numClasses, 0, periodN, minTenure, discretizer, rankerFactory,
                tieEpsilon, DEFAULT_MAX_SWAP_FRACTION, count);
    }

    public void setEventListener(EventListener listener) {
        this.listener = listener;
    }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        initializeSelection(initialWindow, labels);
    }

    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        if (!initialized) {
            updatesBeforeInit++;
            return;
        }
        checkInstance(instance, classLabel);
        if (observe(instance, classLabel) == null) return;
        boolean trigger = updates % periodN == 0;
        if (listener != null) listener.onPeriodicTick(updates, trigger);
        if (trigger) reselect();
    }

    /**
     * Re-ranks the ring buffer. Fixed K: swaps the weakest tenured selected features for the
     * strongest unselected ones. Adaptive: takes the significance set.
     */
    private void reselect() {
        reSelectionTicks++;
        double[] scores = rankRing().getFeatureScores();
        int[] oldSel = selection;
        Set<Integer> out;
        Set<Integer> in;

        if (adaptive()) {
            Reselection r = reselectSignificant("periodic");
            if (r.changed()) {
                swapEvents++;
                swappedFeatures += r.addedIn().size();
            }
            out = r.removedOut();
            in = r.addedIn();
        } else {
            int[] outCandidates = eligibleOut(null);
            sortByScore(outCandidates, scores, true);
            int[] inCandidates = eligibleIn(null);
            sortByScore(inCandidates, scores, false);
            SwapResult r = boundedSwap(outCandidates, inCandidates, scores, maxSwapsPerCycle);
            if (r.swaps() > 0) {
                commit(r.newSet(), "periodic");
                swapEvents++;
                swappedFeatures += r.swaps();
            }
            out = r.replacedOut();
            in = r.replacedIn();
        }
        if (listener != null) {
            listener.onReSelection(updates, oldSel, selection.clone(), out, in,
                    scores.clone(), tenure.clone(), stabilityRatio(oldSel, selection));
        }
    }

    @Override
    public String name() {
        return "PeriodicSelector(K=" + k + ", N=" + periodN + ", N_min=" + minTenure
                + ", maxSwap=" + maxSwapsPerCycle + ", tieEps=" + tieEpsilon + ")";
    }
}
