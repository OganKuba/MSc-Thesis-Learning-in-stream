package thesis.selection;

import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.AdaptiveFeatureCount;
import thesis.selection.ranking.FilterRanker;
import thesis.selection.ranking.InformationGainRanker;

import java.util.Arrays;
import java.util.Set;

/** S1: selects once on the warm-up window and never changes. */
public class StaticFeatureSelector extends AbstractRankingSelector {

    private double[] initialScores;

    public StaticFeatureSelector(int numFeatures, int numClasses) {
        this(numFeatures, numClasses, defaultK(numFeatures),
                new PiDDiscretizer(numFeatures, numClasses), InformationGainRanker::new);
    }

    public StaticFeatureSelector(int numFeatures, int numClasses, int k,
                                 PiDDiscretizer discretizer, RankerFactory rankerFactory) {
        super(numFeatures, numClasses, k, discretizer, rankerFactory, null);
    }

    public StaticFeatureSelector(int numFeatures, int numClasses,
                                 PiDDiscretizer discretizer, RankerFactory rankerFactory,
                                 AdaptiveCount count) {
        super(numFeatures, numClasses, 0, discretizer, rankerFactory, count);
    }

    /** Default selection size: ceil(sqrt(d)), at least 1. */
    public static int defaultK(int numFeatures) {
        return Math.max(1, (int) Math.ceil(Math.sqrt(numFeatures)));
    }

    /** Test hook: selects features 0..k-1 without ranking. */
    public void initializeIdentity() {
        if (initialized) throw new IllegalStateException("selector already initialized");
        int[] sel = new int[k];
        for (int i = 0; i < k; i++) sel[i] = i;
        selection = sel;
        initialScores = new double[numFeatures];
        initialized = true;
    }

    /** Test hook: uses an explicit selection of size k. */
    public void initializeWith(int[] explicitSelection) {
        if (initialized) throw new IllegalStateException("selector already initialized");
        if (explicitSelection == null || explicitSelection.length != k)
            throw new IllegalArgumentException("explicit selection must have length k=" + k);
        boolean[] seen = new boolean[numFeatures];
        for (int idx : explicitSelection) {
            if (idx < 0 || idx >= numFeatures)
                throw new IllegalArgumentException("selection index out of range: " + idx);
            if (seen[idx]) throw new IllegalArgumentException("duplicate selection index: " + idx);
            seen[idx] = true;
        }
        selection = explicitSelection.clone();
        Arrays.sort(selection);
        initialScores = new double[numFeatures];
        initialized = true;
    }

    /** Top-K by IG, or in adaptive mode the BH-significant features (no hysteresis: no prior set). */
    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        FilterRanker ranker = trainOnWarmup(initialWindow, labels, null);
        initialScores = ranker.getFeatureScores();
        int[] top = adaptive()
                ? AdaptiveFeatureCount.selectByFDR(layer1PValues(), count.fdrQ(), count.kMin(), numFeatures)
                : ranker.selectTopK(k);
        Arrays.sort(top);
        selection = top;
        initialized = true;
    }

    /** Only validates the row: S1 never updates its discretiser or selection. */
    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        ensureInitialized();
        checkInstance(instance, classLabel);
    }

    @Override
    public double[] getInitialScores() {
        ensureInitialized();
        return initialScores == null ? null : Arrays.copyOf(initialScores, initialScores.length);
    }

    @Override
    public String name() { return "StaticFeatureSelector(K=" + k + ")"; }
}
