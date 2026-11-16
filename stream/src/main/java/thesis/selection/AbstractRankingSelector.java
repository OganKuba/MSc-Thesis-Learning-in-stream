package thesis.selection;

import lombok.Getter;
import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.AdaptiveFeatureCount;
import thesis.selection.ranking.FilterRanker;

import java.util.Arrays;

/**
 * Common part of S1-S4: a TV-PiD discretiser and IG ranker trained on the warm-up window, and an
 * active selection of either a fixed top-K or a data-driven size ({@link AdaptiveCount}).
 */
public abstract class AbstractRankingSelector implements FeatureSelector {

    /** Receives each finite warm-up row (e.g. to fill a ring buffer). */
    @FunctionalInterface
    protected interface RowSink { void accept(double[] row, int label); }

    @Getter protected final int numFeatures;
    @Getter protected final int numClasses;
    @Getter protected final int k;
    protected final PiDDiscretizer discretizer;
    protected final RankerFactory rankerFactory;
    /** Null for fixed top-K selection. */
    protected final AdaptiveCount count;

    protected int[] selection;
    protected String lastSelectionTrigger = "initial";
    @Getter protected boolean initialized;
    @Getter protected long updatesBeforeInit;
    @Getter protected long ignoredNonFiniteRows;

    protected AbstractRankingSelector(int numFeatures, int numClasses, int k,
                                      PiDDiscretizer discretizer, RankerFactory rankerFactory,
                                      AdaptiveCount count) {
        if (numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        if (count == null && (k < 1 || k > numFeatures))
            throw new IllegalArgumentException("k must be in [1, " + numFeatures + "], got " + k);
        if (discretizer == null) throw new IllegalArgumentException("discretizer must not be null");
        if (rankerFactory == null) throw new IllegalArgumentException("rankerFactory must not be null");
        if (discretizer.getNumFeatures() != numFeatures)
            throw new IllegalArgumentException("discretizer numFeatures mismatch");
        if (discretizer.getNumClasses() != numClasses)
            throw new IllegalArgumentException("discretizer numClasses mismatch");
        this.numFeatures = numFeatures;
        this.numClasses = numClasses;
        this.k = count == null ? k : StaticFeatureSelector.defaultK(numFeatures);
        this.discretizer = discretizer;
        this.rankerFactory = rankerFactory;
        this.count = count == null ? null : count.clampedTo(numFeatures);
    }

    protected boolean adaptive() { return count != null; }

    /**
     * Validates the warm-up window, trains the discretiser on its finite rows, then returns a fresh
     * ranker trained on the discretised rows (each raw row also passed to {@code sink}, if given).
     */
    protected FilterRanker trainOnWarmup(double[][] window, int[] labels, RowSink sink) {
        if (initialized) throw new IllegalStateException("selector already initialized");
        if (window == null || labels == null || window.length != labels.length || window.length == 0)
            throw new IllegalArgumentException("invalid initialWindow / labels");
        for (int i = 0; i < window.length; i++) {
            if (window[i] == null || window[i].length != numFeatures)
                throw new IllegalArgumentException("row " + i + " has wrong feature count");
            if (labels[i] < 0 || labels[i] >= numClasses)
                throw new IllegalArgumentException("label[" + i + "]=" + labels[i] + " out of [0," + numClasses + ")");
            if (allFinite(window[i])) discretizer.update(window[i], labels[i]);
            else ignoredNonFiniteRows++;
        }
        if (!discretizer.isReady())
            throw new IllegalStateException("discretizer not ready after initial window of " + window.length + " rows");

        FilterRanker ranker = newRanker();
        if (ranker.getNumFeatures() != numFeatures)
            throw new IllegalStateException("rankerFactory returned ranker with wrong numFeatures");
        for (int i = 0; i < window.length; i++) {
            if (!allFinite(window[i])) continue;
            int[] bins = discretizer.discretizeAll(window[i]);
            ranker.update(bins, labels[i]);
            if (sink != null) sink.accept(window[i], labels[i]);
        }
        return ranker;
    }

    /** An untrained ranker over the discretiser's Layer 2 bins. */
    protected FilterRanker newRanker() {
        return rankerFactory.create(numFeatures, discretizer.getB2(), numClasses);
    }

    /**
     * Per-feature G-test p-values of feature-class dependence on the Layer-1 histograms, merged
     * into B2 equal groups of bins. The groups do not depend on the labels: the supervised Layer-2
     * bins are chosen to separate the classes, so a test on them would overstate the dependence.
     * NaN for a feature with fewer than minSamples values (not tested; see AdaptiveFeatureCount).
     */
    protected double[] layer1PValues() {
        double[] p = new double[numFeatures];
        int targetBins = discretizer.getB2();
        for (int f = 0; f < numFeatures; f++) {
            var l1 = discretizer.getFeature(f).getLayer1();
            p[f] = (l1 == null) ? Double.NaN
                    : AdaptiveFeatureCount.gTestPValue(l1.getBinCounts(), l1.getClassCounts(),
                            targetBins, count.minSamples());
        }
        return p;
    }

    /**
     * Significance set with hysteresis around the current selection (S2-S4): a new feature
     * needs BH at q, a selected one stays while it passes BH at 2q.
     */
    protected int[] significantFeatures() {
        double q = count.fdrQ();
        return AdaptiveFeatureCount.selectByFDRHysteresis(layer1PValues(), q, Math.min(1.0, 2.0 * q),
                selection, count.kMin(), numFeatures);
    }

    @Override
    public String lastSelectionTrigger() { return lastSelectionTrigger; }

    @Override
    public int[] getSelectedFeatures() {
        ensureInitialized();
        return Arrays.copyOf(selection, selection.length);
    }

    @Override
    public int[] getCurrentSelection() { return getSelectedFeatures(); }

    @Override
    public double[] filterInstance(double[] fullInstance) {
        ensureInitialized();
        if (fullInstance == null || fullInstance.length != numFeatures)
            throw new IllegalArgumentException("expected " + numFeatures + " features");
        double[] out = new double[selection.length];
        for (int i = 0; i < selection.length; i++) out[i] = fullInstance[selection[i]];
        return out;
    }

    protected void checkInstance(double[] instance, int classLabel) {
        if (instance == null || instance.length != numFeatures)
            throw new IllegalArgumentException("expected " + numFeatures + " features");
        if (classLabel < 0 || classLabel >= numClasses)
            throw new IllegalArgumentException("classLabel=" + classLabel + " out of [0," + numClasses + ")");
    }

    protected void ensureInitialized() {
        if (!initialized) throw new IllegalStateException("selector not initialized");
    }

    protected static boolean allFinite(double[] row) {
        for (double v : row) if (!Double.isFinite(v)) return false;
        return true;
    }
}
