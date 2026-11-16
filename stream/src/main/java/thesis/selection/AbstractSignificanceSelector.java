package thesis.selection;

import lombok.Getter;
import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.AdaptiveFeatureCount;

import java.util.Arrays;

/**
 * Common part of S1-S4: a TV-PiD discretiser trained on the warm-up window and a selection made
 * by significance: G-test p-values per feature, then Benjamini-Hochberg ({@link AdaptiveCount}).
 */
public abstract class AbstractSignificanceSelector implements FeatureSelector {

    /** Receives each finite warm-up row (e.g. to fill a ring buffer). */
    @FunctionalInterface
    protected interface RowSink { void accept(double[] row, int label); }

    @Getter protected final int numFeatures;
    protected final int numClasses;
    protected final PiDDiscretizer discretizer;
    protected final AdaptiveCount count;

    protected int[] selection;
    protected String lastSelectionTrigger = "initial";
    @Getter protected boolean initialized;

    protected AbstractSignificanceSelector(int numFeatures, int numClasses,
                                           PiDDiscretizer discretizer, AdaptiveCount count) {
        if (numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        if (discretizer == null) throw new IllegalArgumentException("discretizer must not be null");
        if (count == null) throw new IllegalArgumentException("count must not be null");
        if (discretizer.getNumFeatures() != numFeatures)
            throw new IllegalArgumentException("discretizer numFeatures mismatch");
        if (discretizer.getNumClasses() != numClasses)
            throw new IllegalArgumentException("discretizer numClasses mismatch");
        this.numFeatures = numFeatures;
        this.numClasses = numClasses;
        this.discretizer = discretizer;
        this.count = count.clampedTo(numFeatures);
    }

    /**
     * Validates the warm-up window and trains the discretiser on its finite rows (each also
     * passed to {@code sink}, if given).
     */
    protected void trainOnWarmup(double[][] window, int[] labels, RowSink sink) {
        if (initialized) throw new IllegalStateException("selector already initialized");
        if (window == null || labels == null || window.length != labels.length || window.length == 0)
            throw new IllegalArgumentException("invalid initialWindow / labels");
        for (int i = 0; i < window.length; i++) {
            if (window[i] == null || window[i].length != numFeatures)
                throw new IllegalArgumentException("row " + i + " has wrong feature count");
            if (labels[i] < 0 || labels[i] >= numClasses)
                throw new IllegalArgumentException("label[" + i + "]=" + labels[i] + " out of [0," + numClasses + ")");
            if (!allFinite(window[i])) continue;
            discretizer.update(window[i], labels[i]);
            if (sink != null) sink.accept(window[i], labels[i]);
        }
        if (!discretizer.isReady())
            throw new IllegalStateException("discretizer not ready after initial window of " + window.length + " rows");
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
     * As {@link #layer1PValues}, but counting only the rows of {@code window}, binned in each
     * feature's current Layer-1 grid. The test then sees recent data only, with a fixed n.
     */
    protected double[] windowPValues(RowWindow window) {
        double[] p = new double[numFeatures];
        int targetBins = discretizer.getB2();
        for (int f = 0; f < numFeatures; f++) {
            int[][] binClass = window.layer1Counts(discretizer, f, numClasses);
            if (binClass == null) { p[f] = Double.NaN; continue; }
            int[] binTotals = new int[binClass.length];
            for (int b = 0; b < binClass.length; b++)
                for (int c = 0; c < numClasses; c++) binTotals[b] += binClass[b][c];
            p[f] = AdaptiveFeatureCount.gTestPValue(binTotals, binClass, targetBins, count.minSamples());
        }
        return p;
    }

    /** Significance set of the cumulative Layer-1 histograms, see {@link #significantFeatures(double[])}. */
    protected int[] significantFeatures() {
        return significantFeatures(layer1PValues());
    }

    /**
     * Significance set with hysteresis around the current selection (S2-S4): a new feature
     * needs BH at q, a selected one stays while it passes BH at 2q.
     */
    protected int[] significantFeatures(double[] p) {
        double q = count.fdrQ();
        return AdaptiveFeatureCount.selectByFDRHysteresis(p, q, Math.min(1.0, 2.0 * q),
                selection, count.kMin(), numFeatures);
    }

    @Override
    public String lastSelectionTrigger() { return lastSelectionTrigger; }

    @Override
    public int[] getSelectedFeatures() {
        ensureInitialized();
        return Arrays.copyOf(selection, selection.length);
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
