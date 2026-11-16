package thesis.selection.ranking;

import java.util.Arrays;

/**
 * Base of count-based rankers: keeps, per feature, the (bin, class) contingency table and its
 * margins. Subclasses define {@link #score}.
 */
public abstract class AbstractFrequencyRanker implements FilterRanker {

    /** Bin index of a value the discretiser cannot place yet (it is skipped). */
    public static final int UNKNOWN_BIN = -1;

    /** Samples per feature before {@link #isReady} holds. */
    private static final int MIN_SAMPLES_READY = 50;

    protected final int numFeatures;
    protected final int numBins;
    protected final int numClasses;

    protected final double[][][] joint;                  // [feature][bin][class]
    protected final double[][] featureBinTotals;         // [feature][bin]
    protected final double[] featureTotals;              // [feature]
    protected final double[][] featureClassMarginals;    // [feature][class]

    protected AbstractFrequencyRanker(int numFeatures, int numBins, int numClasses) {
        if (numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        if (numBins < 2) throw new IllegalArgumentException("numBins must be >= 2");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        this.numFeatures = numFeatures;
        this.numBins = numBins;
        this.numClasses = numClasses;
        this.joint = new double[numFeatures][numBins][numClasses];
        this.featureBinTotals = new double[numFeatures][numBins];
        this.featureTotals = new double[numFeatures];
        this.featureClassMarginals = new double[numFeatures][numClasses];
    }

    @Override
    public void update(int[] discretizedInstance, int classLabel) {
        if (discretizedInstance.length != numFeatures) {
            throw new IllegalArgumentException("expected " + numFeatures + " features, got " + discretizedInstance.length);
        }
        if (classLabel < 0 || classLabel >= numClasses) return;
        for (int f = 0; f < numFeatures; f++) {
            int b = discretizedInstance[f];
            if (b < 0 || b >= numBins) continue;   // UNKNOWN_BIN or out of range
            joint[f][b][classLabel] += 1.0;
            featureBinTotals[f][b] += 1.0;
            featureTotals[f] += 1.0;
            featureClassMarginals[f][classLabel] += 1.0;
        }
    }

    @Override
    public double[] getFeatureScores() {
        double[] scores = new double[numFeatures];
        for (int f = 0; f < numFeatures; f++) scores[f] = score(f);
        return scores;
    }

    protected abstract double score(int featureIdx);

    @Override
    public int[] selectTopK(int k) {
        return selectTopK(k, null, 0.0);
    }

    @Override
    public int[] selectTopK(int k, int[] preferredOrder, double tieEpsilon) {
        if (k < 1 || k > numFeatures) {
            throw new IllegalArgumentException("k must be in [1, " + numFeatures + "]");
        }
        if (!(tieEpsilon >= 0.0)) {
            throw new IllegalArgumentException("tieEpsilon must be >= 0");
        }

        // Non-finite or negative scores rank as 0; the key orders like the (rounded) score.
        double[] scores = getFeatureScores();
        long[] scoreKey = new long[numFeatures];
        for (int i = 0; i < numFeatures; i++) {
            double v = (Double.isFinite(scores[i]) && scores[i] >= 0.0) ? scores[i] : 0.0;
            scoreKey[i] = tieEpsilon > 0.0 ? Math.round(v / tieEpsilon) : Double.doubleToLongBits(v);
        }

        int[] preferRank = new int[numFeatures];
        Arrays.fill(preferRank, Integer.MAX_VALUE);
        if (preferredOrder != null) {
            for (int r = 0; r < preferredOrder.length; r++) {
                int idx = preferredOrder[r];
                if (idx >= 0 && idx < numFeatures && preferRank[idx] == Integer.MAX_VALUE) {
                    preferRank[idx] = r;
                }
            }
        }

        Integer[] idx = new Integer[numFeatures];
        for (int i = 0; i < numFeatures; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> {
            int cmp = Long.compare(scoreKey[b], scoreKey[a]);   // descending
            if (cmp != 0) return cmp;
            cmp = Integer.compare(preferRank[a], preferRank[b]);
            if (cmp != 0) return cmp;
            return Integer.compare(a, b);
        });

        int[] out = new int[k];
        for (int i = 0; i < k; i++) out[i] = idx[i];
        return out;
    }

    /**
     * Replaces one feature's table with {@code binClassCounts[bin][class]}, e.g. counts kept by
     * the discretiser itself.
     */
    public void setFeatureCounts(int featureIdx, int[][] binClassCounts) {
        if (binClassCounts == null || binClassCounts.length != numBins)
            throw new IllegalArgumentException("expected " + numBins + " bins");
        for (int b = 0; b < numBins; b++) Arrays.fill(joint[featureIdx][b], 0.0);
        Arrays.fill(featureBinTotals[featureIdx], 0.0);
        featureTotals[featureIdx] = 0.0;
        Arrays.fill(featureClassMarginals[featureIdx], 0.0);
        for (int b = 0; b < numBins; b++) {
            if (binClassCounts[b].length != numClasses)
                throw new IllegalArgumentException("expected " + numClasses + " classes in bin " + b);
            for (int c = 0; c < numClasses; c++) {
                double v = binClassCounts[b][c];
                joint[featureIdx][b][c] = v;
                featureBinTotals[featureIdx][b] += v;
                featureClassMarginals[featureIdx][c] += v;
                featureTotals[featureIdx] += v;
            }
        }
    }

    @Override
    public boolean isReady() {
        for (int f = 0; f < numFeatures; f++) {
            if (featureTotals[f] < MIN_SAMPLES_READY) return false;
        }
        return true;
    }

    @Override
    public int getNumFeatures() { return numFeatures; }

    protected double featureTotal(int featureIdx) { return featureTotals[featureIdx]; }
    protected double[] classMarginal(int featureIdx) { return featureClassMarginals[featureIdx]; }
}
