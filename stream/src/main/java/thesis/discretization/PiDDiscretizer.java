package thesis.discretization;

/**
 * Partition Incremental Discretization (PiD; Gama and Pinto, 2006) for all features of a stream:
 * one {@link FeatureDiscretizer} per feature. The bins feed the information-gain rankers.
 * <p>
 * Each feature first buffers {@code warmupN} values, then keeps a fine equal-width histogram
 * (Layer 1, {@code b1} bins) and merges it into {@code b2} class-aware bins (Layer 2) every
 * {@code recomputeEvery} updates.
 */
public class PiDDiscretizer {

    private final int numFeatures;
    private final int numClasses;
    private final int b2;
    private final int recomputeEvery;
    private final FeatureDiscretizer[] features;

    /** Defaults: b1 = 64, b2 = 8, warm-up 500, recompute every 1000 updates. */
    public PiDDiscretizer(int numFeatures, int numClasses) {
        this(numFeatures, numClasses, 64, 8, 500, 1000);
    }

    /**
     * @param b1             Layer 1 (fine) bins per feature
     * @param b2             Layer 2 (merged) bins per feature, 2 <= b2 <= b1
     * @param warmupN        values buffered before a feature's histogram is built
     * @param recomputeEvery updates between Layer 2 merges
     */
    public PiDDiscretizer(int numFeatures, int numClasses,
                          int b1, int b2, int warmupN, int recomputeEvery) {
        if (numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        if (recomputeEvery < 1) throw new IllegalArgumentException("recomputeEvery must be >= 1");
        this.numFeatures = numFeatures;
        this.numClasses = numClasses;
        this.b2 = b2;
        this.recomputeEvery = recomputeEvery;
        this.features = new FeatureDiscretizer[numFeatures];
        for (int i = 0; i < numFeatures; i++) {
            features[i] = new FeatureDiscretizer(b1, b2, numClasses, warmupN);
        }
    }

    /** Adds one labelled row to every feature. */
    public void update(double[] featureValues, int classLabel) {
        if (featureValues.length != numFeatures) {
            throw new IllegalArgumentException("expected " + numFeatures + " features");
        }
        if (classLabel < 0 || classLabel >= numClasses) {
            throw new IllegalArgumentException("classLabel out of range: " + classLabel);
        }
        for (int i = 0; i < numFeatures; i++) {
            FeatureDiscretizer f = features[i];
            f.update(featureValues[i], classLabel);
            if (f.isReady() && f.getUpdatesSinceRecompute() >= recomputeEvery) {
                f.recomputeLayer2();
            }
        }
    }

    /** Layer 2 bin of every value; {@link FeatureDiscretizer#UNKNOWN_BIN} during warm-up or for NaN. */
    public int[] discretizeAll(double[] featureValues) {
        if (featureValues.length != numFeatures) {
            throw new IllegalArgumentException("expected " + numFeatures + " features");
        }
        int[] out = new int[numFeatures];
        for (int i = 0; i < numFeatures; i++) out[i] = features[i].discretize(featureValues[i]);
        return out;
    }

    /** Decays one feature's counts (see {@link FeatureDiscretizer#softReset}). */
    public void softResetFeature(int featureIndex, double decay) {
        features[featureIndex].softReset(decay);
    }

    /** True once every feature has finished its warm-up. */
    public boolean isReady() {
        for (FeatureDiscretizer f : features) if (!f.isReady()) return false;
        return true;
    }

    public int getNumFeatures() { return numFeatures; }
    public int getNumClasses()  { return numClasses; }
    public int getB2()          { return b2; }

    /** Counts per Layer 2 bin and class of one feature, {@code [bin][class]}, under its current bins. */
    public int[][] getL2ClassCounts(int featureIndex) { return features[featureIndex].l2ClassCounts(); }

    public FeatureDiscretizer getFeature(int featureIndex) { return features[featureIndex]; }
}
