package thesis.detection;

import lombok.Getter;

import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.Set;

/**
 * Level 2 of the detector: one KS test per feature, with Benjamini-Hochberg (BH) control of
 * the false discovery rate at {@code fdrQ} across the features.
 * <p>
 * {@link TwoLevelDriftDetector} uses only {@link #testWindows}, which compares two fixed
 * windows. The streaming methods ({@link #update}, {@link #getDriftingFeatures}) keep one
 * {@link KSWINSingleFeature} per feature and use {@code alpha} only in those detectors.
 */
@Getter
public class PerFeatureKSWIN {

    private final int numFeatures;
    private final double alpha;
    private final double fdrQ;
    private final int windowSize;
    private final KSWINSingleFeature[] detectors;
    private final double[] lastPValues;
    private final Integer[] orderBuf;   // feature indices, reused for sorting by p-value

    /** BH at the default q = 0.05. */
    public PerFeatureKSWIN(int numFeatures, double alpha, int windowSize) {
        this(numFeatures, alpha, windowSize, 0.05);
    }

    public PerFeatureKSWIN(int numFeatures, double alpha, int windowSize, double fdrQ) {
        if (numFeatures < 1) {
            throw new IllegalArgumentException("numFeatures must be >= 1");
        }
        if (!(alpha > 0.0 && alpha < 1.0)) {
            throw new IllegalArgumentException("alpha must be in (0,1), got " + alpha);
        }
        if (!(fdrQ > 0.0 && fdrQ < 1.0)) {
            throw new IllegalArgumentException("fdrQ must be in (0,1), got " + fdrQ);
        }
        this.numFeatures = numFeatures;
        this.alpha = alpha;
        this.windowSize = windowSize;
        this.fdrQ = fdrQ;
        this.detectors = new KSWINSingleFeature[numFeatures];
        this.lastPValues = new double[numFeatures];
        this.orderBuf = new Integer[numFeatures];
        Arrays.fill(lastPValues, 1.0);
        for (int i = 0; i < numFeatures; i++) {
            detectors[i] = new KSWINSingleFeature(windowSize, alpha);
            orderBuf[i] = i;
        }
    }

    /** Streaming API: feeds one row to every per-feature detector. */
    public void update(double[] featureValues) {
        if (featureValues.length != numFeatures) {
            throw new IllegalArgumentException(
                    "expected " + numFeatures + " features, got " + featureValues.length);
        }
        for (int i = 0; i < numFeatures; i++) {
            detectors[i].update(featureValues[i]);
        }
    }

    /**
     * Streaming API: tests every feature and returns those rejected by BH at fdrQ, in order of
     * increasing p-value.
     */
    public Set<Integer> getDriftingFeatures() {
        for (int i = 0; i < numFeatures; i++) {
            detectors[i].testDrift();
            lastPValues[i] = detectors[i].getPValue();
            orderBuf[i] = i;
        }
        Arrays.sort(orderBuf, (a, b) -> Double.compare(lastPValues[a], lastPValues[b]));

        // BH: the largest rank whose p-value is below (rank / d) * q; all lower ranks are rejected.
        int cutoff = -1;
        for (int rank = 1; rank <= numFeatures; rank++) {
            int idx = orderBuf[rank - 1];
            double threshold = (rank / (double) numFeatures) * fdrQ;
            if (lastPValues[idx] <= threshold) {
                cutoff = rank;
            }
        }

        Set<Integer> flagged = new LinkedHashSet<>();
        if (cutoff > 0) {
            for (int rank = 1; rank <= cutoff; rank++) {
                flagged.add(orderBuf[rank - 1]);
            }
        }
        return flagged;
    }

    /** Streaming API: features with p < alpha, without the BH correction. */
    public Set<Integer> getRawDriftingFeatures() {
        Set<Integer> flagged = new HashSet<>();
        for (int i = 0; i < numFeatures; i++) {
            if (detectors[i].testDrift()) flagged.add(i);
            lastPValues[i] = detectors[i].getPValue();
        }
        return flagged;
    }

    /** A copy of the p-values of the last test (1.0 for untested features). */
    public double[] getLastPValues() {
        return Arrays.copyOf(lastPValues, lastPValues.length);
    }

    public double getKSStatistic(int featureIdx) {
        return detectors[featureIdx].getKSStatistic();
    }

    /**
     * Compares two fixed windows, indexed {@code [feature][row]}, feature by feature and returns
     * the features rejected by BH at fdrQ, in order of increasing p-value. A feature with
     * fewer than 2 values in either window gets p = 1. Returns an empty set if a window is null.
     */
    public Set<Integer> testWindows(double[][] reference, double[][] current) {
        if (reference == null || current == null) return java.util.Collections.emptySet();
        if (reference.length != numFeatures || current.length != numFeatures) {
            throw new IllegalArgumentException("window arrays must have numFeatures rows");
        }
        org.apache.commons.math3.stat.inference.KolmogorovSmirnovTest ks =
                new org.apache.commons.math3.stat.inference.KolmogorovSmirnovTest();
        for (int i = 0; i < numFeatures; i++) {
            if (reference[i].length < 2 || current[i].length < 2) {
                lastPValues[i] = 1.0;
            } else {
                lastPValues[i] = ks.kolmogorovSmirnovTest(reference[i], current[i]);
            }
            orderBuf[i] = i;
        }
        java.util.Arrays.sort(orderBuf, (a, b) -> Double.compare(lastPValues[a], lastPValues[b]));

        // BH step-up, as in getDriftingFeatures.
        int cutoff = -1;
        for (int rank = 1; rank <= numFeatures; rank++) {
            int idx = orderBuf[rank - 1];
            double threshold = (rank / (double) numFeatures) * fdrQ;
            if (lastPValues[idx] <= threshold) cutoff = rank;
        }
        java.util.Set<Integer> flagged = new java.util.LinkedHashSet<>();
        if (cutoff > 0) {
            for (int rank = 1; rank <= cutoff; rank++) flagged.add(orderBuf[rank - 1]);
        }
        return flagged;
    }

    /** Streaming API: true once every per-feature detector has full windows. */
    public boolean isReady() {
        for (KSWINSingleFeature d : detectors) {
            if (!d.isReady()) return false;
        }
        return true;
    }

    /** Streaming API: resets one feature's detector, leaving the others as they are. */
    public void resetFeature(int idx) {
        detectors[idx].reset();
        lastPValues[idx] = 1.0;
    }
}