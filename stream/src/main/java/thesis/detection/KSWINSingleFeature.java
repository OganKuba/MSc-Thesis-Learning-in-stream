package thesis.detection;

import lombok.Getter;
import org.apache.commons.math3.stat.inference.KolmogorovSmirnovTest;

import java.util.Arrays;

/**
 * Streaming two-sample KS test for one feature: the first {@code windowSize} values become the
 * reference, then a sliding window of the latest windowSize values is compared against it.
 * <p>
 * Not used by {@link TwoLevelDriftDetector}, which tests fixed pre/post windows through
 * {@link PerFeatureKSWIN#testWindows}; this class backs the streaming API of PerFeatureKSWIN.
 */
@Getter
public class KSWINSingleFeature {

    private final int windowSize;
    private final double alpha;
    private final KolmogorovSmirnovTest ks;

    private double[] reference;
    private final double[] current;      // ring buffer, oldest value at currentHead
    private int currentSize;
    private int currentHead;
    private final double[] currentScratch;

    private double lastPValue;
    private double lastKsStatistic;
    private boolean lastDrift;

    /**
     * @param windowSize values in the reference and in the current window, at least 10
     * @param alpha      significance level of the KS test, in (0, 1)
     */
    public KSWINSingleFeature(int windowSize, double alpha) {
        if (windowSize < 10) {
            throw new IllegalArgumentException("windowSize must be >= 10, got " + windowSize);
        }
        if (!(alpha > 0.0 && alpha < 1.0)) {
            throw new IllegalArgumentException("alpha must be in (0,1), got " + alpha);
        }
        this.windowSize = windowSize;
        this.alpha = alpha;
        this.ks = new KolmogorovSmirnovTest();
        this.reference = null;
        this.current = new double[windowSize];
        this.currentScratch = new double[windowSize];
        this.currentSize = 0;
        this.currentHead = 0;
        this.lastPValue = 1.0;
        this.lastKsStatistic = 0.0;
        this.lastDrift = false;
    }

    /** Adds one value: to the reference until it is full, then to the sliding current window. */
    public void update(double value) {
        if (!Double.isFinite(value)) return;
        if (reference == null) {
            current[currentSize++] = value;
            if (currentSize == windowSize) {
                reference = Arrays.copyOf(current, windowSize);
                currentSize = 0;
                currentHead = 0;
            }
            return;
        }
        if (currentSize < windowSize) {
            current[(currentHead + currentSize) % windowSize] = value;
            currentSize++;
        } else {
            current[currentHead] = value;
            currentHead = (currentHead + 1) % windowSize;
        }
    }

    /**
     * Runs the KS test of current against reference and stores the p-value and statistic.
     * Returns false (p = 1) until both windows are full.
     */
    public boolean testDrift() {
        if (reference == null || currentSize < windowSize) {
            lastPValue = 1.0;
            lastKsStatistic = 0.0;
            lastDrift = false;
            return false;
        }
        for (int i = 0; i < windowSize; i++) {
            currentScratch[i] = current[(currentHead + i) % windowSize];
        }
        lastKsStatistic = ks.kolmogorovSmirnovStatistic(reference, currentScratch);
        lastPValue = ks.kolmogorovSmirnovTest(reference, currentScratch);
        lastDrift = lastPValue < alpha;
        return lastDrift;
    }

    public double getPValue()      { return lastPValue; }
    public double getKSStatistic() { return lastKsStatistic; }
    public boolean isDrift()       { return lastDrift; }
    public boolean isReady()       { return reference != null && currentSize == windowSize; }

    /** Makes the full current window the new reference and starts an empty current window. */
    public void promoteCurrentToReference() {
        if (currentSize != windowSize) {
            throw new IllegalStateException("current window not full yet");
        }
        double[] newRef = new double[windowSize];
        for (int i = 0; i < windowSize; i++) {
            newRef[i] = current[(currentHead + i) % windowSize];
        }
        this.reference = newRef;
        this.currentSize = 0;
        this.currentHead = 0;
        this.lastPValue = 1.0;
        this.lastKsStatistic = 0.0;
        this.lastDrift = false;
    }

    public void reset() {
        this.reference = null;
        this.currentSize = 0;
        this.currentHead = 0;
        this.lastPValue = 1.0;
        this.lastKsStatistic = 0.0;
        this.lastDrift = false;
    }
}