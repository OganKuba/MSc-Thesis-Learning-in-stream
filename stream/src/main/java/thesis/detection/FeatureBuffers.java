package thesis.detection;

import lombok.Getter;

/**
 * Per-feature value windows for the Level 2 KS test, all of length {@code windowSize}:
 * <ul>
 *   <li><b>rolling</b>: the last windowSize rows, always updated;</li>
 *   <li><b>reference</b>: a frozen copy of rolling taken at the Level 1 alarm (pre-drift data);</li>
 *   <li><b>post</b>: the first windowSize rows after the alarm (post-drift data).</li>
 * </ul>
 * Arrays are indexed {@code [feature][row]}.
 */
public class FeatureBuffers {

    private final int numFeatures;
    private final int windowSize;
    private final double[][] rolling;   // ring buffer, oldest row at rollingHead
    private int rollingHead;
    private int rollingSize;

    @Getter private double[][] reference;
    private final double[][] post;
    private int postSize;

    public FeatureBuffers(int numFeatures, int windowSize) {
        this.numFeatures = numFeatures;
        this.windowSize = windowSize;
        this.rolling = new double[numFeatures][windowSize];
        this.post = new double[numFeatures][windowSize];
        this.rollingHead = 0;
        this.rollingSize = 0;
        this.postSize = 0;
        this.reference = null;
    }

    /** Appends one row to the rolling window, dropping the oldest once it is full. */
    public void pushRolling(double[] values) {
        int slot = (rollingHead + rollingSize) % windowSize;
        if (rollingSize < windowSize) {
            for (int f = 0; f < numFeatures; f++) rolling[f][slot] = values[f];
            rollingSize++;
        } else {
            for (int f = 0; f < numFeatures; f++) rolling[f][rollingHead] = values[f];
            rollingHead = (rollingHead + 1) % windowSize;
        }
    }

    public boolean isRollingFull() { return rollingSize == windowSize; }

    /**
     * Freezes the rolling window, oldest row first, as the reference. If rolling is not full
     * yet the reference becomes null and the next Level 2 test is skipped.
     */
    public void snapshotReferenceFromRolling() {
        if (rollingSize < windowSize) {
            reference = null;
            return;
        }
        double[][] snap = new double[numFeatures][windowSize];
        for (int f = 0; f < numFeatures; f++) {
            for (int i = 0; i < windowSize; i++) {
                snap[f][i] = rolling[f][(rollingHead + i) % windowSize];
            }
        }
        reference = snap;
    }

    /** Appends one row to the post window; rows beyond windowSize are ignored. */
    public void pushPost(double[] values) {
        if (postSize >= windowSize) return;
        for (int f = 0; f < numFeatures; f++) post[f][postSize] = values[f];
        postSize++;
    }

    public void clearPost() { postSize = 0; }


    /** A copy of the post window, or null while it is not full. */
    public double[][] getPost() {
        if (postSize < windowSize) return null;
        double[][] copy = new double[numFeatures][windowSize];
        for (int f = 0; f < numFeatures; f++) {
            System.arraycopy(post[f], 0, copy[f], 0, windowSize);
        }
        return copy;
    }

    /**
     * Makes the full post window the new reference and the new rolling window, so the next
     * alarm is compared against post-drift data. Does nothing while post is not full.
     */
    public void promotePostToReference() {
        if (postSize < windowSize) return;
        double[][] snap = new double[numFeatures][windowSize];
        for (int f = 0; f < numFeatures; f++) {
            System.arraycopy(post[f], 0, snap[f], 0, windowSize);
        }
        reference = snap;
        rollingHead = 0;
        rollingSize = windowSize;
        for (int f = 0; f < numFeatures; f++) {
            System.arraycopy(post[f], 0, rolling[f], 0, windowSize);
        }
        postSize = 0;
    }

    public void reset() {
        reference = null;
        rollingHead = 0;
        rollingSize = 0;
        postSize = 0;
    }
}