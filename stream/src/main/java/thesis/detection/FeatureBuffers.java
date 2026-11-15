package thesis.detection;

/**
 * Rolling buffer of the last {@code 2 * windowSize} rows, per feature, for the Level 2 KS test.
 * Windows of windowSize rows are returned as copies indexed {@code [feature][row]}, oldest
 * row first.
 */
public class FeatureBuffers {

    private final int numFeatures;
    private final int windowSize;
    private final int capacity;
    private final double[][] rolling;   // ring buffer, oldest row at head
    private int head;
    private int size;

    public FeatureBuffers(int numFeatures, int windowSize) {
        this.numFeatures = numFeatures;
        this.windowSize = windowSize;
        this.capacity = 2 * windowSize;
        this.rolling = new double[numFeatures][capacity];
    }

    /** Appends one row, dropping the oldest once the buffer is full. */
    public void push(double[] values) {
        if (size < capacity) {
            int slot = (head + size) % capacity;
            for (int f = 0; f < numFeatures; f++) rolling[f][slot] = values[f];
            size++;
        } else {
            for (int f = 0; f < numFeatures; f++) rolling[f][head] = values[f];
            head = (head + 1) % capacity;
        }
    }

    /** A copy of the last windowSize rows, oldest first, or null if fewer rows were pushed. */
    public double[][] latestWindow() {
        return window(0);
    }

    /**
     * The reference window for an alarm on the newest row: windowSize rows that end windowSize
     * rows before it, so that a detection delay of up to windowSize rows does not put post-drift
     * rows into the reference. With fewer than 2 * windowSize rows the gap shrinks to what is
     * available; with fewer than windowSize rows there is no reference (null).
     */
    public double[][] referenceWindow() {
        if (size < windowSize) return null;
        return window(Math.min(windowSize, size - windowSize));
    }

    /** windowSize rows ending {@code gap} rows before the newest row. */
    private double[][] window(int gap) {
        if (size < windowSize + gap) return null;
        int start = size - gap - windowSize;   // offset from the oldest row
        double[][] out = new double[numFeatures][windowSize];
        for (int f = 0; f < numFeatures; f++) {
            for (int i = 0; i < windowSize; i++) out[f][i] = rolling[f][(head + start + i) % capacity];
        }
        return out;
    }

    public void reset() {
        head = 0;
        size = 0;
    }
}
