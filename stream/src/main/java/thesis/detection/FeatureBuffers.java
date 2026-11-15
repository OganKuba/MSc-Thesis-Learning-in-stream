package thesis.detection;

/**
 * Rolling window of the last {@code windowSize} rows, per feature, for the Level 2 KS test.
 * Windows are returned as copies indexed {@code [feature][row]}, oldest row first.
 */
public class FeatureBuffers {

    private final int numFeatures;
    private final int windowSize;
    private final double[][] rolling;   // ring buffer, oldest row at head
    private int head;
    private int size;

    public FeatureBuffers(int numFeatures, int windowSize) {
        this.numFeatures = numFeatures;
        this.windowSize = windowSize;
        this.rolling = new double[numFeatures][windowSize];
    }

    /** Appends one row, dropping the oldest once the window is full. */
    public void push(double[] values) {
        if (size < windowSize) {
            int slot = (head + size) % windowSize;
            for (int f = 0; f < numFeatures; f++) rolling[f][slot] = values[f];
            size++;
        } else {
            for (int f = 0; f < numFeatures; f++) rolling[f][head] = values[f];
            head = (head + 1) % windowSize;
        }
    }

    public boolean isFull() { return size == windowSize; }

    /** A copy of the last windowSize rows, oldest first, or null while the window is not full. */
    public double[][] latestWindow() {
        if (size < windowSize) return null;
        double[][] out = new double[numFeatures][windowSize];
        for (int f = 0; f < numFeatures; f++) {
            for (int i = 0; i < windowSize; i++) out[f][i] = rolling[f][(head + i) % windowSize];
        }
        return out;
    }

    public void reset() {
        head = 0;
        size = 0;
    }
}
