package thesis.selection;

import thesis.discretization.FeatureDiscretizer;
import thesis.discretization.PiDDiscretizer;

/** Ring buffer of the last {@code capacity} raw labelled rows. */
final class RowWindow {

    private final double[][] rows;
    private final int[] labels;
    private int pos;
    private int count;

    RowWindow(int capacity) {
        if (capacity < 1) throw new IllegalArgumentException("capacity must be >= 1");
        this.rows = new double[capacity][];
        this.labels = new int[capacity];
    }

    /** Stores a copy of the row, dropping the oldest once the window is full. */
    void push(double[] row, int label) {
        rows[pos] = row.clone();
        labels[pos] = label;
        pos = (pos + 1) % rows.length;
        if (count < rows.length) count++;
    }

    void clear() {
        pos = 0;
        count = 0;
    }

    int size() { return count; }

    /**
     * Counts the stored rows of one feature in the discretiser's current Layer-1 grid:
     * {@code [bin][class]}, non-finite values skipped; null while the feature is in warm-up.
     */
    int[][] layer1Counts(PiDDiscretizer discretizer, int feature, int numClasses) {
        FeatureDiscretizer fd = discretizer.getFeature(feature);
        if (fd.getLayer1() == null) return null;
        int[][] out = new int[fd.getLayer1().getBinCounts().length][numClasses];
        for (int i = 0; i < count; i++) {
            double v = rows[i][feature];
            if (Double.isFinite(v)) out[fd.getLayer1().bin(v)][labels[i]]++;
        }
        return out;
    }
}
