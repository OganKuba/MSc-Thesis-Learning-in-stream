package thesis.selection;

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

    int size() { return count; }
}
