package thesis.selection;

import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.FilterRanker;

/**
 * Ring buffer of the last {@code capacity} raw labelled rows. Rows are discretised only when
 * ranked, so every row is counted under the discretiser's current bins; PiD re-merges its
 * bins every few hundred rows, and bins stored on arrival would mix different partitions.
 */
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

    /** Feeds every stored row, discretised now, into {@code ranker} and returns it. */
    FilterRanker rankInto(PiDDiscretizer discretizer, FilterRanker ranker) {
        int start = (pos - count + rows.length) % rows.length;
        for (int i = 0; i < count; i++) {
            int j = (start + i) % rows.length;
            ranker.update(discretizer.discretizeAll(rows[j]), labels[j]);
        }
        return ranker;
    }
}
