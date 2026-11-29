package thesis.discretization;

/**
 * Layer 1 of PiD: an equal-width histogram over [min, max) with {@code b1} bins and class
 * counts per bin. Values outside the range are counted in the edge bins.
 */
public class Layer1Histogram {

    private final int b1;
    private final int numClasses;

    private double min;
    private double max;
    private double width;
    private int[] binCounts;
    private int[][] classCounts;

    public Layer1Histogram(int b1, int numClasses, double min, double max) {
        if (b1 < 4) throw new IllegalArgumentException("b1 must be >= 4");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        if (!(max > min)) throw new IllegalArgumentException("max must be > min");
        this.b1 = b1;
        this.numClasses = numClasses;
        this.min = min;
        this.max = max;
        this.width = (max - min) / b1;
        this.binCounts = new int[b1];
        this.classCounts = new int[b1][numClasses];
    }

    /**
     * Builds the histogram over the warm-up range plus a 10% margin on each side and fills it
     * with the warm-up values. A constant warm-up gets the range value ± 0.5.
     */
    public static Layer1Histogram fromWarmup(double[] values, int[] classes,
                                             int b1, int numClasses) {
        double mn = Double.POSITIVE_INFINITY;
        double mx = Double.NEGATIVE_INFINITY;
        for (double v : values) {
            if (!Double.isFinite(v)) continue;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (!(mn < mx)) { mn -= 0.5; mx += 0.5; }
        double margin = Math.max((mx - mn) * 0.10, 1e-9);
        Layer1Histogram h = new Layer1Histogram(b1, numClasses, mn - margin, mx + margin);
        for (int i = 0; i < values.length; i++) {
            if (Double.isFinite(values[i])) h.update(values[i], classes[i]);
        }
        return h;
    }

    /** Counts one value in its bin (out-of-range values in the edge bins). */
    public void update(double value, int classLabel) {
        int idx = bin(value);
        binCounts[idx]++;
        classCounts[idx][classLabel]++;
    }

    /** Bin index of the value, clamped to 0..b1-1. */
    public int bin(double value) {
        int idx = (int) Math.floor((value - min) / width);
        if (idx < 0) idx = 0;
        if (idx >= b1) idx = b1 - 1;
        return idx;
    }

    /** True if, after at least 50 values, the two edge bins hold more than the given share. */
    public boolean shouldExpand(double saturationThreshold) {
        long total = totalCount();
        if (total < 50) return false;
        long edges = (long) binCounts[0] + binCounts[b1 - 1];
        return (double) edges / total > saturationThreshold;
    }

    public long totalCount() {
        long s = 0;
        for (int c : binCounts) s += c;
        return s;
    }

    /**
     * Multiplies every class count by {@code factor}, rounded to the nearest integer; a bin's
     * count stays the sum of its class counts. Factor 0 empties the histogram; the grid is kept.
     */
    public void scale(double factor) {
        if (!(factor >= 0.0 && factor <= 1.0)) throw new IllegalArgumentException("factor must be in [0,1]");
        for (int i = 0; i < b1; i++) {
            int sum = 0;
            for (int c = 0; c < numClasses; c++) {
                classCounts[i][c] = (int) Math.round(classCounts[i][c] * factor);
                sum += classCounts[i][c];
            }
            binCounts[i] = sum;
        }
    }

    /**
     * Moves to a new range, keeping b1 bins. Each old bin's counts go to the new bin that
     * contains the old bin's centre, so the result is approximate.
     */
    public void rebin(double newMin, double newMax) {
        if (!(newMax > newMin)) throw new IllegalArgumentException("newMax must be > newMin");
        double newWidth = (newMax - newMin) / b1;
        int[] nb = new int[b1];
        int[][] nc = new int[b1][numClasses];
        for (int i = 0; i < b1; i++) {
            if (binCounts[i] == 0) continue;
            double center = min + (i + 0.5) * width;
            int j = (int) Math.floor((center - newMin) / newWidth);
            if (j < 0) j = 0;
            if (j >= b1) j = b1 - 1;
            nb[j] += binCounts[i];
            for (int c = 0; c < numClasses; c++) nc[j][c] += classCounts[i][c];
        }
        this.min = newMin;
        this.max = newMax;
        this.width = newWidth;
        this.binCounts = nb;
        this.classCounts = nc;
    }

    public double getMin()          { return min; }
    public double getMax()          { return max; }
    /** Counts per bin (the live array; callers must not modify it). */
    public int[] getBinCounts()     { return binCounts; }
    /** Counts per bin and class, {@code [bin][class]} (the live array; read only). */
    public int[][] getClassCounts() { return classCounts; }
}
