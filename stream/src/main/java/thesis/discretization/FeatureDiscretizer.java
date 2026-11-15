package thesis.discretization;

/**
 * PiD for a single feature. Life cycle: buffer {@code warmupN} values → build the Layer 1
 * histogram from them → update it per value, widening its range on one side when a value
 * falls outside it or values pile up in an edge bin → merge into {@code b2} Layer 2 bins on
 * request. The range never shrinks.
 */
public class FeatureDiscretizer {

    /** Returned by {@link #discretize} during warm-up and for non-finite values. */
    public static final int UNKNOWN_BIN = -1;

    /** Share of values in the two edge bins that triggers a range expansion. */
    static final double EXPAND_THRESHOLD = 0.20;
    /** Padding added on the widened side, as a share of the span. */
    private static final double RANGE_PADDING = 0.20;

    private final int b1;
    private final int b2;
    private final int numClasses;
    private final int warmupN;

    private boolean ready;
    private double[] warmupBuffer;
    private int[] warmupClasses;
    private int warmupCount;

    private Layer1Histogram l1;
    private int[] l1ToL2;
    private long updatesSinceRecompute;
    private long expansions;

    public FeatureDiscretizer(int b1, int b2, int numClasses, int warmupN) {
        if (b1 < 4) throw new IllegalArgumentException("b1 must be >= 4");
        if (b2 < 2 || b2 > b1) throw new IllegalArgumentException("require 2 <= b2 <= b1");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        if (warmupN < b1) throw new IllegalArgumentException("warmupN must be >= b1");
        this.b1 = b1;
        this.b2 = b2;
        this.numClasses = numClasses;
        this.warmupN = warmupN;
        this.warmupBuffer = new double[warmupN];
        this.warmupClasses = new int[warmupN];
    }

    /**
     * Adds one labelled value. Does not merge Layer 2 by itself; the caller decides when
     * (see {@link PiDDiscretizer}). Non-finite values are ignored.
     */
    public void update(double value, int classLabel) {
        if (classLabel < 0 || classLabel >= numClasses) {
            throw new IllegalArgumentException("classLabel out of range: " + classLabel);
        }
        if (!Double.isFinite(value)) return;
        if (!ready) {
            warmupBuffer[warmupCount] = value;
            warmupClasses[warmupCount] = classLabel;
            warmupCount++;
            if (warmupCount == warmupN) initializeFromWarmup();
            return;
        }
        if (value < l1.getMin() || value >= l1.getMax()) {
            expandToInclude(value);
        }
        l1.update(value, classLabel);
        updatesSinceRecompute++;
        if (l1.shouldExpand(EXPAND_THRESHOLD)) {
            expandSaturatedEdge();
        }
    }

    /**
     * Widens the range on the side the value fell out of, padded by 20% of the new span. The
     * other side is kept, so one outlier does not stretch the range where there are no values.
     */
    private void expandToInclude(double value) {
        double mn = l1.getMin();
        double mx = l1.getMax();
        double pad = Math.max((Math.max(mx, value) - Math.min(mn, value)) * RANGE_PADDING, 1e-9);
        if (value < mn) mn = value - pad;
        else mx = value + pad;
        l1.rebin(mn, mx);
        expansions++;
    }

    /** Widens the range by 20% of its span on the side whose edge bin holds more values. */
    private void expandSaturatedEdge() {
        double mn = l1.getMin();
        double mx = l1.getMax();
        double pad = Math.max((mx - mn) * RANGE_PADDING, 1e-9);
        int[] counts = l1.getBinCounts();
        if (counts[0] >= counts[counts.length - 1]) mn -= pad;
        else mx += pad;
        l1.rebin(mn, mx);
        expansions++;
    }

    /** Builds Layer 1 from the warm-up buffer and makes the first Layer 2 merge. */
    private void initializeFromWarmup() {
        l1 = Layer1Histogram.fromWarmup(warmupBuffer, warmupClasses, b1, numClasses);
        ready = true;
        warmupBuffer = null;
        warmupClasses = null;
        recomputeLayer2();
    }

    public int discretize(double value) {
        if (!ready) return UNKNOWN_BIN;
        if (!Double.isFinite(value)) return UNKNOWN_BIN;
        return l1ToL2[l1.bin(value)];
    }

    /** Re-merges Layer 1 into b2 class-aware bins (see {@link Layer2Merger}). */
    public void recomputeLayer2() {
        if (!ready) return;
        l1ToL2 = Layer2Merger.merge(l1.getBinCounts(), l1.getClassCounts(), b2, numClasses);
        updatesSinceRecompute = 0;
    }

    /**
     * Multiplies the Layer 1 counts by {@code decay}, keeping the range, and re-merges Layer 2
     * at once from the decayed counts. The next merge, which also sees post-alarm rows, comes
     * {@code recomputeEvery} updates later. Used on a drift alarm so that post-drift values
     * outweigh the old ones in the counts.
     */
    public void softReset(double decay) {
        if (!ready) return;
        if (!(decay > 0.0 && decay < 1.0)) throw new IllegalArgumentException("decay in (0,1)");
        l1.decay(decay);
        recomputeLayer2();
    }

    /** Value counts per Layer 2 bin and class, {@code [bin][class]} (all zero during warm-up). */
    public int[][] l2ClassCounts() {
        int[][] out = new int[b2][numClasses];
        if (!ready) return out;
        int[][] cc = l1.getClassCounts();
        for (int i = 0; i < b1; i++) {
            for (int c = 0; c < numClasses; c++) {
                out[l1ToL2[i]][c] += cc[i][c];
            }
        }
        return out;
    }

    public boolean isReady()                { return ready; }
    public long getUpdatesSinceRecompute()  { return updatesSinceRecompute; }
    /** Range expansions since construction. */
    public long getExpansions()             { return expansions; }
    /** The Layer 1 histogram, or null during warm-up. */
    public Layer1Histogram getLayer1()      { return l1; }
}
