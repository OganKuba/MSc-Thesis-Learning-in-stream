package thesis.discretization;

/**
 * PiD for a single feature. Life cycle: buffer {@code warmupN} values → build the Layer 1
 * histogram from them → update it per value, widening its range when values fall outside it
 * or pile up in the edge bins → merge into {@code b2} Layer 2 bins on request.
 */
public class FeatureDiscretizer {

    /** Returned by {@link #discretize} during warm-up and for non-finite values. */
    public static final int UNKNOWN_BIN = -1;

    /** Share of values in the two edge bins that triggers a range expansion. */
    static final double EXPAND_THRESHOLD = 0.20;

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
            expandRange(value);
        }
        l1.update(value, classLabel);
        updatesSinceRecompute++;
        if (l1.shouldExpand(EXPAND_THRESHOLD)) {
            expandRange(value);
        }
    }

    /** Widens the range to include the value, plus 20% padding on each side. */
    private void expandRange(double value) {
        double mn = Math.min(l1.getMin(), value);
        double mx = Math.max(l1.getMax(), value);
        double pad = Math.max((mx - mn) * 0.20, 1e-9);
        l1.rebin(mn - pad, mx + pad);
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
