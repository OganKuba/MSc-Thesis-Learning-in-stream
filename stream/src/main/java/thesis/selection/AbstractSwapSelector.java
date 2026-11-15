package thesis.selection;

import lombok.Getter;
import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.FilterRanker;

import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.Set;

/**
 * Common part of S3 and S4: a ring buffer of the last {@code periodN} discretised rows used for
 * periodic re-ranking, per-feature tenure, and bounded swaps of weak selected features.
 */
public abstract class AbstractSwapSelector extends AbstractRankingSelector {

    public static final double DEFAULT_TIE_EPSILON = 0.01;
    public static final double DEFAULT_MAX_SWAP_FRACTION = 0.3;

    /** Outcome of a bounded swap pass; {@code newSet} keeps the old selection order. */
    protected record SwapResult(Set<Integer> newSet, Set<Integer> replacedOut, Set<Integer> replacedIn,
                                int swaps) {}

    /** Outcome of replacing the selection with the current significance set. */
    protected record Reselection(int[] oldSelection, Set<Integer> removedOut, Set<Integer> addedIn,
                                 boolean changed) {}

    @Getter protected final int periodN;
    @Getter protected final int minTenure;
    @Getter protected final int maxSwapsPerCycle;
    @Getter protected final double tieEpsilon;

    private final int[][] ringBins;
    private final int[] ringLabels;
    private int ringPos;
    private int ringCount;

    /**
     * Rows each feature has been selected since it was swapped in. Features of the initial
     * selection start at Long.MAX_VALUE / 2, so they can be swapped out at once.
     */
    protected long[] tenure;
    @Getter protected long updates;

    protected AbstractSwapSelector(int numFeatures, int numClasses, int k, int periodN, int minTenure,
                                   PiDDiscretizer discretizer, RankerFactory rankerFactory,
                                   double tieEpsilon, double maxSwapFraction, AdaptiveCount count) {
        super(numFeatures, numClasses, k, discretizer, rankerFactory, count);
        if (periodN < 100) throw new IllegalArgumentException("periodN must be >= 100, got " + periodN);
        if (minTenure < 0) throw new IllegalArgumentException("minTenure must be >= 0");
        if (!(tieEpsilon >= 0.0)) throw new IllegalArgumentException("tieEpsilon must be >= 0");
        if (!(maxSwapFraction > 0.0 && maxSwapFraction <= 1.0))
            throw new IllegalArgumentException("maxSwapFraction must be in (0,1]");
        this.periodN = periodN;
        this.minTenure = minTenure;
        this.tieEpsilon = tieEpsilon;
        this.maxSwapsPerCycle = Math.max(1, (int) Math.ceil(this.k * maxSwapFraction));
        this.ringBins = new int[periodN][];
        this.ringLabels = new int[periodN];
    }

    /** Ranks features on the warm-up window, fills the ring and sets the initial selection. */
    protected void initializeSelection(double[][] window, int[] labels) {
        FilterRanker ranker = trainOnWarmup(window, labels, this::pushRing);
        int[] top = adaptive() ? significantFeatures() : ranker.selectTopK(k);
        Arrays.sort(top);
        selection = top;
        tenure = new long[numFeatures];
        for (int idx : top) tenure[idx] = Long.MAX_VALUE / 2;
        updates = 0;
        initialized = true;
    }

    /** Updates the discretiser and ring with one instance; returns its bins or null if not ready. */
    protected int[] observe(double[] instance, int classLabel) {
        if (allFinite(instance)) discretizer.update(instance, classLabel);
        if (!discretizer.isReady()) return null;
        int[] bins = discretizer.discretizeAll(instance);
        pushRing(bins, classLabel);
        updates++;
        for (int idx : selection) {
            if (tenure[idx] < Long.MAX_VALUE / 2) tenure[idx]++;
        }
        return bins;
    }

    /** Fresh ranker trained on the ring buffer. */
    protected FilterRanker rankRing() {
        FilterRanker ranker = newRanker();
        for (int i = 0; i < ringCount; i++) ranker.update(ringBins[i], ringLabels[i]);
        return ranker;
    }

    /** Swaps out (ascending score) for in (descending score) while the gain exceeds tieEpsilon. */
    protected SwapResult boundedSwap(int[] outCandidates, int[] inCandidates, double[] scores, int maxSwaps) {
        Set<Integer> newSet = new LinkedHashSet<>();
        for (int idx : selection) newSet.add(idx);
        Set<Integer> replacedOut = new LinkedHashSet<>();
        Set<Integer> replacedIn = new LinkedHashSet<>();
        int swaps = 0;
        int maxS = Math.min(maxSwaps, Math.min(outCandidates.length, inCandidates.length));
        for (int s = 0; s < maxS; s++) {
            int outIdx = outCandidates[s];
            int inIdx = inCandidates[s];
            if (!(scores[inIdx] > scores[outIdx] + tieEpsilon)) break;
            newSet.remove(outIdx);
            newSet.add(inIdx);
            tenure[inIdx] = 0;
            replacedOut.add(outIdx);
            replacedIn.add(inIdx);
            swaps++;
        }
        return new SwapResult(newSet, replacedOut, replacedIn, swaps);
    }

    /** Commits a swapped set of size k as the sorted selection. */
    protected void commit(Set<Integer> newSet, String trigger) {
        if (newSet.size() != k)
            throw new IllegalStateException("expected " + k + " features, got " + newSet.size());
        int[] arr = new int[k];
        int i = 0;
        for (int f : newSet) arr[i++] = f;
        Arrays.sort(arr);
        selection = arr;
        lastSelectionTrigger = trigger;
    }

    /** Adaptive mode: replaces the selection with the current significance set. */
    protected Reselection reselectSignificant(String trigger) {
        int[] oldSel = selection;
        int[] newSel = significantFeatures();
        Set<Integer> oldSet = new HashSet<>();
        for (int f : oldSel) oldSet.add(f);
        Set<Integer> newSet = new HashSet<>();
        for (int f : newSel) newSet.add(f);
        Set<Integer> addedIn = new LinkedHashSet<>();
        Set<Integer> removedOut = new LinkedHashSet<>();
        for (int f : newSel) if (!oldSet.contains(f)) { tenure[f] = 0; addedIn.add(f); }
        for (int f : oldSel) if (!newSet.contains(f)) removedOut.add(f);
        boolean changed = !Arrays.equals(oldSel, newSel);
        selection = newSel;
        if (changed) lastSelectionTrigger = trigger;
        return new Reselection(oldSel, removedOut, addedIn, changed);
    }

    /** Selected features whose tenure is at least minTenure (optionally restricted to targets). */
    protected int[] eligibleOut(Set<Integer> targets) {
        int[] out = new int[selection.length];
        int n = 0;
        for (int idx : selection) {
            if ((targets == null || targets.contains(idx)) && tenure[idx] >= minTenure) out[n++] = idx;
        }
        return Arrays.copyOf(out, n);
    }

    /** Features outside the selection and outside {@code blocked}. */
    protected int[] eligibleIn(Set<Integer> blocked) {
        boolean[] inSel = new boolean[numFeatures];
        for (int idx : selection) inSel[idx] = true;
        int[] out = new int[numFeatures];
        int n = 0;
        for (int f = 0; f < numFeatures; f++) {
            if (!inSel[f] && (blocked == null || !blocked.contains(f))) out[n++] = f;
        }
        return Arrays.copyOf(out, n);
    }

    private void pushRing(int[] bins, int label) {
        ringBins[ringPos] = bins;
        ringLabels[ringPos] = label;
        ringPos = (ringPos + 1) % periodN;
        if (ringCount < periodN) ringCount++;
    }

    public int getRingSize() { return ringCount; }

    public long[] getTenureSnapshot() {
        ensureInitialized();
        return tenure.clone();
    }

    protected static double stabilityRatio(int[] oldSel, int[] newSel) {
        Set<Integer> oldSet = new HashSet<>();
        for (int i : oldSel) oldSet.add(i);
        int kept = 0;
        for (int i : newSel) if (oldSet.contains(i)) kept++;
        return (double) kept / oldSel.length;
    }

    /** Stable sort of feature indices by score, ties broken by index. */
    protected static void sortByScore(int[] arr, double[] scores, boolean ascending) {
        Integer[] boxed = new Integer[arr.length];
        for (int i = 0; i < arr.length; i++) boxed[i] = arr[i];
        Arrays.sort(boxed, (a, b) -> {
            int cmp = Double.compare(scores[a], scores[b]);
            if (!ascending) cmp = -cmp;
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });
        for (int i = 0; i < arr.length; i++) arr[i] = boxed[i];
    }
}
