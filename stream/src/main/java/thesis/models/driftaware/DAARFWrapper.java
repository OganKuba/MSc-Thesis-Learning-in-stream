package thesis.models.driftaware;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import lombok.Getter;
import moa.classifiers.trees.ARFHoeffdingTree;
import thesis.selection.FeatureSelector;

import java.util.Arrays;
import java.util.Set;

/**
 * DA-ARF. Each tree keeps ARF's per-node random subspacing inside its own feature pool. External
 * alarm: the lowest-accuracy trees whose pool overlaps the unstable drifting set are reset (RESET)
 * or have only the drifting positions swapped (SURGICAL, diagnostic). Vote: rank-weighted top-K
 * trees by recent accuracy.
 */
public class DAARFWrapper extends DriftAwareEnsemble {

    /** RESET: chosen trees are replaced by new ones. SURGICAL: their pools are repaired in place. */
    public enum ExternalActionMode { RESET, SURGICAL }

    /** Fraction of the ensemble that one external alarm may reset. */
    public static final double EXTERNAL_RESET_FRACTION = 0.20;

    /** Cumulative adaptation counters; differences between snapshots are logged as events. */
    public record Counters(long extKeep, long extFull, long extSurgical, long extNoReplacement,
                           long intrinsicFullReset, long bkgPromotions) {
        public Counters minus(Counters o) {
            return new Counters(extKeep - o.extKeep, extFull - o.extFull, extSurgical - o.extSurgical,
                    extNoReplacement - o.extNoReplacement,
                    intrinsicFullReset - o.intrinsicFullReset, bkgPromotions - o.bkgPromotions);
        }
    }

    private final ExternalActionMode externalActionMode;

    @Getter private long extKeepCount;
    @Getter private long extFullCount;
    @Getter private long extSurgicalCount;
    @Getter private long extNoReplacementCount;

    public DAARFWrapper(FeatureSelector selector, InstancesHeader fullHeader, int numClasses,
                        DriftAwareParams params, ExternalActionMode externalActionMode,
                        long seed, FeatureImportance importance) {
        super(selector, fullHeader, numClasses, checkDeltas(params), seed, importance, "_daarf");
        if (externalActionMode == null) throw new IllegalArgumentException("externalActionMode must not be null");
        this.externalActionMode = externalActionMode;
    }

    private static DriftAwareParams checkDeltas(DriftAwareParams p) {
        if (p.tree().driftDelta() > p.tree().warningDelta())
            throw new IllegalArgumentException("driftDelta must be <= warningDelta");
        return p;
    }

    /** Snapshot of the cumulative counters. */
    public Counters counters() {
        return new Counters(extKeepCount, extFullCount, extSurgicalCount, extNoReplacementCount,
                getIntrinsicFullResetCount(), getBkgPromotions());
    }

    /** As MOA ARF builds its trees (-e 2000000): memory checked every 2 million training weight. */
    @Override
    protected ARFHoeffdingTree newTree(int dim, InstancesHeader header) {
        ARFHoeffdingTree t = super.newTree(dim, header);
        t.memoryEstimatePeriodOption.setValue(2_000_000);
        return t;
    }

    /** MOA ARF default (60%, rounded): each split considers round(0.6 * pool) features of the tree's pool. */
    @Override
    protected int perNodeSubspaceSize(int dim) {
        return Math.max(1, Math.min(dim, (int) Math.round(0.6 * dim)));
    }

    /**
     * Rank-weighted vote of the top-K trees by recent accuracy (rank r gets weight k - r).
     * With topKFraction = 1 (DA-ARF-A/AB) every tree votes, still rank-weighted. Falls back to a
     * plain vote of all trees if no top-K tree gives usable votes.
     */
    @Override
    public double[] predictProba(Instance full) {
        int n = ensemble.length;
        double[] agg = new double[numClasses];
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        final double[] accs = new double[n];
        for (int i = 0; i < n; i++) accs[i] = ensemble[i].recentAccuracy();
        Arrays.sort(order, (a, b) -> Double.compare(accs[b], accs[a]));

        int k = Math.min(n, Math.max(1, (int) Math.ceil(n * params.topKFraction())));
        double wSum = 0.0;
        int used = 0;
        for (int rank = 0; rank < k; rank++) {
            double[] v = ensemble[order[rank]].votes(full, space);
            if (v == null || v.length == 0) continue;
            double s = 0.0;
            for (double x : v) s += x;
            if (!(s > 0.0) || !Double.isFinite(s)) continue;
            double w = k - rank;
            int upTo = Math.min(v.length, numClasses);
            for (int c = 0; c < upTo; c++) agg[c] += w * (v[c] / s);
            wSum += w;
            used++;
        }
        if (used == 0 || !(wSum > 0.0)) {
            for (Member m : ensemble) {
                double[] v = m.votes(full, space);
                if (v == null || v.length == 0) continue;
                double s = 0.0;
                for (double x : v) s += x;
                if (!(s > 0.0)) continue;
                int upTo = Math.min(v.length, numClasses);
                for (int c = 0; c < upTo; c++) agg[c] += v[c] / s;
                wSum += 1.0;
            }
            if (!(wSum > 0.0)) return new double[numClasses];
        }
        double aggSum = 0.0;
        for (int i = 0; i < numClasses; i++) { agg[i] /= wSum; aggSum += agg[i]; }
        if (!(aggSum > 0.0)) return agg;
        for (int i = 0; i < numClasses; i++) agg[i] /= aggSum;
        return agg;
    }

    /**
     * External reaction: among trees whose pool contains an unstable drifting feature, the
     * lowest-accuracy ones (at most EXTERNAL_RESET_FRACTION of the ensemble) are reset or
     * repaired; all others are kept. Alarms without localized features are ignored.
     */
    @Override
    protected void onDriftAlarm(Set<Integer> drifting) {
        if (drifting.isEmpty()) return;
        Set<Integer> unstable = unstableFeatures(drifting);
        int n = ensemble.length;
        if (unstable.isEmpty()) {
            extKeepCount += n;
            return;
        }

        // 1. Candidates: trees that use at least one unstable feature.
        boolean[] candidate = new boolean[n];
        int candidateCount = 0;
        for (int i = 0; i < n; i++) {
            for (int s : ensemble[i].subspace) {
                if (unstable.contains(s)) {
                    candidate[i] = true;
                    candidateCount++;
                    break;
                }
            }
        }

        // 2. Pick the weakest candidates, up to the reset budget.
        int resetLimit = (int) Math.ceil(n * EXTERNAL_RESET_FRACTION);
        resetLimit = Math.max(1, Math.min(resetLimit, candidateCount));
        boolean[] reset = lowestAccuracyCandidates(candidate, resetLimit);
        boolean[] driftMask = new boolean[origDim];
        for (int u : unstable) if (u >= 0 && u < origDim) driftMask[u] = true;

        // 3. Act on them; a reset tree gets a new pool that avoids the unstable features.
        for (int i = 0; i < n; i++) {
            if (!reset[i]) {
                extKeepCount++;
            } else if (externalActionMode == ExternalActionMode.SURGICAL) {
                if (surgicalReplaceLearner(i, driftMask)) extSurgicalCount++;
                else extNoReplacementCount++;
            } else {
                ensemble[i] = newMember(unstable);
                extFullCount++;
            }
        }
    }

    private Set<Integer> unstableFeatures(Set<Integer> drifting) {
        if (importance == null) return drifting;
        double[] scores = importance.getImportance();
        if (scores == null || scores.length != origDim) return drifting;
        return lowImportanceDrifting(drifting, scores);
    }

    /** Keeps the trained tree and swaps only its drifting, type-compatible feature positions. */
    private boolean surgicalReplaceLearner(int idx, boolean[] driftingMask) {
        Member m = ensemble[idx];
        double[] scores = (importance == null) ? null : importance.getImportance();
        if (scores == null || scores.length != origDim) return false;
        int[] newSub = surgicalReplaceSubspace(m.subspace, driftingMask, scores);
        if (Arrays.equals(newSub, m.subspace)) return false;
        m.subspace = newSub;
        m.reducedHeader = reducedHeader(newSub);
        return true;
    }

    /**
     * Drifting positions, weakest first, each take the best unused non-drifting candidate of the
     * same attribute type (numeric or nominal) that is an acceptable replacement.
     */
    private int[] surgicalReplaceSubspace(int[] currentSub, boolean[] driftingMask, double[] scores) {
        boolean[] inSub = new boolean[origDim];
        for (int s : currentSub) if (s >= 0 && s < origDim) inSub[s] = true;

        int candCount = 0;
        for (int i = 0; i < origDim; i++) if (!inSub[i] && !driftingMask[i]) candCount++;
        if (candCount == 0) return currentSub;
        Integer[] cand = new Integer[candCount];
        int c = 0;
        for (int i = 0; i < origDim; i++) if (!inSub[i] && !driftingMask[i]) cand[c++] = i;
        Arrays.sort(cand, (a, b) -> Double.compare(scoreAt(scores, b), scoreAt(scores, a)));

        int dpc = 0;
        for (int s : currentSub) if (s >= 0 && s < origDim && driftingMask[s]) dpc++;
        Integer[] order = new Integer[dpc];
        int o = 0;
        for (int i = 0; i < currentSub.length; i++) {
            int s = currentSub[i];
            if (s >= 0 && s < origDim && driftingMask[s]) order[o++] = i;
        }
        Arrays.sort(order, (a, b) -> Double.compare(
                scoreAt(scores, currentSub[a]), scoreAt(scores, currentSub[b])));

        int[] result = currentSub.clone();
        boolean[] used = new boolean[candCount];
        for (int pos : order) {
            for (int k = 0; k < candCount; k++) {
                if (used[k]) continue;
                int f = cand[k];
                if (!sameAttrType(f, result[pos])) continue;
                if (acceptableReplacement(scoreAt(scores, f), scoreAt(scores, result[pos]))) {
                    result[pos] = f;
                    used[k] = true;
                    break;
                }
            }
        }
        return result;
    }

    private boolean sameAttrType(int a, int b) {
        InstancesHeader h = space.getHeader();
        return h.attribute(space.attrIndexOf(a)).isNumeric()
                == h.attribute(space.attrIndexOf(b)).isNumeric();
    }

    /** Up to {@code limit} candidates with the lowest recent accuracy; ties go to the lower index. */
    private boolean[] lowestAccuracyCandidates(boolean[] candidate, int limit) {
        boolean[] selected = new boolean[candidate.length];
        for (int picked = 0; picked < limit; picked++) {
            int best = -1;
            for (int i = 0; i < candidate.length; i++) {
                if (!candidate[i] || selected[i]) continue;
                if (best < 0 || ensemble[i].recentAccuracy() < ensemble[best].recentAccuracy()) best = i;
            }
            if (best < 0) break;
            selected[best] = true;
        }
        return selected;
    }

}
