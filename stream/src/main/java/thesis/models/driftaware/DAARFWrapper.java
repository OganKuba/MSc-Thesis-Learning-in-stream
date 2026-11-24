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
 * alarm: the lowest-accuracy trees whose pool overlaps the unstable drifting set are reset. Vote:
 * rank-weighted top-K trees by recent accuracy.
 */
public class DAARFWrapper extends DriftAwareEnsemble {

    /** Fraction of the ensemble that one external alarm may reset. */
    public static final double EXTERNAL_RESET_FRACTION = 0.20;

    /** Cumulative adaptation counters; differences between snapshots are logged as events. */
    public record Counters(long extKeep, long extFull, long intrinsicFullReset, long bkgPromotions) {
        public Counters minus(Counters o) {
            return new Counters(extKeep - o.extKeep, extFull - o.extFull,
                    intrinsicFullReset - o.intrinsicFullReset, bkgPromotions - o.bkgPromotions);
        }
    }

    @Getter private long extKeepCount;
    @Getter private long extFullCount;

    /** False for the DA-ARF-0 control: per-tree pools without the external reaction (Component A). */
    private final boolean externalReaction;

    public DAARFWrapper(FeatureSelector selector, InstancesHeader fullHeader, int numClasses,
                        DriftAwareParams params, long seed, FeatureImportance importance) {
        this(selector, fullHeader, numClasses, params, seed, importance, true);
    }

    /**
     * @param externalReaction false gives the DA-ARF-0 control: the same per-tree feature pools and
     *                         intrinsic channel, but global alarms change nothing, so DA-ARF-0 vs ARF
     *                         isolates the pools and DA-ARF-A vs DA-ARF-0 the external reaction
     */
    public DAARFWrapper(FeatureSelector selector, InstancesHeader fullHeader, int numClasses,
                        DriftAwareParams params, long seed, FeatureImportance importance,
                        boolean externalReaction) {
        super(selector, fullHeader, numClasses, checkDeltas(params), seed, importance, "_daarf");
        this.externalReaction = externalReaction;
    }

    private static DriftAwareParams checkDeltas(DriftAwareParams p) {
        if (p.tree().driftDelta() > p.tree().warningDelta())
            throw new IllegalArgumentException("driftDelta must be <= warningDelta");
        return p;
    }

    /** Snapshot of the cumulative counters. */
    public Counters counters() {
        return new Counters(extKeepCount, extFullCount, getIntrinsicFullResetCount(), getBkgPromotions());
    }

    /** As MOA ARF: the background tree is trained on the original instance (weight 1). */
    @Override
    protected int backgroundWeight(int k) {
        return 1;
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
     * Without Component C (topKFraction = 1, DA-ARF-A/AB) the vote of MOA ARF: every tree's
     * normalised vote weighted by its accuracy since creation. With C (DA-ARF-ABC): rank-weighted
     * vote of the top-K trees by recent accuracy (rank r gets weight k - r), falling back to a
     * plain vote of all trees if no top-K tree gives usable votes.
     */
    @Override
    public double[] predictProba(Instance full) {
        if (params.topKFraction() >= 1.0) return accuracyWeightedVote(full);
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

    /** MOA ARF vote: normalised tree votes weighted by accuracy since creation, normalised. */
    private double[] accuracyWeightedVote(Instance full) {
        double[] agg = new double[numClasses];
        for (Member m : ensemble) {
            double[] v = m.votes(full, space);
            if (v == null || v.length == 0) continue;
            double s = 0.0;
            for (double x : v) s += x;
            if (!(s > 0.0)) continue;
            double w = m.voteWeight();
            for (int c = 0; c < Math.min(v.length, numClasses); c++) agg[c] += w * v[c] / s;
        }
        double t = 0.0;
        for (double x : agg) t += x;
        if (t > 0.0) for (int c = 0; c < numClasses; c++) agg[c] /= t;
        return agg;
    }

    @Override public boolean usesDriftAlarm() { return externalReaction; }

    /**
     * External reaction: among trees whose pool contains an unstable drifting feature, the
     * lowest-accuracy ones (at most EXTERNAL_RESET_FRACTION of the ensemble) are reset; all
     * others are kept. An alarm without localized or unstable features keeps every tree.
     */
    @Override
    protected void onDriftAlarm(Set<Integer> drifting) {
        if (!externalReaction) {
            extKeepCount += ensemble.length;
            return;
        }
        Set<Integer> unstable = drifting.isEmpty() ? Set.of() : unstableFeatures(drifting);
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

        // 3. Reset them; a reset tree gets a new pool that avoids the unstable features.
        for (int i = 0; i < n; i++) {
            if (!reset[i]) {
                extKeepCount++;
            } else {
                ensemble[i] = newMember(unstable);
                extFullCount++;
            }
        }
    }

    private Set<Integer> unstableFeatures(Set<Integer> drifting) {
        return importance == null ? drifting : lowImportanceDrifting(drifting, importance.getImportance());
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
