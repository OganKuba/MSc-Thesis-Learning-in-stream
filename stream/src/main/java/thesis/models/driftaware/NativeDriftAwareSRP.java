package thesis.models.driftaware;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import lombok.Getter;
import moa.classifiers.core.driftdetection.ADWIN;
import thesis.selection.FeatureSelector;

import java.util.Arrays;
import java.util.Set;
import java.util.function.Consumer;

/**
 * DA-SRP. Each learner uses its whole subspace (SRP-style global subspace). External alarm:
 * KEEP / SURGICAL / FULL per learner by overlap with the unstable drifting set (Component A),
 * importance-weighted sampling (Component B), optional top-K importance-weighted vote (Component C).
 */
public class NativeDriftAwareSRP extends DriftAwareEnsemble {

    /**
     * DA-SRP specific settings; {@code correctionAlpha = 0} disables Component C.
     *
     * @param tau                         overlap share at which a learner is rebuilt (FULL)
     *                                    instead of repaired (SURGICAL)
     * @param correctionAlpha             weight of the top-K vote in the blend with the plain vote
     * @param maxBlendAlpha               upper cap on correctionAlpha
     * @param unlocalizedFallbackFraction share of learners refreshed by an alarm with no
     *                                    localized features (0 = do nothing)
     */
    public record Options(double tau, double correctionAlpha, double maxBlendAlpha,
                          double unlocalizedFallbackFraction) {
        public Options {
            if (!(tau > 0.0 && tau <= 1.0)) throw new IllegalArgumentException("tau must be in (0,1]");
            if (!(correctionAlpha >= 0.0 && correctionAlpha <= 1.0))
                throw new IllegalArgumentException("correctionAlpha must be in [0,1]");
            if (!(maxBlendAlpha >= 0.0 && maxBlendAlpha <= 1.0))
                throw new IllegalArgumentException("maxBlendAlpha must be in [0,1]");
            if (!(unlocalizedFallbackFraction >= 0.0 && unlocalizedFallbackFraction <= 1.0))
                throw new IllegalArgumentException("unlocalizedFallbackFraction must be in [0,1]");
        }
    }

    private final Options options;
    private long instanceCounter;

    @Getter private long totalKept;
    @Getter private long totalSurgical;
    @Getter private long totalFull;
    @Getter private long totalNoReplacement;

    private Consumer<DriftEvent> driftListener;

    public NativeDriftAwareSRP(FeatureSelector selector, InstancesHeader fullHeader, int numClasses,
                               DriftAwareParams params, Options options,
                               long seed, FeatureImportance importance) {
        super(selector, fullHeader, numClasses, params, seed, importance, "_dasrp");
        this.options = options;
    }

    /** SRP default subspace: ceil(0.6 * d), at least 2 and at most d. */
    public static int defaultSubspaceSize(int origDim) {
        return Math.max(2, Math.min(origDim, (int) Math.ceil(0.6 * origDim)));
    }

    public void setDriftListener(Consumer<DriftEvent> listener) {
        this.driftListener = listener;
    }

    /** SRP-style: every split may use all features of the learner's subspace. */
    @Override
    protected int perNodeSubspaceSize(int dim) {
        return dim;
    }

    @Override
    public void train(Instance full, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        instanceCounter++;
        super.train(full, classLabel, driftAlarm, driftingFeatures);
    }

    @Override
    protected void onDriftAlarm(Set<Integer> drifting) {
        DriftActionSummary s = handleDrift(drifting, resolveScores());
        if (driftListener != null) driftListener.accept(new DriftEvent(instanceCounter, drifting, s));
    }

    /** Importance if it has a positive entry, else the IG scores, else null (uniform actions). */
    private double[] resolveScores() {
        if (importance == null) return null;
        double[] imp = importance.getImportance();
        if (imp != null && imp.length == origDim && hasAnyPositive(imp)) return imp;
        double[] mi = importance.getMIScores();
        if (mi != null && mi.length == origDim && hasAnyPositive(mi)) return mi;
        return null;
    }

    /**
     * External reaction (Component A). Per learner, by the share of its subspace in the unstable
     * drifting set: no overlap → KEEP; share below tau → SURGICAL (swap only the drifting
     * positions, keep the tree); otherwise → FULL (new subspace avoiding the unstable set, new tree).
     *
     * @param driftingOriginal features localized by Level 2
     * @param scoresOriginal   per-feature scores used to rank replacements, or null for uniform
     */
    public DriftActionSummary handleDrift(Set<Integer> driftingOriginal, double[] scoresOriginal) {
        boolean hasScores = scoresOriginal != null && scoresOriginal.length == origDim;
        if (driftingOriginal == null || driftingOriginal.isEmpty()) {
            if (options.unlocalizedFallbackFraction() > 0.0) return handleUnlocalized(hasScores ? scoresOriginal : null);
            return new DriftActionSummary(ensemble.length);
        }
        Set<Integer> unstable = hasScores ? lowImportanceDrifting(driftingOriginal, scoresOriginal) : driftingOriginal;
        boolean[] mask = new boolean[origDim];
        for (int idx : unstable) if (idx >= 0 && idx < origDim) mask[idx] = true;

        DriftActionSummary summary = new DriftActionSummary(ensemble.length);
        for (int li = 0; li < ensemble.length; li++) {
            int[] sub = ensemble[li].subspace;
            if (sub.length == 0) { summary.record(li, DriftActionSummary.Action.KEEP, 0, 0, 0); continue; }
            int overlap = 0;
            for (int s : sub) if (s >= 0 && s < origDim && mask[s]) overlap++;
            double frac = overlap / (double) sub.length;
            if (overlap == 0) {
                summary.record(li, DriftActionSummary.Action.KEEP, 0, sub.length, 0);
            } else if (frac < options.tau()) {
                int[] result = hasScores ? surgicalReplace(sub, scoresOriginal, mask) : surgicalReplaceUniform(sub, mask);
                int swaps = countDifferences(result, sub);
                if (swaps == 0) {
                    summary.record(li, DriftActionSummary.Action.NO_REPLACEMENT, overlap, sub.length, 0);
                } else {
                    rebuildSubspace(li, result);
                    summary.record(li, DriftActionSummary.Action.SURGICAL, overlap, sub.length, swaps);
                }
            } else {
                Set<Integer> avoid = (origDim - unstable.size() < sub.length) ? Set.of() : unstable;
                int[] newSub = sampleSubspace(avoid);
                rebuildSubspace(li, newSub);
                resetLearner(li, newSub);
                summary.record(li, DriftActionSummary.Action.FULL, overlap, sub.length, sub.length);
            }
        }
        accumulate(summary);
        return summary;
    }

    /** Alarm without localised features: refresh the lowest-scored (or random) fraction of learners. */
    private DriftActionSummary handleUnlocalized(double[] scores) {
        int n = ensemble.length;
        DriftActionSummary summary = new DriftActionSummary(n);
        int target = Math.max(1, Math.min(n, (int) Math.ceil(n * options.unlocalizedFallbackFraction())));
        boolean[] refresh;
        if (scores != null) {
            double[] subScore = new double[n];
            Arrays.fill(subScore, Double.POSITIVE_INFINITY);
            for (int li = 0; li < n; li++) {
                int[] sub = ensemble[li].subspace;
                if (sub.length == 0) continue;
                double s = 0;
                int c = 0;
                for (int f : sub) if (f >= 0 && f < origDim && Double.isFinite(scores[f])) { s += scores[f]; c++; }
                subScore[li] = (c == 0) ? Double.POSITIVE_INFINITY : s / c;
            }
            refresh = lowestScored(subScore, target);
        } else {
            refresh = uniformlyChosen(n, target);
        }
        for (int li = 0; li < n; li++) {
            int[] sub = ensemble[li].subspace;
            if (sub.length == 0 || !refresh[li]) {
                summary.record(li, DriftActionSummary.Action.KEEP, 0, sub.length, 0);
                continue;
            }
            int[] newSub = sampleSubspace(Set.of());
            rebuildSubspace(li, newSub);
            resetLearner(li, newSub);
            summary.record(li, DriftActionSummary.Action.FULL, 0, sub.length, sub.length);
        }
        totalKept += summary.getKeptCount();
        totalFull += summary.getFullCount();
        return summary;
    }

    private void accumulate(DriftActionSummary s) {
        totalKept += s.getKeptCount();
        totalSurgical += s.getSurgicalCount();
        totalFull += s.getFullCount();
        totalNoReplacement += s.getNoReplacementCount();
    }

    private boolean[] uniformlyChosen(int n, int k) {
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i;
        shuffle(idx);
        boolean[] chosen = new boolean[n];
        for (int i = 0; i < Math.min(k, n); i++) chosen[idx[i]] = true;
        return chosen;
    }

    /**
     * Keeps the tree, re-points its projection to the new subspace: a swapped position now
     * feeds the new feature into the tree's existing splits on that attribute.
     */
    private void rebuildSubspace(int li, int[] newSub) {
        Member m = ensemble[li];
        m.subspace = newSub;
        m.reducedHeader = reducedHeader(newSub);
    }

    /** New tree and fresh ADWIN channels on the learner's current subspace. */
    private void resetLearner(int li, int[] sub) {
        Member m = ensemble[li];
        m.tree = newTree(sub.length, m.reducedHeader);
        m.drift = new ADWIN(params.tree().driftDelta());
        m.warning = newWarningDetector();
        m.background = null;
        m.resetWindow();
    }

    /**
     * Swaps drifting positions (weakest first) for the best non-drifting candidates; stops at the
     * first candidate that is not an acceptable replacement.
     */
    private int[] surgicalReplace(int[] currentSub, double[] scores, boolean[] driftingMask) {
        int[] cand = replacementCandidates(currentSub, driftingMask);
        if (cand.length == 0) return currentSub.clone();
        sortIndicesByScoreDesc(cand, scores);
        int[] sortedPos = driftingPositions(currentSub, driftingMask);
        sortPositionsByCurrentScoreAsc(sortedPos, currentSub, scores);

        int[] result = currentSub.clone();
        int ci = 0;
        for (int p = 0; p < sortedPos.length && ci < cand.length; p++) {
            int pos = sortedPos[p];
            int repl = cand[ci];
            if (acceptableReplacement(scores[repl], scores[result[pos]])) { result[pos] = repl; ci++; }
            else break;
        }
        return result;
    }

    /** Without scores: swaps drifting positions for random non-drifting features. */
    private int[] surgicalReplaceUniform(int[] currentSub, boolean[] driftingMask) {
        int[] cand = replacementCandidates(currentSub, driftingMask);
        if (cand.length == 0) return currentSub.clone();
        shuffle(cand);
        int[] sortedPos = driftingPositions(currentSub, driftingMask);
        shuffle(sortedPos);

        int[] result = currentSub.clone();
        for (int p = 0; p < sortedPos.length && p < cand.length; p++) result[sortedPos[p]] = cand[p];
        return result;
    }

    /** Features neither in the subspace nor drifting, in index order. */
    private int[] replacementCandidates(int[] currentSub, boolean[] driftingMask) {
        boolean[] inSub = new boolean[origDim];
        for (int s : currentSub) if (s >= 0 && s < origDim) inSub[s] = true;
        int[] cand = new int[origDim];
        int j = 0;
        for (int i = 0; i < origDim; i++) if (!inSub[i] && !driftingMask[i]) cand[j++] = i;
        return Arrays.copyOf(cand, j);
    }

    private int[] driftingPositions(int[] currentSub, boolean[] driftingMask) {
        int[] pos = new int[currentSub.length];
        int n = 0;
        for (int i = 0; i < currentSub.length; i++) {
            int s = currentSub[i];
            if (s >= 0 && s < origDim && driftingMask[s]) pos[n++] = i;
        }
        return Arrays.copyOf(pos, n);
    }

    /**
     * Plain vote of all learners; with Component C, blended with a rank-weighted vote of the
     * top-K learners by mean subspace importance: (1 - alpha) * plain + alpha * topK.
     * Falls back to the plain vote whenever the importance or the top-K vote is degenerate.
     */
    @Override
    public double[] predictProba(Instance full) {
        double[] base = ensembleVote(full);
        if (importance == null || options.correctionAlpha() <= 0.0) return base;
        double[] impOrig = importance.getImportance();
        if (impOrig == null || !isAllFinite(impOrig) || !hasAnyPositive(impOrig)) return base;

        // Component C: rank learners by mean subspace importance, rank-weighted vote of the top K.
        int n = ensemble.length;
        double[] raw = new double[n];
        int positive = 0;
        for (int li = 0; li < n; li++) {
            double w = 0;
            int c = 0;
            for (int s : ensemble[li].subspace) {
                if (s >= 0 && s < origDim && Double.isFinite(impOrig[s]) && impOrig[s] >= 0) { w += impOrig[s]; c++; }
            }
            raw[li] = (c == 0) ? 0.0 : w / c;
            if (raw[li] > 0.0) positive++;
        }
        if (positive == 0) return base;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Double.compare(raw[b], raw[a]));
        int k = Math.max(1, Math.min(n, (int) Math.ceil(n * params.topKFraction())));

        // Rank r (0-based) gets weight k - r; each learner's votes are normalised first.
        double[] agg = new double[numClasses];
        double wSum = 0;
        int used = 0;
        for (int rank = 0; rank < k; rank++) {
            int li = order[rank];
            if (!(raw[li] > 0.0)) break;
            double[] v = ensemble[li].votes(full, space);
            if (v == null || v.length == 0 || !isAllFinite(v)) continue;
            double vs = 0;
            for (double x : v) vs += x;
            if (!(vs > 0.0)) continue;
            double w = k - rank;
            int upTo = Math.min(v.length, numClasses);
            for (int ci = 0; ci < upTo; ci++) agg[ci] += w * (v[ci] / vs);
            wSum += w;
            used++;
        }
        if (used == 0 || !(wSum > 0.0)) return base;
        double aggSum = 0;
        for (int i = 0; i < numClasses; i++) { agg[i] /= wSum; aggSum += agg[i]; }
        if (!(aggSum > 0.0)) return base;
        for (int i = 0; i < numClasses; i++) agg[i] /= aggSum;

        // Blend with the plain vote.
        double baseSum = 0;
        for (double v : base) baseSum += v;
        if (!(baseSum > 0.0)) return base;
        double[] baseNorm = new double[numClasses];
        for (int i = 0; i < numClasses; i++) baseNorm[i] = base[i] / baseSum;

        double alpha = Math.max(0.0, Math.min(options.correctionAlpha(), options.maxBlendAlpha()));
        double[] blended = new double[numClasses];
        double bsum = 0;
        for (int i = 0; i < numClasses; i++) { blended[i] = (1 - alpha) * baseNorm[i] + alpha * agg[i]; bsum += blended[i]; }
        if (!(bsum > 0.0) || !isAllFinite(blended)) return base;
        for (int i = 0; i < numClasses; i++) blended[i] /= bsum;
        return blended;
    }

    /** Plain unweighted vote of all learners (normalised per learner). */
    private double[] ensembleVote(Instance full) {
        double[] agg = new double[numClasses];
        double wSum = 0;
        for (Member m : ensemble) {
            double[] v = m.votes(full, space);
            if (v == null || v.length == 0 || !isAllFinite(v)) continue;
            double vs = 0;
            for (double x : v) vs += x;
            if (!(vs > 0.0)) continue;
            int upTo = Math.min(v.length, numClasses);
            for (int c = 0; c < upTo; c++) agg[c] += v[c] / vs;
            wSum += 1.0;
        }
        if (!(wSum > 0.0)) return new double[numClasses];
        double sum = 0;
        for (int i = 0; i < numClasses; i++) { agg[i] /= wSum; sum += agg[i]; }
        if (sum > 0.0) for (int i = 0; i < numClasses; i++) agg[i] /= sum;
        return agg;
    }

    @Override
    public void reset() {
        super.reset();
        instanceCounter = 0;
        totalKept = totalSurgical = totalFull = totalNoReplacement = 0;
    }

    @Override
    public String name() {
        return "NativeDA-SRP(N=" + ensemble.length + ", m=" + params.subspace().size()
                + ", tau=" + options.tau() + ", alpha=" + options.correctionAlpha() + ")";
    }

    /** The k entries with the lowest score; ties go to the lower index. */
    private static boolean[] lowestScored(double[] score, int k) {
        boolean[] sel = new boolean[score.length];
        for (int picked = 0; picked < k; picked++) {
            int best = -1;
            for (int i = 0; i < score.length; i++) {
                if (sel[i]) continue;
                if (best < 0 || score[i] < score[best]) best = i;
            }
            if (best < 0) break;
            sel[best] = true;
        }
        return sel;
    }

    private static void sortIndicesByScoreDesc(int[] idx, double[] scores) {
        for (int i = 1; i < idx.length; i++) {
            int cur = idx[i];
            double cs = scoreAt(scores, cur);
            int j = i - 1;
            while (j >= 0 && scoreAt(scores, idx[j]) < cs) { idx[j + 1] = idx[j]; j--; }
            idx[j + 1] = cur;
        }
    }

    private static void sortPositionsByCurrentScoreAsc(int[] positions, int[] currentSub, double[] scores) {
        for (int i = 1; i < positions.length; i++) {
            int curPos = positions[i];
            double cs = scoreAt(scores, currentSub[curPos]);
            int j = i - 1;
            while (j >= 0 && scoreAt(scores, currentSub[positions[j]]) > cs) { positions[j + 1] = positions[j]; j--; }
            positions[j + 1] = curPos;
        }
    }

    private static int countDifferences(int[] a, int[] b) {
        int d = 0;
        for (int i = 0; i < a.length; i++) if (a[i] != b[i]) d++;
        return d;
    }

    private static boolean isAllFinite(double[] v) {
        for (double x : v) if (!Double.isFinite(x)) return false;
        return true;
    }

    private static boolean hasAnyPositive(double[] v) {
        for (double x : v) if (x > 0.0 && Double.isFinite(x)) return true;
        return false;
    }
}
