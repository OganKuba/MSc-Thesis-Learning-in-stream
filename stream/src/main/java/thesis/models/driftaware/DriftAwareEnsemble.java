package thesis.models.driftaware;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import lombok.Getter;
import moa.classifiers.core.driftdetection.ADWIN;
import moa.classifiers.trees.ARFHoeffdingTree;
import thesis.models.FeatureSpace;
import thesis.models.FilteredHeaderBuilder;
import thesis.models.ModelSize;
import thesis.models.ModelWrapper;
import thesis.selection.FeatureSelector;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;

/**
 * Shared core of DA-SRP and DA-ARF: an explicit ensemble of ARF Hoeffding trees, each on its own
 * feature subspace, with online bagging and a per-learner ADWIN warning/drift channel (Component A,
 * internal). Subclasses add the external reaction to Level-2 drift alarms and the voting rule.
 * <p>
 * The selector's subset is not applied: each learner sees only its own subspace, and
 * {@link #getCurrentSelection} is the union of the subspaces. One RNG, seeded from the run seed,
 * drives bagging and subspace sampling, so the order of its draws fixes the run's results;
 * each base tree gets its own seed from a second RNG, also derived from the run seed.
 */
public abstract class DriftAwareEnsemble implements ModelWrapper {

    private final FeatureSelector selector;
    protected final FeatureSpace space;
    protected final int origDim;
    protected final int numClasses;
    protected final DriftAwareParams params;
    protected final Random rng;
    /** Seeds of the base trees; separate from rng, so the bagging and subspace draws keep their order. */
    private final Random treeSeeds;
    protected final FeatureImportance importance;
    private final String headerSuffix;

    protected Member[] ensemble;

    @Getter private long bkgPromotions;
    @Getter private long intrinsicFullResetCount;

    protected DriftAwareEnsemble(FeatureSelector selector, InstancesHeader fullHeader, int numClasses,
                                 DriftAwareParams params, long seed, FeatureImportance importance,
                                 String headerSuffix) {
        if (selector == null) throw new IllegalArgumentException("selector must not be null");
        if (fullHeader == null) throw new IllegalArgumentException("fullHeader must not be null");
        if (!selector.isInitialized())
            throw new IllegalArgumentException("selector must be initialized before wrapping");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        this.selector = selector;
        this.space = new FeatureSpace(fullHeader);
        this.origDim = space.numFeatures();
        if (params.subspace().size() > origDim) throw new IllegalArgumentException("subspaceSize > origDim");
        if (importance != null && importance.getNumFeatures() != origDim)
            throw new IllegalArgumentException("FeatureImportance dim mismatch");
        this.numClasses = numClasses;
        this.params = params;
        this.rng = new Random(seed);
        this.treeSeeds = new Random(~seed);
        this.importance = importance;
        this.headerSuffix = headerSuffix;
        buildEnsemble();
    }

    /** True if the ensemble reads the feature importance (components B/C). */
    public boolean usesImportance() {
        return importance != null;
    }

    /** True if the ensemble reacts to the detector's alarms (false for the DA-ARF-0 control). */
    public boolean usesDriftAlarm() { return true; }

    /** Per-node subspace size used inside a base tree whose input has {@code dim} features. */
    protected abstract int perNodeSubspaceSize(int dim);

    /** External reaction to a Level-1 alarm with the Level-2 drifting feature set. */
    protected abstract void onDriftAlarm(Set<Integer> drifting);

    /**
     * Per learner, as MOA ARF/SRP: the prediction before training goes to its accuracy window
     * (and vote weight); with Poisson(lambda) weight k > 0 it and its background learner are
     * trained (see {@link #backgroundWeight}), then its error AFTER
     * training feeds its ADWIN channel (MOA: correctlyClassifies after trainOnInstance; rows with
     * k = 0 do not reach the detectors). The external reaction runs after all learners have
     * trained on the row.
     */
    @Override
    public void train(Instance full, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        Set<Integer> drifting = (driftingFeatures == null) ? Set.of() : driftingFeatures;
        for (int i = 0; i < ensemble.length; i++) {
            Member m = ensemble[i];
            int k = poisson(params.lambda(), rng);
            m.updateWindow(m.predict(full, space) == classLabel);
            if (k > 0) {
                m.train(full, space, classLabel, k);
                if (m.background != null) m.background.train(full, space, classLabel, backgroundWeight(k));
                handleIntrinsicDrift(i, m.predict(full, space) == classLabel ? 0 : 1);
            }
        }
        if (driftAlarm) onDriftAlarm(drifting);
    }

    /**
     * As in MOA ARF/SRP: every warning starts a new background learner (replacing an older one)
     * and a fresh warning detector; drift promotes the background learner, or resets the learner
     * if there is none. Warning and drift count only a rise of the error, as MOA's
     * ADWINChangeDetector does.
     */
    private void handleIntrinsicDrift(int idx, int err) {
        Member m = ensemble[idx];
        if (m.warning != null && errorRose(m.warning, err)) {
            m.background = newMember(Set.of());
            m.warning = newWarningDetector();
        }
        if (!errorRose(m.drift, err)) return;
        if (m.background != null) {
            Member promoted = m.background;
            promoted.drift = new ADWIN(params.tree().driftDelta());
            promoted.warning = newWarningDetector();
            promoted.background = null;
            ensemble[idx] = promoted;
            bkgPromotions++;
        } else {
            ensemble[idx] = newMember(Set.of());
            intrinsicFullResetCount++;
        }
    }

    /**
     * Weight of a training row for the background learner when the main learner gets weight k:
     * k as in MOA SRP; DA-ARF overrides it with 1, as MOA ARF trains the background tree on the
     * original instance.
     */
    protected int backgroundWeight(int k) {
        return k;
    }

    /** Feeds one error to ADWIN; true if it cut its window and the estimated error went up. */
    private static boolean errorRose(ADWIN adwin, int err) {
        double before = adwin.getEstimation();
        return adwin.setInput(err) && adwin.getEstimation() > before;
    }

    protected void buildEnsemble() {
        ensemble = new Member[params.ensembleSize()];
        for (int i = 0; i < ensemble.length; i++) ensemble[i] = newMember(Set.of());
    }

    /** A fresh learner on a newly sampled subspace that avoids {@code avoid} where possible. */
    protected Member newMember(Set<Integer> avoid) {
        int[] sub = sampleSubspace(avoid);
        InstancesHeader reduced = reducedHeader(sub);
        return new Member(sub, reduced, newTree(sub.length, reduced), params.accWindow(),
                newWarningDetector(), new ADWIN(params.tree().driftDelta()));
    }

    /** Warning ADWIN, or null when background learners are disabled. */
    protected ADWIN newWarningDetector() {
        return params.tree().useBackgroundLearner() ? new ADWIN(params.tree().warningDelta()) : null;
    }

    protected InstancesHeader reducedHeader(int[] subspace) {
        return FilteredHeaderBuilder.build(space, subspace, headerSuffix);
    }

    protected ARFHoeffdingTree newTree(int dim, InstancesHeader header) {
        ARFHoeffdingTree t = new ARFHoeffdingTree();
        t.subspaceSizeOption.setValue(perNodeSubspaceSize(dim));
        t.gracePeriodOption.setValue(params.tree().gracePeriod());
        t.splitConfidenceOption.setValue(params.tree().splitConfidence());
        t.setRandomSeed(treeSeeds.nextInt());
        t.prepareForUse();
        t.setModelContext(header);
        return t;
    }

    /**
     * Samples a subspace of the full configured size, importance-weighted if available, else
     * uniform, avoiding {@code avoid}; if fewer features remain outside it, the missing ones are
     * drawn uniformly from {@code avoid}, so the size never shrinks.
     */
    protected int[] sampleSubspace(Set<Integer> avoid) {
        int size = params.subspace().size();
        if (importance != null) {
            double[] w = sharpenAndBlend(importance.getImportance(),
                    params.subspace().importancePower(), params.subspace().samplingBeta());
            return WeightedSubspaceSampler.sample(w, size, rng, avoid);   // ascending
        }
        return uniformSubspace(size, avoid);
    }

    /** {@code size} features drawn uniformly outside {@code avoid}, topped up from it if needed. */
    private int[] uniformSubspace(int size, Set<Integer> avoid) {
        int[] allowed = new int[origDim];
        int[] avoided = new int[origDim];
        int p = 0, q = 0;
        for (int i = 0; i < origDim; i++) {
            if (avoid.contains(i)) avoided[q++] = i; else allowed[p++] = i;
        }
        allowed = Arrays.copyOf(allowed, p);
        shuffle(allowed);
        int[] out = Arrays.copyOf(allowed, size);   // zero-padded when p < size
        if (p < size) {
            avoided = Arrays.copyOf(avoided, q);
            shuffle(avoided);
            System.arraycopy(avoided, 0, out, p, size - p);
        }
        Arrays.sort(out);
        return out;
    }

    protected void shuffle(int[] a) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int tmp = a[i]; a[i] = a[j]; a[j] = tmp;
        }
    }

    /**
     * Drifting features whose importance is at or below the configured quantile: the ones worth
     * acting on. Drifting but important features are left alone.
     */
    protected Set<Integer> lowImportanceDrifting(Set<Integer> drifting, double[] scores) {
        if (drifting == null || drifting.isEmpty()) return Set.of();
        double threshold = finiteQuantile(scores, params.unstableImportanceQuantile());
        if (!Double.isFinite(threshold)) return drifting;
        Set<Integer> out = new HashSet<>();
        for (int f : drifting) {
            if (f < 0 || f >= scores.length) continue;
            if (Double.isFinite(scores[f]) && scores[f] <= threshold) out.add(f);
        }
        return out;
    }

    /** True if the replacement scores at least surgicalReplacementTolerance times the current one. */
    protected boolean acceptableReplacement(double replacement, double current) {
        if (!Double.isFinite(replacement)) return false;
        if (!Double.isFinite(current)) return true;
        return replacement >= current * params.surgicalReplacementTolerance();
    }

    @Override
    public int[] getCurrentSelection() {
        HashSet<Integer> union = new HashSet<>();
        for (Member m : ensemble) for (int s : m.subspace) union.add(s);
        int[] out = new int[union.size()];
        int j = 0;
        for (int v : union) out[j++] = v;
        Arrays.sort(out);
        return out;
    }

    /**
     * All learners with their trees, background learners, ADWIN channels and accuracy windows,
     * as MOA's measureByteSize counts a whole ARF/SRP ensemble.
     */
    @Override
    public long modelByteSize() { return ModelSize.ofGraph(ensemble); }

    /** Sampling weights: base^power normalised, then beta * weights + (1 - beta) * uniform. */
    protected static double[] sharpenAndBlend(double[] base, double power, double beta) {
        int n = base.length;
        double[] out = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            double v = base[i];
            if (!Double.isFinite(v) || v < 0.0) v = 0.0;
            v = Math.max(1e-12, v);
            double p = Math.pow(v, power);
            if (!Double.isFinite(p) || p < 0.0) p = 0.0;
            out[i] = p;
            sum += p;
        }
        if (!Double.isFinite(sum) || sum <= 0.0) Arrays.fill(out, 1.0 / n);
        else for (int i = 0; i < n; i++) out[i] /= sum;
        if (beta < 1.0) {
            double u = 1.0 / n, s2 = 0.0;
            for (int i = 0; i < n; i++) { out[i] = beta * out[i] + (1.0 - beta) * u; s2 += out[i]; }
            if (Double.isFinite(s2) && s2 > 0.0) for (int i = 0; i < n; i++) out[i] /= s2;
            else Arrays.fill(out, 1.0 / n);
        }
        return out;
    }

    /** Lower empirical quantile of the finite values; NaN if there are none. */
    protected static double finiteQuantile(double[] values, double quantile) {
        int count = 0;
        for (double v : values) if (Double.isFinite(v)) count++;
        if (count == 0) return Double.NaN;
        double[] finite = new double[count];
        int j = 0;
        for (double v : values) if (Double.isFinite(v)) finite[j++] = v;
        Arrays.sort(finite);
        int idx = (int) Math.floor(quantile * (finite.length - 1));
        idx = Math.max(0, Math.min(idx, finite.length - 1));
        return finite[idx];
    }

    protected static double scoreAt(double[] s, int i) {
        if (i < 0 || i >= s.length) return Double.NEGATIVE_INFINITY;
        return Double.isFinite(s[i]) ? s[i] : Double.NEGATIVE_INFINITY;
    }

    /** Knuth's Poisson sampler (small lambda, online bagging). */
    protected static int poisson(double lambda, Random rng) {
        double l = Math.exp(-lambda);
        int k = 0;
        double p = 1.0;
        do { k++; p *= rng.nextDouble(); } while (p > l);
        return k - 1;
    }

    /** One base learner: tree on a fixed subspace, optional background tree, recent-accuracy window. */
    protected static final class Member {
        int[] subspace;
        InstancesHeader reducedHeader;
        ARFHoeffdingTree tree;
        Member background;
        ADWIN warning;
        ADWIN drift;
        private final java.util.BitSet hits;   // one bit per row of the accuracy window
        private final int accWindow;
        private int wIdx, wCount, wHits;
        private long seen, seenHits;   // since the learner was created

        Member(int[] subspace, InstancesHeader reduced, ARFHoeffdingTree tree,
               int accWindow, ADWIN warning, ADWIN drift) {
            this.subspace = subspace;
            this.reducedHeader = reduced;
            this.tree = tree;
            this.warning = warning;
            this.drift = drift;
            this.accWindow = accWindow;
            this.hits = new java.util.BitSet(accWindow);
        }

        /** Adds one prediction outcome to the sliding recent-accuracy window. */
        void updateWindow(boolean correct) {
            int v = correct ? 1 : 0;
            if (wCount == accWindow) { if (hits.get(wIdx)) wHits--; } else wCount++;
            hits.set(wIdx, correct);
            seen++;
            seenHits += v;
            wHits += v;
            wIdx = (wIdx + 1) % accWindow;
        }

        void resetWindow() {
            hits.clear();
            wIdx = wCount = wHits = 0;
            seen = seenHits = 0;
        }

        /**
         * Vote weight as in MOA ARF/SRP: accuracy (in percent) since the learner was created, or
         * 1 (an unscaled vote) while it is not positive. A promoted background learner starts at 0,
         * as MOA's background evaluator is never updated.
         */
        double voteWeight() {
            double acc = seen == 0 ? 0.0 : (double) seenHits / seen;
            return acc > 0.0 ? acc * 100.0 : 1.0;
        }

        double recentAccuracy() { return wCount == 0 ? 0.0 : (double) wHits / wCount; }

        int predict(Instance full, FeatureSpace space) {
            return ModelWrapper.argMax(votes(full, space));
        }

        double[] votes(Instance full, FeatureSpace space) {
            return tree.getVotesForInstance(project(full, space));
        }

        void train(Instance full, FeatureSpace space, int classLabel, int weight) {
            Instance proj = project(full, space);
            proj.setClassValue(classLabel);
            proj.setWeight(weight);
            tree.trainOnInstance(proj);
        }

        private Instance project(Instance full, FeatureSpace space) {
            return FilteredHeaderBuilder.filteredInstance(full, space, subspace, reducedHeader);
        }
    }
}
