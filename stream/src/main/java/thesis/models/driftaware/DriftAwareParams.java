package thesis.models.driftaware;

/**
 * Hyper-parameters shared by DA-SRP and DA-ARF.
 *
 * @param lambda                       Poisson rate of online bagging
 * @param accWindow                    rows in each learner's recent-accuracy window
 * @param topKFraction                 share of learners in the top-K vote (Component C)
 * @param unstableImportanceQuantile   drifting features at or below this importance quantile
 *                                     count as unstable and are acted on
 * @param surgicalReplacementTolerance a replacement must score at least this share of the
 *                                     feature it replaces
 */
public record DriftAwareParams(int ensembleSize, double lambda, int accWindow, double topKFraction,
                               double unstableImportanceQuantile, double surgicalReplacementTolerance,
                               SubspaceParams subspace, TreeParams tree) {

    /**
     * Per-learner feature subspace: size and importance-weighted sampling (Component B).
     * Sampling weights are importance^importancePower, blended with uniform:
     * beta * weighted + (1 - beta) * uniform.
     */
    public record SubspaceParams(int size, double importancePower, double samplingBeta) {
        public SubspaceParams {
            if (size < 1) throw new IllegalArgumentException("subspace size must be >= 1");
            if (!(importancePower > 0.0) || !Double.isFinite(importancePower))
                throw new IllegalArgumentException("importancePower must be > 0");
            if (!(samplingBeta >= 0.0 && samplingBeta <= 1.0))
                throw new IllegalArgumentException("samplingBeta must be in [0,1]");
        }
    }

    /** Base Hoeffding tree and its per-learner ADWIN warning/drift channel. */
    public record TreeParams(int gracePeriod, double splitConfidence, boolean useBackgroundLearner,
                             double warningDelta, double driftDelta) {
        public TreeParams {
            if (gracePeriod < 1) throw new IllegalArgumentException("gracePeriod must be >= 1");
            if (!(splitConfidence > 0.0 && splitConfidence < 1.0))
                throw new IllegalArgumentException("splitConfidence must be in (0,1)");
            if (!(warningDelta > 0.0 && warningDelta < 1.0))
                throw new IllegalArgumentException("warningDelta must be in (0,1)");
            if (!(driftDelta > 0.0 && driftDelta < 1.0))
                throw new IllegalArgumentException("driftDelta must be in (0,1)");
        }
    }

    public DriftAwareParams {
        if (ensembleSize < 1) throw new IllegalArgumentException("ensembleSize must be >= 1");
        if (lambda <= 0.0) throw new IllegalArgumentException("lambda must be > 0");
        if (accWindow < 1) throw new IllegalArgumentException("accWindow must be >= 1");
        if (!(topKFraction > 0.0 && topKFraction <= 1.0))
            throw new IllegalArgumentException("topKFraction must be in (0,1]");
        if (!(unstableImportanceQuantile >= 0.0 && unstableImportanceQuantile <= 1.0))
            throw new IllegalArgumentException("unstableImportanceQuantile must be in [0,1]");
        if (!(surgicalReplacementTolerance >= 0.0 && surgicalReplacementTolerance <= 1.0))
            throw new IllegalArgumentException("surgicalReplacementTolerance must be in [0,1]");
        if (subspace == null || tree == null) throw new IllegalArgumentException("subspace/tree params required");
    }
}
