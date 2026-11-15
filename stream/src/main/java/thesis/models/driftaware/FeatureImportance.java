package thesis.models.driftaware;

import lombok.Getter;

import java.util.Arrays;
import java.util.Set;

/**
 * Feature importance = w1 * normalised IG + w2 * normalised KS stability, summing to 1.
 * Starts uniform; the runner updates it at each global alarm. DA-*-AB/ABC use it for sampling
 * and voting; for other models it is only logged.
 */
public class FeatureImportance {

    @Getter private final int numFeatures;
    private final double w1;
    private final double w2;
    private final double epsilon;

    private double[] miScores;
    private double[] importance;
    @Getter private long degenerateUniformFallbacks;

    public FeatureImportance(int numFeatures) { this(numFeatures, 0.7, 0.3, 1e-6); }

    public FeatureImportance(int numFeatures, double w1, double w2, double epsilon) {
        if (numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        if (w1 < 0.0 || w2 < 0.0) throw new IllegalArgumentException("weights must be non-negative");
        if (w1 + w2 == 0.0) throw new IllegalArgumentException("at least one of w1, w2 must be > 0");
        if (epsilon <= 0.0) throw new IllegalArgumentException("epsilon must be > 0");
        this.numFeatures = numFeatures;
        this.w1 = w1;
        this.w2 = w2;
        this.epsilon = epsilon;
        this.miScores = new double[numFeatures];
        this.importance = new double[numFeatures];
        Arrays.fill(this.importance, 1.0 / numFeatures);
    }

    /**
     * Recomputes the importance.
     *
     * @param miScores     per-feature IG (any non-negative scale; max-normalised here)
     * @param ksStatistics per-feature drift strength in [0, 1] (the runner passes 1 - KS p-value of
     *                     the last alarm, and zeros at warm-up); stability = 1 / (value + epsilon)
     */
    public void update(double[] miScores, double[] ksStatistics) {
        if (miScores == null || miScores.length != numFeatures)
            throw new IllegalArgumentException("miScores length");
        if (ksStatistics == null || ksStatistics.length != numFeatures)
            throw new IllegalArgumentException("ksStatistics length");
        for (int i = 0; i < numFeatures; i++) {
            if (!Double.isFinite(miScores[i])) throw new IllegalArgumentException("miScores[" + i + "] not finite");
            if (!Double.isFinite(ksStatistics[i])) throw new IllegalArgumentException("ksStatistics[" + i + "] not finite");
        }
        double[] mi = maxNormalize(miScores);
        double[] stab = new double[numFeatures];
        for (int i = 0; i < numFeatures; i++) {
            double ks = Math.max(0.0, ksStatistics[i]);
            stab[i] = 1.0 / (ks + epsilon);
        }
        stab = maxNormalize(stab);

        double sumImp = 0.0;
        double[] imp = new double[numFeatures];
        for (int i = 0; i < numFeatures; i++) {
            imp[i] = w1 * mi[i] + w2 * stab[i];
            if (imp[i] < 0.0) imp[i] = 0.0;
            sumImp += imp[i];
        }
        if (sumImp <= 0.0 || !Double.isFinite(sumImp)) {
            Arrays.fill(imp, 1.0 / numFeatures);
            degenerateUniformFallbacks++;
        } else {
            for (int i = 0; i < numFeatures; i++) imp[i] /= sumImp;
        }
        this.miScores = miScores.clone();
        this.importance = imp;
    }

    /** Multiplies the importance of the given features by {@code factor} and renormalises. */
    public void boost(Set<Integer> features, double factor) {
        if (features == null || features.isEmpty()) return;
        if (!(factor > 0.0) || !Double.isFinite(factor))
            throw new IllegalArgumentException("factor must be > 0");
        double sum = 0.0;
        for (int i = 0; i < numFeatures; i++) {
            if (features.contains(i)) importance[i] *= factor;
            sum += importance[i];
        }
        if (sum <= 0.0 || !Double.isFinite(sum)) {
            Arrays.fill(importance, 1.0 / numFeatures);
            degenerateUniformFallbacks++;
            return;
        }
        for (int i = 0; i < numFeatures; i++) importance[i] /= sum;
    }

    public double[] getImportance() { return importance.clone(); }
    public double[] getMIScores()   { return miScores.clone(); }

    /** Divides by the maximum (negatives become 0); all zeros if the maximum is not positive. */
    private static double[] maxNormalize(double[] x) {
        double max = 0.0;
        for (double v : x) if (v > max) max = v;
        double[] out = new double[x.length];
        if (max <= 0.0) return out;
        for (int i = 0; i < x.length; i++) out[i] = Math.max(0.0, x[i]) / max;
        return out;
    }
}
