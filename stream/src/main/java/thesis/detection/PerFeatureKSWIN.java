package thesis.detection;

import lombok.Getter;
import org.apache.commons.math3.stat.inference.KolmogorovSmirnovTest;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;

/**
 * Level 2 of the detector: after a Level 1 alarm, a two-sample KS test per feature between the
 * window before the alarm and the window after it, with Benjamini-Hochberg (BH) control of the
 * false discovery rate at {@code fdrQ} across the features. One decision per alarm, so there is
 * no repeated testing on a sliding window.
 */
public class PerFeatureKSWIN {

    @Getter private final int numFeatures;
    @Getter private final double fdrQ;
    private final double[] lastPValues;
    private final double[] lastStatistics;
    private final Integer[] orderBuf;   // feature indices, reused for sorting by p-value

    public PerFeatureKSWIN(int numFeatures, double fdrQ) {
        if (numFeatures < 1) {
            throw new IllegalArgumentException("numFeatures must be >= 1");
        }
        if (!(fdrQ > 0.0 && fdrQ < 1.0)) {
            throw new IllegalArgumentException("fdrQ must be in (0,1), got " + fdrQ);
        }
        this.numFeatures = numFeatures;
        this.fdrQ = fdrQ;
        this.lastPValues = new double[numFeatures];
        this.lastStatistics = new double[numFeatures];
        this.orderBuf = new Integer[numFeatures];
        Arrays.fill(lastPValues, 1.0);
        for (int i = 0; i < numFeatures; i++) orderBuf[i] = i;
    }

    /** A copy of the p-values of the last test (1.0 before any test). */
    public double[] getLastPValues() {
        return Arrays.copyOf(lastPValues, lastPValues.length);
    }

    /** A copy of the KS statistics D in [0, 1] of the last test (0 before any test). */
    public double[] getLastStatistics() {
        return Arrays.copyOf(lastStatistics, lastStatistics.length);
    }

    /**
     * Compares two fixed windows, indexed {@code [feature][row]}, feature by feature and returns
     * the features rejected by BH at fdrQ, in order of increasing p-value. A feature with
     * fewer than 2 values in either window gets p = 1 and D = 0. Returns an empty set if a window
     * is null.
     */
    public Set<Integer> testWindows(double[][] reference, double[][] current) {
        if (reference == null || current == null) return Collections.emptySet();
        if (reference.length != numFeatures || current.length != numFeatures) {
            throw new IllegalArgumentException("window arrays must have numFeatures rows");
        }
        KolmogorovSmirnovTest ks = new KolmogorovSmirnovTest();
        for (int i = 0; i < numFeatures; i++) {
            if (reference[i].length < 2 || current[i].length < 2) {
                lastPValues[i] = 1.0;
                lastStatistics[i] = 0.0;
            } else {
                lastPValues[i] = ks.kolmogorovSmirnovTest(reference[i], current[i]);
                lastStatistics[i] = ks.kolmogorovSmirnovStatistic(reference[i], current[i]);
            }
            orderBuf[i] = i;
        }
        Arrays.sort(orderBuf, (a, b) -> Double.compare(lastPValues[a], lastPValues[b]));

        // BH step-up: the largest rank whose p-value is at most (rank / d) * q; all lower ranks are rejected.
        int cutoff = -1;
        for (int rank = 1; rank <= numFeatures; rank++) {
            int idx = orderBuf[rank - 1];
            double threshold = (rank / (double) numFeatures) * fdrQ;
            if (lastPValues[idx] <= threshold) cutoff = rank;
        }
        Set<Integer> flagged = new LinkedHashSet<>();
        if (cutoff > 0) {
            for (int rank = 1; rank <= cutoff; rank++) flagged.add(orderBuf[rank - 1]);
        }
        return flagged;
    }
}
