package thesis.selection.ranking;

import java.util.Arrays;

/**
 * Information gain IG = H(Y) - H(Y | X), in bits, of each feature from its (bin, class) counts,
 * e.g. the counts the PiD discretiser keeps under its current bins. Used as component A of the
 * DA importance; the S1-S4 selection itself uses the G-test ({@link AdaptiveFeatureCount}).
 */
public class InformationGainRanker {

    /** Samples per feature before {@link #isReady} holds. */
    private static final int MIN_SAMPLES_READY = 50;
    private static final double LOG2 = Math.log(2.0);

    private final int numFeatures;
    private final int numBins;
    private final int numClasses;

    private final double[][][] joint;                  // [feature][bin][class]
    private final double[][] featureBinTotals;         // [feature][bin]
    private final double[] featureTotals;              // [feature]
    private final double[][] featureClassMarginals;    // [feature][class]

    public InformationGainRanker(int numFeatures, int numBins, int numClasses) {
        if (numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        if (numBins < 2) throw new IllegalArgumentException("numBins must be >= 2");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        this.numFeatures = numFeatures;
        this.numBins = numBins;
        this.numClasses = numClasses;
        this.joint = new double[numFeatures][numBins][numClasses];
        this.featureBinTotals = new double[numFeatures][numBins];
        this.featureTotals = new double[numFeatures];
        this.featureClassMarginals = new double[numFeatures][numClasses];
    }

    /** Replaces one feature's table with {@code binClassCounts[bin][class]}. */
    public void setFeatureCounts(int featureIdx, int[][] binClassCounts) {
        if (binClassCounts == null || binClassCounts.length != numBins)
            throw new IllegalArgumentException("expected " + numBins + " bins");
        for (int b = 0; b < numBins; b++) Arrays.fill(joint[featureIdx][b], 0.0);
        Arrays.fill(featureBinTotals[featureIdx], 0.0);
        featureTotals[featureIdx] = 0.0;
        Arrays.fill(featureClassMarginals[featureIdx], 0.0);
        for (int b = 0; b < numBins; b++) {
            if (binClassCounts[b].length != numClasses)
                throw new IllegalArgumentException("expected " + numClasses + " classes in bin " + b);
            for (int c = 0; c < numClasses; c++) {
                double v = binClassCounts[b][c];
                joint[featureIdx][b][c] = v;
                featureBinTotals[featureIdx][b] += v;
                featureClassMarginals[featureIdx][c] += v;
                featureTotals[featureIdx] += v;
            }
        }
    }

    /** True once every feature has at least 50 samples. */
    public boolean isReady() {
        for (int f = 0; f < numFeatures; f++) {
            if (featureTotals[f] < MIN_SAMPLES_READY) return false;
        }
        return true;
    }

    /** One IG score per feature, in bits; higher means more informative about the class. */
    public double[] getFeatureScores() {
        double[] scores = new double[numFeatures];
        for (int f = 0; f < numFeatures; f++) scores[f] = score(f);
        return scores;
    }

    /**
     * IG of one feature with the Miller-Madow bias correction: the plug-in estimate exceeds the
     * true IG by about (B - 1)(C - 1) / (2 n ln 2) bits (B occupied bins, C occupied classes), which
     * on short windows (e.g. 200 rows, 8 bins) is as large as a real signal. 0 without samples,
     * never negative.
     */
    private double score(int featureIdx) {
        double n = featureTotals[featureIdx];
        if (n <= 0.0) return 0.0;
        double[] cm = featureClassMarginals[featureIdx];

        double hY = 0.0;
        double invN = 1.0 / n;
        for (int c = 0; c < numClasses; c++) {
            double ck = cm[c];
            if (ck > 0.0) {
                double p = ck * invN;
                hY -= p * Math.log(p);
            }
        }

        // H(Y | X) = sum over bins b of P(b) * H(Y | b).
        double hYgivenX = 0.0;
        for (int b = 0; b < numBins; b++) {
            double nb = featureBinTotals[featureIdx][b];
            if (nb <= 0.0) continue;
            double pb = nb * invN;
            double invNb = 1.0 / nb;
            double hYb = 0.0;
            for (int c = 0; c < numClasses; c++) {
                double o = joint[featureIdx][b][c];
                if (o <= 0.0) continue;
                double pc = o * invNb;
                hYb -= pc * Math.log(pc);
            }
            hYgivenX += pb * hYb;
        }

        int occBins = 0, occClasses = 0;
        for (int b = 0; b < numBins; b++) if (featureBinTotals[featureIdx][b] > 0.0) occBins++;
        for (int c = 0; c < numClasses; c++) if (cm[c] > 0.0) occClasses++;
        double bias = (occBins - 1) * (double) (occClasses - 1) / (2.0 * n * LOG2);
        double ig = (hY - hYgivenX) / LOG2 - Math.max(0.0, bias);
        return ig > 0.0 ? ig : 0.0;
    }
}
