package thesis.detection;

import moa.classifiers.core.driftdetection.AbstractChangeDetector;
import moa.classifiers.core.driftdetection.HDDM_A_Test;
import moa.classifiers.core.driftdetection.HDDM_W_Test;

/**
 * MOA's HDDM (Frías-Blanco et al., 2015): variant A compares moving averages, variant W
 * uses an exponentially weighted average with factor lambda. Both run the one-sided test
 * (rises of the mean only); MOA's default is two-sided for A and one-sided for W.
 * <p>
 * MOA's HDDM_W_Test keeps its counters in static fields, so HDDM_W detectors must not run
 * concurrently; the runner serialises those runs.
 */
public class HDDMChangeDetector implements DriftDetector {

    public enum Variant { A, W }

    private final Variant variant;
    private final double alphaD;
    private final double alphaW;
    private final double lambda;

    private AbstractChangeDetector detector;

    /** HDDM_A with drift confidence alphaD and warning confidence alphaW. */
    public static HDDMChangeDetector ofA(double alphaD, double alphaW) {
        return new HDDMChangeDetector(Variant.A, alphaD, alphaW, Double.NaN);
    }

    /** HDDM_W with drift confidence alphaD, warning confidence alphaW and weight lambda. */
    public static HDDMChangeDetector ofW(double alphaD, double alphaW, double lambda) {
        return new HDDMChangeDetector(Variant.W, alphaD, alphaW, lambda);
    }

    /** lambda is used only by variant W; pass NaN for variant A. */
    public HDDMChangeDetector(Variant variant, double alphaD, double alphaW, double lambda) {
        if (variant == null) {
            throw new IllegalArgumentException("variant must not be null");
        }
        if (!(alphaD > 0.0 && alphaD < 1.0)) {
            throw new IllegalArgumentException("alphaD must be in (0,1), got " + alphaD);
        }
        if (!(alphaW > 0.0 && alphaW < 1.0)) {
            throw new IllegalArgumentException("alphaW must be in (0,1), got " + alphaW);
        }
        if (alphaW < alphaD) {
            throw new IllegalArgumentException(
                    "alphaW must be >= alphaD (warning fires earlier than drift)");
        }
        if (variant == Variant.W && !(lambda > 0.0 && lambda < 1.0)) {
            throw new IllegalArgumentException("lambda must be in (0,1) for HDDM_W, got " + lambda);
        }
        this.variant = variant;
        this.alphaD = alphaD;
        this.alphaW = alphaW;
        this.lambda = lambda;
        this.detector = build();
    }

    private static final int ONE_SIDED = 0;   // index of "One-sided" in MOA's typeOfTest option

    private AbstractChangeDetector build() {
        if (variant == Variant.A) {
            HDDM_A_Test d = new HDDM_A_Test();
            d.driftConfidenceOption.setValue(alphaD);
            d.warningConfidenceOption.setValue(alphaW);
            d.oneSidedTestOption.setChosenIndex(ONE_SIDED);
            d.prepareForUse();
            return d;
        } else {
            HDDM_W_Test d = new HDDM_W_Test();
            d.driftConfidenceOption.setValue(alphaD);
            d.warningConfidenceOption.setValue(alphaW);
            d.lambdaOption.setValue(lambda);
            d.oneSidedTestOption.setChosenIndex(ONE_SIDED);
            d.prepareForUse();
            return d;
        }
    }

    @Override
    public void update(double value) {
        if (!Double.isFinite(value)) return;
        detector.input(value);
    }

    @Override public boolean isChangeDetected() { return detector.getChange(); }

    /** Rebuilds the MOA detector. */
    @Override
    public void reset() {
        this.detector = build();
    }
}
