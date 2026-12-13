package thesis.detection;

import moa.classifiers.core.driftdetection.DDM;

/** MOA's DDM (Gama et al., 2004) on the 0/1 prediction-error stream, with MOA's default levels. */
public class DDMChangeDetector implements DriftDetector {

    private final int minInstances;
    private final double warningLevel;
    private final double driftLevel;

    private DDM detector;

    /** MOA defaults: at least 30 values, warning at 2 sigma, drift at 3 sigma. */
    public DDMChangeDetector() {
        this(30, 2.0, 3.0);
    }

    /**
     * @param minInstances values seen before any alarm is possible
     * @param warningLevel warning threshold in standard deviations above the minimum error
     * @param driftLevel   drift threshold in standard deviations; must exceed warningLevel
     */
    public DDMChangeDetector(int minInstances, double warningLevel, double driftLevel) {
        if (minInstances < 1) throw new IllegalArgumentException("minInstances must be >= 1");
        if (!(warningLevel > 0.0 && driftLevel > warningLevel))
            throw new IllegalArgumentException("need 0 < warningLevel < driftLevel");
        this.minInstances = minInstances;
        this.warningLevel = warningLevel;
        this.driftLevel = driftLevel;
        this.detector = build();
    }

    private DDM build() {
        DDM d = new DDM();
        d.minNumInstancesOption.setValue(minInstances);
        d.warningLevelOption.setValue(warningLevel);
        d.outcontrolLevelOption.setValue(driftLevel);
        d.prepareForUse();
        return d;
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
