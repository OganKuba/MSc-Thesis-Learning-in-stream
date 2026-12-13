package thesis.detection;

import moa.classifiers.core.driftdetection.ADWIN;

/**
 * MOA's ADWIN (Bifet and Gavaldà, 2007) as a {@link DriftDetector}. ADWIN cuts its window when
 * the mean changes in either direction; only cuts after which the mean is higher are reported.
 * Cuts on a falling mean still shrink the window, so the estimate stays current.
 */
public class ADWINChangeDetector implements DriftDetector {

    private final double delta;

    private ADWIN adwin;
    private boolean changeDetected;

    /** @param delta confidence of the cut test, in (0, 1); smaller means fewer, later alarms */
    public ADWINChangeDetector(double delta) {
        if (delta <= 0.0 || delta >= 1.0) {
            throw new IllegalArgumentException("delta must be in (0,1), got " + delta);
        }
        this.delta = delta;
        this.adwin = new ADWIN(delta);
        this.changeDetected = false;
    }

    @Override
    public void update(double value) {
        if (!Double.isFinite(value)) return;
        double before = adwin.getEstimation();
        boolean cut = adwin.setInput(value);
        this.changeDetected = cut && adwin.getEstimation() > before;
    }

    @Override
    public boolean isChangeDetected() {
        return changeDetected;
    }

    @Override
    public void reset() {
        this.adwin = new ADWIN(delta);
        this.changeDetected = false;
    }
}
