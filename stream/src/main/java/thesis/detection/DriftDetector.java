package thesis.detection;

/**
 * A univariate change detector fed one value per row. In the Level 1 role the value is the
 * 0/1 prediction error of the model.
 */
public interface DriftDetector {

    /** Feeds one value; non-finite values are ignored. */
    void update(double value);

    /** True if the last {@link #update} signalled a change. */
    boolean isChangeDetected();

    /** True if the detector is in its warning zone; detectors without one return false. */
    default boolean isWarningDetected() { return false; }

    /** The detector's current estimate of the mean of the input (e.g. the error rate). */
    double getEstimation();

    /** Forgets all statistics, as if newly built with the same parameters. */
    void reset();

    /** Values fed since construction, or -1 if the detector does not count them. */
    default long getInputCount()  { return -1L; }

    /** Current window length in values, or -1 for detectors without a window. */
    default long getWindowLength() { return -1L; }

    /** Name with parameters, for logs and output files. */
    default String name() { return getClass().getSimpleName(); }
}