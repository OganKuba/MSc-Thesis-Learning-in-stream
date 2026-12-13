package thesis.detection;

/**
 * A univariate change detector fed one value per row. In the Level 1 role the value is the
 * 0/1 prediction error of the model, and all implementations signal only a rise of its mean:
 * a falling error (e.g. the model recovering after a drift) is not a drift to react to.
 */
public interface DriftDetector {

    /** Feeds one value; non-finite values are ignored. */
    void update(double value);

    /** True if the last {@link #update} signalled a change. */
    boolean isChangeDetected();

    /** Forgets all statistics, as if newly built with the same parameters. */
    void reset();
}
