package thesis.selection;

import lombok.Getter;
import thesis.discretization.PiDDiscretizer;

import java.util.Arrays;

/**
 * Common part of S3 and S4: the discretiser keeps learning from every row, and every
 * {@code periodN} rows the selection is replaced. S3 tests the last periodN rows (the ring),
 * so its periodic test sees recent data only and always the same n; S4 tests its own slowly
 * forgetting counts (see {@link DriftAwareSelector}).
 */
public abstract class AbstractPeriodicSelector extends AbstractSignificanceSelector {

    @Getter protected final int periodN;
    /** The last periodN rows (warm-up included). */
    protected final RowWindow ring;
    /** Rows observed since initialisation. */
    protected long updates;

    protected AbstractPeriodicSelector(int numFeatures, int numClasses, int periodN,
                                       PiDDiscretizer discretizer, AdaptiveCount count) {
        super(numFeatures, numClasses, discretizer, count);
        if (periodN < 100) throw new IllegalArgumentException("periodN must be >= 100, got " + periodN);
        this.periodN = periodN;
        this.ring = new RowWindow(periodN);
    }

    /** Trains on the warm-up window, fills the ring and sets the initial selection. */
    protected void initializeSelection(double[][] window, int[] labels) {
        trainOnWarmup(window, labels, ring::push);
        selection = significantFeatures();
        updates = 0;
        initialized = true;
    }

    /** Updates the discretiser and ring with one row; false if the discretiser is not ready. */
    protected boolean observe(double[] instance, int classLabel) {
        if (allFinite(instance)) discretizer.update(instance, classLabel);
        if (!discretizer.isReady()) return false;
        ring.push(instance, classLabel);
        updates++;
        return true;
    }

    /** True on every periodN-th observed row. */
    protected boolean periodicTick() {
        return updates % periodN == 0;
    }

    /** Periodic re-selection: the significance set of the rows in the ring. */
    protected void reselectPeriodic() {
        reselect(significantFeatures(windowPValues(ring)), "periodic");
    }

    /** Replaces the selection; the trigger is recorded if the selection changed. */
    protected void reselect(int[] newSel, String trigger) {
        if (!Arrays.equals(selection, newSel)) lastSelectionTrigger = trigger;
        selection = newSel;
    }
}
