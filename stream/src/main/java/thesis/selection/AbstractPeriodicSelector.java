package thesis.selection;

import lombok.Getter;
import thesis.discretization.PiDDiscretizer;

import java.util.Arrays;

/**
 * Common part of S3 and S4: the discretiser keeps learning from every row, and every
 * {@code periodN} rows the selection is replaced by the current significance set.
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

    /** Replaces the selection with the current significance set; the trigger is kept if it changed. */
    protected void reselectSignificant(String trigger) {
        int[] newSel = significantFeatures();
        if (!Arrays.equals(selection, newSel)) lastSelectionTrigger = trigger;
        selection = newSel;
    }
}
