package thesis.models.baseline;

import com.yahoo.labs.samoa.instances.Instance;
import lombok.Getter;
import thesis.models.ModelWrapper;
import thesis.selection.FeatureSelector;

import java.util.Arrays;
import java.util.Set;

/** Predicts the label of the row `lag` positions earlier (lag 1 = previous row); predict is called once per row. */
public class NoChangeWrapper implements ModelWrapper {

    @Getter private final FeatureSelector selector;
    private final int numClasses;
    private final int[] history;   // trained labels by row index modulo lag
    private long predicted;        // rows predicted so far
    private long trained;          // rows trained so far
    private int lastLabel = -1;

    public NoChangeWrapper(FeatureSelector selector, int numClasses) { this(selector, numClasses, 1); }

    public NoChangeWrapper(FeatureSelector selector, int numClasses, int lag) {
        if (selector == null) throw new IllegalArgumentException("selector must not be null");
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        if (lag < 1) throw new IllegalArgumentException("lag must be >= 1");
        this.selector = selector;
        this.numClasses = numClasses;
        this.history = new int[lag];
    }

    /** Label of row (predicted - lag) if already trained, otherwise the latest trained label (-1 if none). */
    private int reference() {
        long row = predicted - history.length;
        if (row >= 0 && row < trained && row >= trained - history.length) return history[(int) (row % history.length)];
        return lastLabel;
    }

    @Override
    public double[] predictProba(Instance full) {
        double[] p = new double[numClasses];
        int ref = reference();
        if (ref < 0) {
            Arrays.fill(p, 1.0 / numClasses);
        } else {
            p[ref] = 1.0;
        }
        return p;
    }

    @Override
    public int predict(Instance full) {
        int ref = reference();
        predicted++;
        return ref < 0 ? 0 : ref;
    }

    @Override
    public void train(Instance full, int classLabel) {
        if (classLabel >= 0 && classLabel < numClasses) {
            history[(int) (trained % history.length)] = classLabel;
            lastLabel = classLabel;
        }
        trained++;
    }

    @Override
    public void train(Instance full, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        train(full, classLabel);
    }

    @Override
    public int[] getCurrentSelection() { return selector.getSelectedFeatures(); }

    @Override
    public void reset() { lastLabel = -1; predicted = 0; trained = 0; }

    /** Object header, the two row counters, the last label and the lag-long label history. */
    @Override
    public long modelByteSize() { return 16L + 16L + 4L + 4L * history.length; }

    @Override
    public String name() { return "NoChange"; }
}