package thesis.selection;

import lombok.Getter;

import java.util.Arrays;
import java.util.Set;

/** The no-selection baseline: every feature is always selected; input is only validated. */
public class NoFeatureSelection implements FeatureSelector {

    @Override
    public String lastSelectionTrigger() { return "none"; }


    @Getter private final int numFeatures;
    private final int k;
    private final int[] selection;
    @Getter private boolean initialized;

    public NoFeatureSelection(int numFeatures) {
        if (numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        this.numFeatures = numFeatures;
        this.k = numFeatures;
        this.selection = new int[numFeatures];
        for (int i = 0; i < numFeatures; i++) selection[i] = i;
        this.initialized = false;
    }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        if (initialized) {
            throw new IllegalStateException("selector already initialized");
        }
        if (initialWindow == null || labels == null) {
            throw new IllegalArgumentException("initialWindow and labels must not be null");
        }
        if (initialWindow.length != labels.length) {
            throw new IllegalArgumentException("initialWindow.length=" + initialWindow.length
                    + " != labels.length=" + labels.length);
        }
        for (int i = 0; i < initialWindow.length; i++) {
            if (initialWindow[i] == null || initialWindow[i].length != numFeatures) {
                throw new IllegalArgumentException(
                        "row " + i + " has wrong feature count, expected " + numFeatures);
            }
        }
        initialized = true;
    }

    @Override
    public void update(double[] instance, int classLabel,
                       boolean driftAlarm, Set<Integer> driftingFeatures) {
        ensureInitialized();
        if (instance == null || instance.length != numFeatures) {
            throw new IllegalArgumentException(
                    "expected " + numFeatures + " features, got "
                            + (instance == null ? "null" : instance.length));
        }
    }

    @Override
    public int[] getSelectedFeatures() {
        ensureInitialized();
        return Arrays.copyOf(selection, selection.length);
    }

    @Override
    public String name() {
        return "NoFeatureSelection(K=" + k + ")";
    }

    private void ensureInitialized() {
        if (!initialized) throw new IllegalStateException("selector not initialized");
    }
}
