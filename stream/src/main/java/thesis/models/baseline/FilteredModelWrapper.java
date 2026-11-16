package thesis.models.baseline;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import lombok.Getter;
import moa.classifiers.Classifier;
import thesis.models.FeatureSpace;
import thesis.models.FilteredHeaderBuilder;
import thesis.models.ModelSize;
import thesis.models.ModelWrapper;
import thesis.selection.FeatureSelector;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import java.util.function.Supplier;

/**
 * MOA classifier fed with the selector's current feature subset (hard filter) or with all
 * features. A change of the subset width always rebuilds the model (MOA models cannot gain or
 * lose attributes). A swap at the same width keeps the model unless {@code resetOnSelectionChange}:
 * the features that stay keep their attribute positions and each new feature takes the position
 * of a removed one, so only the swapped positions change meaning for the existing learners.
 */
public abstract class FilteredModelWrapper implements ModelWrapper {

    @Getter private final FeatureSelector selector;
    private final FeatureSpace space;
    @Getter private final boolean resetOnSelectionChange;
    @Getter private final boolean useHardFilter;
    private final String headerSuffix;
    private final Supplier<Classifier> modelFactory;

    private Classifier model;
    private InstancesHeader reducedHeader;
    /** The selected features in the order of the model's attributes (position i = feature positions[i]). */
    private int[] positions;
    /** The same features, sorted (the selector's view). */
    private int[] cachedSelection;

    protected FilteredModelWrapper(FeatureSelector selector, InstancesHeader fullHeader,
                                   boolean resetOnSelectionChange, boolean useHardFilter,
                                   String headerSuffix, Supplier<Classifier> modelFactory) {
        if (selector == null) throw new IllegalArgumentException("selector must not be null");
        if (fullHeader == null) throw new IllegalArgumentException("fullHeader must not be null");
        if (!selector.isInitialized())
            throw new IllegalArgumentException("selector must be initialized before wrapping");
        this.selector = selector;
        this.space = new FeatureSpace(fullHeader);
        this.resetOnSelectionChange = resetOnSelectionChange;
        this.useHardFilter = useHardFilter;
        this.headerSuffix = headerSuffix;
        this.modelFactory = modelFactory;
        rebuild();
    }

    private void rebuild() {
        cachedSelection = selector.getSelectedFeatures();
        positions = cachedSelection.clone();
        model = modelFactory.get();
        reducedHeader = useHardFilter
                ? FilteredHeaderBuilder.build(space, positions, headerSuffix)
                : space.getHeader();
        model.setModelContext(reducedHeader);
    }

    /**
     * Follows the selector's latest selection: a width change (or any change with
     * resetOnSelectionChange) rebuilds the model; a same-width swap keeps it, with the features
     * that stay at their positions (see the class comment).
     */
    private void syncSelection() {
        int[] curr = selector.getSelectedFeatures();
        if (Arrays.equals(curr, cachedSelection)) return;
        if (!useHardFilter) {
            cachedSelection = curr;
            positions = curr.clone();
            return;
        }
        if (resetOnSelectionChange || curr.length != cachedSelection.length) {
            rebuild();
            return;
        }
        positions = keepPositions(positions, curr);
        cachedSelection = curr;
        reducedHeader = FilteredHeaderBuilder.build(space, positions, headerSuffix);
        model.setModelContext(reducedHeader);
    }

    /**
     * New attribute order for a same-width swap: each feature of {@code old} that is still in
     * {@code curr} stays at its position; the vacated positions, in ascending order, take the
     * new features in ascending order.
     */
    static int[] keepPositions(int[] old, int[] curr) {
        Set<Integer> currSet = new HashSet<>();
        for (int f : curr) currSet.add(f);
        Set<Integer> oldSet = new HashSet<>();
        for (int f : old) oldSet.add(f);
        int[] out = old.clone();
        int next = 0;   // index into curr, scanning for features new to the selection
        for (int i = 0; i < out.length; i++) {
            if (currSet.contains(out[i])) continue;
            while (oldSet.contains(curr[next])) next++;
            out[i] = curr[next++];
        }
        return out;
    }

    private Instance toModelInstance(Instance full) {
        return useHardFilter
                ? FilteredHeaderBuilder.filteredInstance(full, space, positions, reducedHeader)
                : full;
    }

    @Override
    public double[] predictProba(Instance full) {
        syncSelection();
        return model.getVotesForInstance(toModelInstance(full));
    }

    @Override
    public void train(Instance full, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        syncSelection();
        Instance toModel = toModelInstance(full);
        toModel.setClassValue(classLabel);
        model.trainOnInstance(toModel);
    }

    public InstancesHeader getReducedHeader() {
        syncSelection();
        return reducedHeader;
    }

    @Override public int[] getCurrentSelection() { return cachedSelection.clone(); }
    @Override public void reset() { rebuild(); }
    @Override public long modelByteSize() { return ModelSize.of(model); }
}
