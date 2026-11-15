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
import java.util.Set;
import java.util.function.Supplier;

/**
 * MOA classifier fed with the selector's current feature subset (hard filter) or with all
 * features. A change of the subset width always rebuilds the model; other changes only if
 * {@code resetOnSelectionChange}.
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
        cachedSelection = selector.getCurrentSelection().clone();
        model = modelFactory.get();
        reducedHeader = useHardFilter
                ? FilteredHeaderBuilder.build(space, cachedSelection, headerSuffix)
                : space.getHeader();
        model.setModelContext(reducedHeader);
    }

    /**
     * Follows the selector's latest selection. With the same width and no reset, the model keeps
     * its learned state and its attribute positions now carry the newly selected features.
     */
    private void syncSelection() {
        int[] curr = selector.getCurrentSelection();
        if (Arrays.equals(curr, cachedSelection)) return;
        boolean widthChanged = curr.length != cachedSelection.length;
        cachedSelection = curr.clone();
        if (!useHardFilter) return;
        reducedHeader = FilteredHeaderBuilder.build(space, cachedSelection, headerSuffix);
        if (resetOnSelectionChange || widthChanged) model = modelFactory.get();
        model.setModelContext(reducedHeader);
    }

    private Instance toModelInstance(Instance full) {
        return useHardFilter
                ? FilteredHeaderBuilder.filteredInstance(full, space, cachedSelection, reducedHeader)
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
