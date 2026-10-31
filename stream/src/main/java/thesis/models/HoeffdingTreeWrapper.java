package thesis.models;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import lombok.Getter;
import moa.classifiers.trees.HoeffdingTree;
import thesis.selection.FeatureSelector;

import java.util.Arrays;
import java.util.Set;

public class HoeffdingTreeWrapper implements ModelWrapper {

    public static final int DEFAULT_SEED = 1;

    @Getter private final FeatureSelector selector;
    private final FeatureSpace space;
    @Getter private final int gracePeriod;
    @Getter private final double splitConfidence;
    @Getter private final boolean resetOnSelectionChange;
    @Getter private final int seed;

    private HoeffdingTree tree;
    private InstancesHeader reducedHeader;
    private int[] cachedSelection;

    public HoeffdingTreeWrapper(FeatureSelector selector, InstancesHeader fullHeader) {
        this(selector, fullHeader, 200, 0.01, false, DEFAULT_SEED);
    }

    public HoeffdingTreeWrapper(FeatureSelector selector, InstancesHeader fullHeader,
                                int gracePeriod, double splitConfidence,
                                boolean resetOnSelectionChange) {
        this(selector, fullHeader, gracePeriod, splitConfidence, resetOnSelectionChange,
                DEFAULT_SEED);
    }

    public HoeffdingTreeWrapper(FeatureSelector selector, InstancesHeader fullHeader,
                                int gracePeriod, double splitConfidence,
                                boolean resetOnSelectionChange, int seed) {
        if (selector == null) throw new IllegalArgumentException("selector must not be null");
        if (fullHeader == null) throw new IllegalArgumentException("fullHeader must not be null");
        if (!selector.isInitialized()) {
            throw new IllegalArgumentException("selector must be initialized before wrapping");
        }
        if (gracePeriod < 1) throw new IllegalArgumentException("gracePeriod must be >= 1");
        if (!(splitConfidence > 0.0 && splitConfidence < 1.0)) {
            throw new IllegalArgumentException("splitConfidence must be in (0,1)");
        }
        this.selector = selector;
        this.space = new FeatureSpace(fullHeader);
        this.gracePeriod = gracePeriod;
        this.splitConfidence = splitConfidence;
        this.resetOnSelectionChange = resetOnSelectionChange;
        this.seed = seed;
        rebuild();
    }

    private HoeffdingTree newTree() {
        HoeffdingTree t = new HoeffdingTree();
        t.gracePeriodOption.setValue(gracePeriod);
        t.splitConfidenceOption.setValue(splitConfidence);
        t.setRandomSeed(seed);
        t.prepareForUse();
        return t;
    }

    private void rebuild() {
        cachedSelection = selector.getCurrentSelection().clone();
        reducedHeader = FilteredHeaderBuilder.build(space, cachedSelection, "_ht");
        tree = newTree();
        tree.setModelContext(reducedHeader);
    }

    private void syncSelection() {
        int[] curr = selector.getCurrentSelection();
        if (Arrays.equals(curr, cachedSelection)) return;
        boolean widthChanged = curr.length != cachedSelection.length;
        cachedSelection = curr.clone();
        reducedHeader = FilteredHeaderBuilder.build(space, cachedSelection, "_ht");
        // Adaptive feature count can change the number of active features, i.e. the model's input
        // arity. A width change is rebuilt from scratch even when resetOnSelectionChange=false,
        // because the tree's learned splits reference column positions of the old arity.
        if (resetOnSelectionChange || widthChanged) {
            tree = newTree();
        }
        tree.setModelContext(reducedHeader);
    }

    @Override
    public double[] predictProba(Instance full) {
        syncSelection();
        Instance reduced = FilteredHeaderBuilder.filteredInstance(
                full, space, cachedSelection, reducedHeader);
        return tree.getVotesForInstance(reduced);
    }

    @Override
    public int predict(Instance full) {
        double[] votes = predictProba(full);
        if (votes == null || votes.length == 0) return 0;
        int best = 0;
        for (int i = 1; i < votes.length; i++) if (votes[i] > votes[best]) best = i;
        return best;
    }

    @Override
    public void train(Instance full, int classLabel) {
        train(full, classLabel, false, Set.of());
    }

    @Override
    public void train(Instance full, int classLabel,
                      boolean driftAlarm, Set<Integer> driftingFeatures) {
        syncSelection();
        Instance reduced = FilteredHeaderBuilder.filteredInstance(
                full, space, cachedSelection, reducedHeader);
        reduced.setClassValue(classLabel);
        tree.trainOnInstance(reduced);
    }

    @Override
    public int[] getCurrentSelection() { return cachedSelection.clone(); }

    @Override
    public void reset() { rebuild(); }

    @Override
    public long modelByteSize() { return ModelSize.of(tree); }

    @Override
    public String name() {
        return "HoeffdingTree(gp=" + gracePeriod + ", sc=" + splitConfidence
                + ", seed=" + seed + ") + " + selector.name();
    }
}