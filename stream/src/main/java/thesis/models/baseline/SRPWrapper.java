package thesis.models.baseline;

import com.yahoo.labs.samoa.instances.InstancesHeader;
import lombok.Getter;
import moa.classifiers.meta.StreamingRandomPatches;
import thesis.selection.FeatureSelector;

/** MOA Streaming Random Patches on the selector's subset, or on all features without a hard filter. */
public class SRPWrapper extends FilteredModelWrapper {

    @Getter private final int ensembleSize;
    @Getter private final double lambda;
    @Getter private final int seed;

    public SRPWrapper(FeatureSelector selector, InstancesHeader fullHeader) {
        this(selector, fullHeader, 10, 6.0, false, true, 1);
    }

    public SRPWrapper(FeatureSelector selector, InstancesHeader fullHeader,
                      int ensembleSize, double lambda, boolean resetOnSelectionChange) {
        this(selector, fullHeader, ensembleSize, lambda, resetOnSelectionChange, true, 1);
    }

    public SRPWrapper(FeatureSelector selector, InstancesHeader fullHeader,
                      int ensembleSize, double lambda,
                      boolean resetOnSelectionChange, boolean useHardFilter) {
        this(selector, fullHeader, ensembleSize, lambda, resetOnSelectionChange, useHardFilter, 1);
    }

    public SRPWrapper(FeatureSelector selector, InstancesHeader fullHeader,
                      int ensembleSize, double lambda,
                      boolean resetOnSelectionChange, boolean useHardFilter, int seed) {
        super(selector, fullHeader, resetOnSelectionChange, useHardFilter, "_srp",
                () -> newSRP(ensembleSize, lambda, seed));
        this.ensembleSize = ensembleSize;
        this.lambda = lambda;
        this.seed = seed;
    }

    /** SRP with Poisson(lambda) bagging ('a') and the Random Patches training method ('t'). */
    private static StreamingRandomPatches newSRP(int ensembleSize, double lambda, int seed) {
        if (ensembleSize < 1) throw new IllegalArgumentException("ensembleSize must be >= 1");
        if (lambda <= 0.0) throw new IllegalArgumentException("lambda must be > 0");
        StreamingRandomPatches s = new StreamingRandomPatches();
        s.ensembleSizeOption.setValue(ensembleSize);
        setCli(s, 'a', String.valueOf(lambda));
        s.trainingMethodOption.setChosenLabel(RANDOM_PATCHES);
        if (!RANDOM_PATCHES.equals(s.trainingMethodOption.getChosenLabel()))
            throw new IllegalStateException("SRP training method '" + RANDOM_PATCHES + "' not available");
        s.setRandomSeed(seed);
        s.prepareForUse();
        return s;
    }

    private static final String RANDOM_PATCHES = "Random Patches";

    private static void setCli(StreamingRandomPatches s, char optChar, String value) {
        try {
            s.getOptions().getOption(optChar).setValueViaCLIString(value);
        } catch (Exception e) {
            throw new IllegalStateException("SRP option '" + optChar + "' = " + value + " not available", e);
        }
    }

    @Override
    public String name() {
        return "SRP(size=" + ensembleSize + ", lambda=" + lambda + ", hardFilter=" + isUseHardFilter()
                + ", seed=" + seed + ") + " + getSelector().name();
    }
}
