package thesis.models.baseline;

import com.github.javacliparser.Option;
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

    /** SRP with Poisson(lambda) bagging ('a') and random patches ('o': subspaces and bagging). */
    private static StreamingRandomPatches newSRP(int ensembleSize, double lambda, int seed) {
        if (ensembleSize < 1) throw new IllegalArgumentException("ensembleSize must be >= 1");
        if (lambda <= 0.0) throw new IllegalArgumentException("lambda must be > 0");
        StreamingRandomPatches s = new StreamingRandomPatches();
        s.ensembleSizeOption.setValue(ensembleSize);
        trySetCli(s, 'a', String.valueOf(lambda));
        trySetCli(s, 'o', "randompatches");
        s.setRandomSeed(seed);
        s.prepareForUse();
        return s;
    }

    private static void trySetCli(StreamingRandomPatches s, char optChar, String value) {
        try {
            Option opt = s.getOptions().getOption(optChar);
            if (opt != null) opt.setValueViaCLIString(value);
        } catch (Exception ignored) {
            // option not present in this MOA version
        }
    }

    @Override
    public String name() {
        return "SRP(size=" + ensembleSize + ", lambda=" + lambda + ", hardFilter=" + isUseHardFilter()
                + ", seed=" + seed + ") + " + getSelector().name();
    }
}
