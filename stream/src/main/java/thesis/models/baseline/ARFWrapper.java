package thesis.models.baseline;

import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.classifiers.meta.AdaptiveRandomForest;
import thesis.selection.FeatureSelector;

/** MOA Adaptive Random Forest on the selector's subset, or on all features without a hard filter. */
public class ARFWrapper extends FilteredModelWrapper {

    public ARFWrapper(FeatureSelector selector, InstancesHeader fullHeader,
                      int ensembleSize, double lambda, boolean useHardFilter, int seed) {
        super(selector, fullHeader, useHardFilter, "_arf",
                () -> newARF(ensembleSize, lambda, seed));
    }

    /** ARF with Poisson(lambda) bagging (option 'a'); other options are MOA defaults. */
    private static AdaptiveRandomForest newARF(int ensembleSize, double lambda, int seed) {
        if (ensembleSize < 1) throw new IllegalArgumentException("ensembleSize must be >= 1");
        if (lambda <= 0.0) throw new IllegalArgumentException("lambda must be > 0");
        AdaptiveRandomForest a = new AdaptiveRandomForest();
        a.ensembleSizeOption.setValue(ensembleSize);
        try {
            a.getOptions().getOption('a').setValueViaCLIString(String.valueOf(lambda));
        } catch (Exception e) {
            throw new IllegalStateException("ARF option 'a' (lambda) not available", e);
        }
        a.setRandomSeed(seed);
        a.prepareForUse();
        return a;
    }

}
