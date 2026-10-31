package thesis.experiments.factory;

import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.streams.ArffFileStream;
import moa.streams.InstanceStream;
import thesis.detection.TwoLevelDriftDetector;
import thesis.discretization.PiDDiscretizer;
import thesis.experiments.config.ExperimentConfig.DatasetSpec;
import thesis.experiments.config.ExperimentConfig.VariantSpec;
import thesis.models.ModelWrapper;
import thesis.models.baseline.ARFWrapper;
import thesis.models.baseline.HoeffdingTreeWrapper;
import thesis.models.baseline.MajorityClassWrapper;
import thesis.models.baseline.NoChangeWrapper;
import thesis.models.baseline.SRPWrapper;
import thesis.models.driftaware.DAARFWrapper;
import thesis.models.driftaware.DriftAwareParams;
import thesis.models.driftaware.FeatureImportance;
import thesis.models.driftaware.NativeDriftAwareSRP;
import thesis.selection.AdaptiveCount;
import thesis.selection.AlarmTriggeredSelector;
import thesis.selection.DriftAwareSelector;
import thesis.selection.FeatureSelector;
import thesis.selection.NoFeatureSelection;
import thesis.selection.PeriodicSelector;
import thesis.selection.StaticFeatureSelector;
import thesis.selection.ranking.InformationGainRanker;
import thesis.stream.SyntheticStreamFactory;

import java.util.Locale;

/** Builds streams, selectors, detectors and models from the experiment config. */
public final class ComponentFactory {

    private ComponentFactory() {}

    public static InstanceStream buildStream(DatasetSpec ds, int seed) {
        if ("arff".equalsIgnoreCase(ds.type)) {
            ArffFileStream s = new ArffFileStream(ds.path, -1);
            s.prepareForUse();
            return s;
        }
        String g = ds.generator == null ? ds.name : ds.generator;
        InstanceStream base;
        switch (g.toUpperCase(Locale.ROOT)) {
            case "SEA":
                base = ds.numDrifts > 0
                        ? SyntheticStreamFactory.createMultiDriftSEA(seed, ds.n, ds.numDrifts)
                        : SyntheticStreamFactory.createSEA(seed, ds.n);
                break;
            case "STAGGER":
                base = ds.numDrifts > 0
                        ? SyntheticStreamFactory.createMultiDriftSTAGGER(seed, ds.n, ds.numDrifts)
                        : SyntheticStreamFactory.createSTAGGER(seed, ds.n);
                break;
            case "HYPERPLANE":
                base = SyntheticStreamFactory.createHyperplane(seed, ds.sigma, ds.n);
                break;
            case "RANDOMRBF":
                base = SyntheticStreamFactory.createRandomRBF(seed, ds.speed, ds.n);
                break;
            case "CUSTOMFEATUREDRIFT":
            case "FEATUREDRIFT":
                base = SyntheticStreamFactory.createCustomFeatureDrift(seed, ds.driftFeatures, ds.sigma, ds.n);
                break;
            case "LED":
            case "LEDDRIFT":
                base = SyntheticStreamFactory.createLEDDrift(seed, ds.driftFeatures, ds.n);
                break;
            default: throw new IllegalArgumentException("Unknown generator: " + g);
        }
        return ds.noiseFeatures > 0
                ? SyntheticStreamFactory.addNoiseFeatures(base, ds.noiseFeatures, seed)
                : base;
    }

    public static FeatureSelector buildSelector(VariantSpec v, int d, int numClasses) {
        int k = StaticFeatureSelector.defaultK(d);
        AdaptiveCount count = v.adaptiveCount ? new AdaptiveCount(v.countFdrQ, v.countMinSamples, v.countKMin) : null;
        PiDDiscretizer pid = newPid(d, numClasses, v.pidB2);
        FeatureSelector.RankerFactory ig = InformationGainRanker::new;
        int wPostDrift = Math.max(50, v.wPostDrift);
        int period = Math.max(100, v.periodicInterval);
        switch (v.selector.toUpperCase(Locale.ROOT)) {
            case "NONE":
            case "NO_FS":
            case "ALL":
                return new NoFeatureSelection(d);
            case "S1":
                return count != null
                        ? new StaticFeatureSelector(d, numClasses, pid, ig, count)
                        : new StaticFeatureSelector(d, numClasses, k, pid, ig);
            case "S2":
                return count != null
                        ? new AlarmTriggeredSelector(d, numClasses, wPostDrift, pid, ig,
                                AlarmTriggeredSelector.DEFAULT_DRIFT_DECAY, AlarmTriggeredSelector.DEFAULT_TIE_EPSILON, count)
                        : new AlarmTriggeredSelector(d, numClasses, k, wPostDrift, pid, ig);
            case "S3":
                return count != null
                        ? new PeriodicSelector(d, numClasses, period, 100, pid, ig, PeriodicSelector.DEFAULT_TIE_EPSILON, count)
                        : new PeriodicSelector(d, numClasses, k, period, 100, pid, ig);
            case "S4":
                return count != null
                        ? new DriftAwareSelector(d, numClasses, period, 100, wPostDrift, pid, ig,
                                DriftAwareSelector.DEFAULT_TIE_EPSILON, DriftAwareSelector.DEFAULT_DRIFT_DECAY, count)
                        : new DriftAwareSelector(d, numClasses, k, period, 100, wPostDrift, pid, ig);
            default: throw new IllegalArgumentException("Unknown selector: " + v.selector);
        }
    }

    public static PiDDiscretizer newPid(int d, int numClasses, int b2) {
        return new PiDDiscretizer(d, numClasses, 64, b2, 500, 1000);
    }

    public static TwoLevelDriftDetector buildDetector(VariantSpec v, int numFeatures) {
        TwoLevelDriftDetector.Config c = new TwoLevelDriftDetector.Config(numFeatures);
        c.level1Delta = v.detectorDelta;
        c.kswinAlpha = v.kswinAlpha;
        c.kswinWindowSize = Math.max(10, v.kswinWindow);
        switch (v.detector.toUpperCase(Locale.ROOT)) {
            case "ADWIN":  c.level1Type = TwoLevelDriftDetector.Level1Type.ADWIN;  break;
            case "HDDM_A": c.level1Type = TwoLevelDriftDetector.Level1Type.HDDM_A; break;
            case "HDDM_W": c.level1Type = TwoLevelDriftDetector.Level1Type.HDDM_W; break;
            case "KSWIN":
                c.level1Type = TwoLevelDriftDetector.Level1Type.ADWIN;
                c.level1Delta = Math.min(c.level1Delta, 1e-4);
                break;
            default: throw new IllegalArgumentException("Unknown detector: " + v.detector);
        }
        return new TwoLevelDriftDetector(c);
    }

    public static ModelWrapper buildModel(VariantSpec v, FeatureSelector selector,
                                   InstancesHeader header, int numClasses,
                                   int seed, FeatureImportance importance) {
        String key = v.model.toUpperCase(Locale.ROOT).replace('_', '-');
        boolean noExternalFeatureSelection = isNoFeatureSelection(v.selector);
        switch (key) {
            case "HT":            return new HoeffdingTreeWrapper(selector, header,
                                          200, 0.01, false, seed);
            case "ARF":           return new ARFWrapper(selector, header,
                                          v.ensembleSize, v.lambda, false, !noExternalFeatureSelection,
                                          seed);
            case "SRP":           return new SRPWrapper(selector, header,
                                          v.ensembleSize, v.lambda, false, !noExternalFeatureSelection,
                                          seed);
            case "MAJORITY":
            case "MAJORITYCLASS": return new MajorityClassWrapper(selector, numClasses);
            case "NOCHANGE":      return new NoChangeWrapper(selector, numClasses);
            case "DA-SRP-A":      return newDASRP(v, selector, header, seed, null, false);
            case "DA-SRP-AB":     return newDASRP(v, selector, header, seed, importance, false);
            case "DA-SRP-ABC":    return newDASRP(v, selector, header, seed, importance, true);
            case "DA-ARF-A":      return newDAARF(v, selector, header, numClasses, seed, null);
            case "DA-ARF":        return newDAARF(v, selector, header, numClasses, seed, importance);
            default: throw new IllegalArgumentException("Unknown model: " + v.model);
        }
    }

    private static boolean isNoFeatureSelection(String selector) {
        String key = selector == null ? "" : selector.toUpperCase(Locale.ROOT).replace('-', '_');
        return "NONE".equals(key) || "NO_FS".equals(key) || "ALL".equals(key);
    }

    private static ModelWrapper newDASRP(VariantSpec v, FeatureSelector selector,
                                         InstancesHeader header, int seed,
                                         FeatureImportance importance, boolean useTopK) {
        int origDim = header.numAttributes() - 1;
        DriftAwareParams p = new DriftAwareParams(v.ensembleSize, v.lambda, 1000, v.topKFraction,
                v.unstableImportanceQuantile, v.surgicalReplacementTolerance,
                new DriftAwareParams.SubspaceParams(NativeDriftAwareSRP.defaultSubspaceSize(origDim),
                        v.importancePower, v.samplingBeta),
                new DriftAwareParams.TreeParams(50, 0.01, true, 1e-4, 1e-5));
        NativeDriftAwareSRP.Options o = new NativeDriftAwareSRP.Options(v.tau,
                useTopK ? v.correctionAlpha : 0.0, v.maxBlendAlpha, v.unlocalizedFallbackFraction);
        return new NativeDriftAwareSRP(selector, header, header.numClasses(), p, o, seed, importance);
    }

    private static DAARFWrapper newDAARF(VariantSpec v, FeatureSelector selector,
                                         InstancesHeader header, int numClasses,
                                         int seed, FeatureImportance importance) {
        int origDim = header.numAttributes() - 1;
        int sub;
        if (v.daArfSubspaceSize > 0) {
            sub = v.daArfSubspaceSize;
        } else if (v.daArfSubspaceFraction > 0.0) {
            sub = Math.max(2, (int) Math.ceil(v.daArfSubspaceFraction * origDim));
        } else {
            sub = Math.max(2, (int) Math.ceil(Math.sqrt(origDim)));
        }
        sub = Math.min(sub, origDim);
        DriftAwareParams p = new DriftAwareParams(v.ensembleSize, v.lambda, 1000, v.topKFraction,
                v.unstableImportanceQuantile, v.surgicalReplacementTolerance,
                new DriftAwareParams.SubspaceParams(sub, v.importancePower, v.samplingBeta),
                new DriftAwareParams.TreeParams(v.daArfTreeGracePeriod, v.daArfTreeSplitConfidence,
                        v.daArfUseBackground, v.daArfWarningDelta, v.daArfDriftDelta));
        DAARFWrapper.ExternalActionMode mode = "SURGICAL".equalsIgnoreCase(v.daArfExternalMode)
                ? DAARFWrapper.ExternalActionMode.SURGICAL
                : DAARFWrapper.ExternalActionMode.RESET;
        return new DAARFWrapper(selector, header, numClasses, p, mode, seed, importance);
    }
}
