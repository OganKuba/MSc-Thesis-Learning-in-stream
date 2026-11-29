package thesis.experiments;

import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.streams.ArffFileStream;
import moa.streams.InstanceStream;
import thesis.detection.TwoLevelDriftDetector;
import thesis.discretization.PiDDiscretizer;
import thesis.experiments.ExperimentConfig.DatasetSpec;
import thesis.experiments.ExperimentConfig.VariantSpec;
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
import thesis.stream.SyntheticStreamFactory;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** Builds streams, selectors, detectors and models from the experiment config. */
public final class ComponentFactory {

    private ComponentFactory() {}

    private static final Map<String, Long> ARFF_ROWS = new ConcurrentHashMap<>();

    /** Data rows of an ARFF file (non-empty, non-comment lines after @data); cached per path. */
    public static long arffRowCount(String path) {
        return ARFF_ROWS.computeIfAbsent(path, p -> {
            try (BufferedReader r = Files.newBufferedReader(Path.of(p))) {
                long rows = 0;
                boolean data = false;
                for (String line; (line = r.readLine()) != null; ) {
                    String t = line.strip();
                    if (t.isEmpty() || t.startsWith("%")) continue;
                    if (data) rows++;
                    else if (t.regionMatches(true, 0, "@data", 0, 5)) data = true;
                }
                return rows;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    }

    /**
     * The dataset's stream for one run seed, with noise features appended if configured.
     * The returned stream is already prepared for use; preparing it again would reopen the file.
     */
    public static InstanceStream buildStream(DatasetSpec ds, int seed) {
        if (ds.isArff()) {
            ArffFileStream s = new ArffFileStream(ds.path, -1);
            s.prepareForUse();
            return s;
        }
        String g = ds.generator == null ? ds.name : ds.generator;
        InstanceStream base = switch (g.toUpperCase(Locale.ROOT)) {
            case "SEA" -> ds.numDrifts > 0
                    ? SyntheticStreamFactory.createMultiDriftSEA(seed, ds.n, ds.numDrifts, ds.driftWidth)
                    : SyntheticStreamFactory.createSEA(seed, ds.n);
            case "STAGGER" -> ds.numDrifts > 0
                    ? SyntheticStreamFactory.createMultiDriftSTAGGER(seed, ds.n, ds.numDrifts, ds.driftWidth)
                    : SyntheticStreamFactory.createSTAGGER(seed, ds.n);
            case "HYPERPLANE" -> SyntheticStreamFactory.createHyperplane(seed, ds.sigma, ds.n);
            case "RANDOMRBF" -> SyntheticStreamFactory.createRandomRBF(seed, ds.speed, ds.n);
            case "CUSTOMFEATUREDRIFT", "FEATUREDRIFT" -> ds.numDrifts > 0
                    ? SyntheticStreamFactory.createMultiDriftFeatureDrift(seed, ds.n, ds.numDrifts, ds.driftWidth, ds.driftFeatures)
                    : SyntheticStreamFactory.createCustomFeatureDrift(seed, ds.driftFeatures, ds.sigma, ds.n);
            case "LED", "LEDDRIFT" -> ds.numDrifts > 0
                    ? SyntheticStreamFactory.createMultiDriftLED(seed, ds.n, ds.numDrifts, ds.driftWidth, ds.driftFeatures)
                    : SyntheticStreamFactory.createLEDDrift(seed, ds.driftFeatures, ds.n);
            default -> throw new IllegalArgumentException("Unknown generator: " + g);
        };
        return ds.noiseFeatures > 0
                ? SyntheticStreamFactory.addNoiseFeatures(base, ds.noiseFeatures, seed)
                : base;
    }

    /**
     * S1-S4 (G-test + BH feature count, see {@link AdaptiveCount}) or no selection. Each selector
     * gets its own PiD discretiser.
     */
    public static FeatureSelector buildSelector(VariantSpec v, int d, int numClasses) {
        AdaptiveCount count = new AdaptiveCount(v.countFdrQ, v.countMinSamples, v.countKMin);
        PiDDiscretizer pid = newPid(d, numClasses, v.pidB2);
        return switch (v.selector.toUpperCase(Locale.ROOT)) {
            case "NONE", "NO_FS", "ALL" -> new NoFeatureSelection(d);
            case "S1" -> new StaticFeatureSelector(d, numClasses, pid, count);
            case "S2" -> new AlarmTriggeredSelector(d, numClasses, v.wPostDrift, pid, count);
            case "S3" -> new PeriodicSelector(d, numClasses, v.periodicInterval, pid, count);
            case "S4" -> new DriftAwareSelector(d, numClasses, v.periodicInterval, v.wPostDrift,
                    v.s4Decay, v.s4ResetDrifting, pid, count);
            default -> throw new IllegalArgumentException("Unknown selector: " + v.selector);
        };
    }

    /** PiD with b1 = 64, warm-up 500 and Layer 2 recomputed every 1000 updates. */
    public static PiDDiscretizer newPid(int d, int numClasses, int b2) {
        return new PiDDiscretizer(d, numClasses, 64, b2, 500, 1000);
    }

    /**
     * Level 1 (global, error stream): ADWIN, HDDM_A, HDDM_W or DDM. Level 2 is the per-feature KS
     * test with BH in all cases.
     */
    public static TwoLevelDriftDetector buildDetector(VariantSpec v, int numFeatures) {
        TwoLevelDriftDetector.Config c = new TwoLevelDriftDetector.Config(numFeatures);
        c.level1Delta = v.detectorDelta;
        c.kswinWindowSize = v.kswinWindow;
        c.bhQ = v.bhQ;
        c.level1Type = switch (v.detector.toUpperCase(Locale.ROOT)) {
            case "ADWIN" -> TwoLevelDriftDetector.Level1Type.ADWIN;
            case "HDDM_A" -> TwoLevelDriftDetector.Level1Type.HDDM_A;
            case "HDDM_W" -> TwoLevelDriftDetector.Level1Type.HDDM_W;
            case "DDM" -> TwoLevelDriftDetector.Level1Type.DDM;
            default -> throw new IllegalArgumentException("Unknown detector: " + v.detector);
        };
        return new TwoLevelDriftDetector(c);
    }

    /**
     * The variant's model. Baselines use the selector as a hard filter (except with no
     * selection); DA models ignore it and use {@code importance} from AB on.
     */
    public static ModelWrapper buildModel(VariantSpec v, FeatureSelector selector,
                                          InstancesHeader header, int numClasses,
                                          int seed, FeatureImportance importance, int persistenceLag) {
        boolean hardFilter = !isNoFeatureSelection(v.selector);
        return switch (v.model.toUpperCase(Locale.ROOT).replace('_', '-')) {
            case "HT" -> new HoeffdingTreeWrapper(selector, header, 200, 0.01, seed);
            case "ARF" -> new ARFWrapper(selector, header, v.ensembleSize, v.lambda, hardFilter, seed);
            case "SRP" -> new SRPWrapper(selector, header, v.ensembleSize, v.lambda, hardFilter, seed);
            case "MAJORITY", "MAJORITYCLASS" -> new MajorityClassWrapper(selector, numClasses);
            case "NOCHANGE" -> new NoChangeWrapper(selector, numClasses, persistenceLag);
            case "DA-SRP-A" -> newDASRP(v, selector, header, seed, null, false);
            case "DA-SRP-AB" -> newDASRP(v, selector, header, seed, importance, false);
            case "DA-SRP-ABC" -> newDASRP(v, selector, header, seed, importance, true);
            // DA-ARF component C is the top-K vote: A and AB vote with every tree (K = N).
            // DA-ARF-0: control with the per-tree pools but no external reaction (isolates the pools).
            case "DA-ARF-0" -> newDAARF(v, selector, header, numClasses, seed, null, 1.0, false);
            case "DA-ARF-A" -> newDAARF(v, selector, header, numClasses, seed, null, 1.0, true);
            case "DA-ARF-AB" -> newDAARF(v, selector, header, numClasses, seed, importance, 1.0, true);
            case "DA-ARF-ABC" -> newDAARF(v, selector, header, numClasses, seed, importance, v.topKFraction, true);
            case "DA-ARF" -> newDAARF(v, selector, header, numClasses, seed, importance, v.topKFraction, true); // old name of DA-ARF-ABC
            default -> throw new IllegalArgumentException("Unknown model: " + v.model);
        };
    }

    private static boolean isNoFeatureSelection(String selector) {
        String key = selector == null ? "" : selector.toUpperCase(Locale.ROOT).replace('-', '_');
        return "NONE".equals(key) || "NO_FS".equals(key) || "ALL".equals(key);
    }

    /** DA-SRP: A = no importance, AB = importance-weighted sampling, ABC = plus top-K vote correction. */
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
                useTopK ? v.correctionAlpha : 0.0, v.unlocalizedFallbackFraction);
        return new NativeDriftAwareSRP(selector, header, header.numClasses(), p, o, seed, importance);
    }

    /** DA-ARF pool size: ceil(daarf_subspace_fraction * d), at least 2 and at most d. */
    private static DAARFWrapper newDAARF(VariantSpec v, FeatureSelector selector,
                                         InstancesHeader header, int numClasses,
                                         int seed, FeatureImportance importance, double topKFraction,
                                         boolean externalReaction) {
        int origDim = header.numAttributes() - 1;
        int sub = Math.min(origDim, Math.max(2, (int) Math.ceil(v.daArfSubspaceFraction * origDim)));
        DriftAwareParams p = new DriftAwareParams(v.ensembleSize, v.lambda, 1000, topKFraction,
                v.unstableImportanceQuantile, v.surgicalReplacementTolerance,
                new DriftAwareParams.SubspaceParams(sub, v.importancePower, v.samplingBeta),
                new DriftAwareParams.TreeParams(v.daArfTreeGracePeriod, v.daArfTreeSplitConfidence,
                        v.daArfUseBackground, v.daArfWarningDelta, v.daArfDriftDelta));
        return new DAARFWrapper(selector, header, numClasses, p, seed, importance, externalReaction);
    }
}
