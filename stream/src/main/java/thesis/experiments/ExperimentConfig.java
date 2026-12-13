package thesis.experiments;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;

import thesis.detection.TwoLevelDriftDetector;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** E1-E5 experiment matrix, bound from snake_case JSON; unknown keys are rejected. */
public final class ExperimentConfig {

    public String outputDir = "results";
    /** Warm-up rows (rounded down to a multiple of label_batch); not evaluated. */
    public int warmup = 1500;
    /** Rows in the sliding windows of accuracy and kappa. */
    public int windowSize = 1000;
    /** Rows between memory samples for RAM-Hours (the smallest step; see ramSamplesPerRun). */
    public int ramSampleEvery = 1000;
    /**
     * At most about this many memory samples per run: the step is max(ram_sample_every,
     * ceil(rows / ram_samples_per_run)), so long streams are not dominated by sizeof walks.
     * 0 keeps the fixed step.
     */
    public int ramSamplesPerRun = 500;
    public int numThreads = 12;
    /** Row cap for synthetic datasets without max_instances. */
    public long defaultMaxInstances = Long.MAX_VALUE;
    public boolean skipMissingArff = true;
    /** ARFF datasets without max_instances are read to the end. */
    public boolean realDatasetsReadAll = true;
    /** Run seeds; every block run is repeated once per seed (default 1..5). */
    public List<Integer> seeds = new ArrayList<>();
    public List<Block> blocks = new ArrayList<>();

    /** One experiment block: every dataset is run with every variant and seed. */
    public static final class Block {
        public String id;
        public String description = "";
        public String outputFile;
        public List<DatasetSpec> datasets = new ArrayList<>();
        public List<VariantSpec> variants = new ArrayList<>();
    }

    /** A dataset: an ARFF file or a synthetic generator with its settings. */
    public static final class DatasetSpec {
        public String name;
        /** "arff" or "synthetic". */
        public String type = "synthetic";
        /** Generator name; defaults to the dataset name. */
        public String generator;
        public String path;
        /** Rows generated (synthetic only). */
        public int n = 100_000;
        /** Irrelevant uniform features appended to the stream (synthetic only). */
        public int noiseFeatures = 0;
        /** SEA/STAGGER/LED: number of equally spaced drifts (0 = the fixed or stationary stream). */
        public int numDrifts = 0;
        // SEA/STAGGER/LED with num_drifts > 0: width of each drift in instances (1 = abrupt, larger = gradual).
        public int driftWidth = 1;
        /** Hyperplane: drift magnitude per row. */
        public double sigma = 0.01;
        /** RandomRBF: centroid speed per row. */
        public double speed = 0.001;
        /** Drifting features (CustomFeatureDrift) or swapped LED segments. */
        public int driftFeatures = 5;
        /** Row cap for this dataset; -1 = use the config default. */
        public long maxInstances = -1;
        // Rows per time step whose labels are revealed together after all of them are predicted (1 = test-then-train per row).
        public int labelBatch = 1;
        // Rows back to the same entity's previous label, used by NoChange and temporal kappa (1 = previous row).
        public int persistenceLag = 1;

        public boolean isArff() { return "arff".equalsIgnoreCase(type); }
    }

    /** A method under test: model, selector, detector and their hyper-parameters. */
    public static final class VariantSpec {
        public String name;
        /** HT, ARF, SRP, MAJORITY, NOCHANGE, DA-SRP-A/AB/ABC or DA-ARF-0/A/AB/ABC (0 = pools, no reaction). */
        public String model;
        /** NONE, S1, S2, S3 or S4. */
        public String selector = "S1";
        /** Level 1 detector: ADWIN, HDDM_A, HDDM_W or DDM. */
        public String detector = "ADWIN";
        /** PiD Layer 2 bins per feature. */
        public int pidB2 = 8;

        // selectors S2-S4
        public int periodicInterval = 1000;
        public int wPostDrift = 1000;
        /** S4: factor applied to all its Layer 1 counts every periodic_interval rows. */
        public double s4Decay = 0.9;
        /** S4: an accepted alarm zeroes the counts of the drifting features (false = control). */
        public boolean s4ResetDrifting = true;

        // feature count of S1-S4 (G-test + BH-FDR)
        public double countFdrQ = 0.10;
        public int countMinSamples = 200;
        public int countKMin = 1;

        // drift detector
        public double detectorDelta = 0.002;
        /** Rows in the Level 2 windows before and after a Level 1 alarm. */
        public int kswinWindow = 200;
        /** Level 2: Benjamini-Hochberg false discovery rate across the per-feature KS tests. */
        public double bhQ = 0.10;

        // ensembles
        public int ensembleSize = 10;
        public double lambda = 6.0;

        // DA-SRP / DA-ARF
        public double tau = 0.5;
        // FeatureImportance = w1 * IG + w2 * KS stability; w1 + w2 must be 1.
        public double w1 = 0.7;
        public double w2 = 0.3;
        public double importancePower = 2.0;
        public double samplingBeta = 0.7;
        @JsonProperty("topk_fraction") public double topKFraction = 0.5;
        public double correctionAlpha = 0.15;
        public double unlocalizedFallbackFraction = 0.20;
        public double unstableImportanceQuantile = 0.50;
        public double surgicalReplacementTolerance = 0.95;

        // DA-ARF only
        @JsonProperty("daarf_subspace_fraction") public double daArfSubspaceFraction = 0.5;
        @JsonProperty("daarf_use_background") public boolean daArfUseBackground = true;
        @JsonProperty("daarf_warning_delta") public double daArfWarningDelta = 0.01;   // MOA ARF default
        @JsonProperty("daarf_drift_delta") public double daArfDriftDelta = 0.001;    // MOA ARF default
        @JsonProperty("daarf_tree_grace_period") public int daArfTreeGracePeriod = 50;
        @JsonProperty("daarf_tree_split_confidence") public double daArfTreeSplitConfidence = 0.01;
    }

    /** Reads and validates a config; invalid settings fail here, before any run starts. */
    public static ExperimentConfig load(Path path) throws IOException {
        ExperimentConfig c = mapper().readValue(path.toFile(), ExperimentConfig.class);
        c.validate();
        return c;
    }

    /** Jackson mapper with snake_case names; unknown keys are an error, so typos cannot pass silently. */
    public static ObjectMapper mapper() {
        return new ObjectMapper()
                .setPropertyNamingStrategy(PropertyNamingStrategies.SNAKE_CASE)
                .enable(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES);
    }

    private void validate() {
        if (seeds.isEmpty()) seeds.addAll(List.of(1, 2, 3, 4, 5));
        if (seeds.size() < 5) {
            System.err.printf("[Unified][WARN] only %d seed(s) configured; thesis spec requires 5.%n",
                    seeds.size());
        }
        if (numThreads < 1 || numThreads > 64)
            throw new IllegalArgumentException("num_threads must be in [1,64]");
        if (blocks.isEmpty()) throw new IllegalArgumentException("blocks empty");
        // Names identify runs in the outputs, so a duplicate would merge or overwrite results.
        Set<String> blockIds = new HashSet<>();
        for (Block b : blocks) {
            require(b.id, "id");
            if (!blockIds.add(b.id)) throw new IllegalArgumentException("duplicate block id: " + b.id);
            if (b.datasets.isEmpty()) throw new IllegalArgumentException("block " + b.id + ": datasets empty");
            if (b.variants.isEmpty()) throw new IllegalArgumentException("block " + b.id + ": variants empty");
            Set<String> names = new HashSet<>();
            for (DatasetSpec d : b.datasets) {
                require(d.name, "name");
                if (!names.add(d.name))
                    throw new IllegalArgumentException("block " + b.id + ": duplicate dataset name " + d.name);
                validateDriftOptions(d);
            }
            names.clear();
            for (VariantSpec v : b.variants) {
                require(v.name, "name");
                require(v.model, "model");
                if (!names.add(v.name))
                    throw new IllegalArgumentException("block " + b.id + ": duplicate variant name " + v.name);
                if (!(v.daArfSubspaceFraction > 0.0 && v.daArfSubspaceFraction <= 1.0))
                    throw new IllegalArgumentException("variant " + v.name
                            + ": daarf_subspace_fraction must be in (0,1]");
                if (!(v.w1 >= 0.0 && v.w2 >= 0.0 && Math.abs(v.w1 + v.w2 - 1.0) < 1e-9))
                    throw new IllegalArgumentException("variant " + v.name
                            + ": w1 and w2 must be non-negative and sum to 1");
                if (v.wPostDrift < 50)
                    throw new IllegalArgumentException("variant " + v.name + ": w_post_drift must be >= 50");
                if (!(v.s4Decay > 0.0 && v.s4Decay <= 1.0))
                    throw new IllegalArgumentException("variant " + v.name + ": s4_decay must be in (0,1]");
                if (v.periodicInterval < 100)
                    throw new IllegalArgumentException("variant " + v.name + ": periodic_interval must be >= 100");
                // commons-math's KS test breaks ties by random jitter for n*m < 10000, which gives
                // wrong p-values on discrete features (10 vs 10 tied rows: 0.17 vs exact 0.79).
                if (v.kswinWindow < 100)
                    throw new IllegalArgumentException("variant " + v.name + ": kswin_window must be >= 100");
                if (!(v.bhQ > 0.0 && v.bhQ < 1.0))
                    throw new IllegalArgumentException("variant " + v.name + ": bh_q must be in (0,1)");
                if (!(v.countFdrQ > 0.0 && v.countFdrQ < 1.0))
                    throw new IllegalArgumentException("variant " + v.name + ": count_fdr_q must be in (0,1)");
                if (v.countMinSamples < 1)
                    throw new IllegalArgumentException("variant " + v.name + ": count_min_samples must be >= 1");
                if (v.countKMin < 1)
                    throw new IllegalArgumentException("variant " + v.name + ": count_kmin must be >= 1");
                validateDetector(v);
            }
        }
    }

    /**
     * Unknown detectors and impossible deltas fail here rather than as FAIL rows mid-run.
     * DDM uses MOA's default levels, so a detector_delta other than the default would be ignored.
     */
    private static void validateDetector(VariantSpec v) {
        String d = v.detector == null ? "" : v.detector.toUpperCase(java.util.Locale.ROOT);
        if (!Set.of("ADWIN", "HDDM_A", "HDDM_W", "DDM").contains(d))
            throw new IllegalArgumentException("variant " + v.name + ": unknown detector " + v.detector
                    + " (ADWIN, HDDM_A, HDDM_W, DDM)");
        if (!(v.detectorDelta > 0.0 && v.detectorDelta < 1.0))
            throw new IllegalArgumentException("variant " + v.name + ": detector_delta must be in (0,1)");
        if (d.startsWith("HDDM") && v.detectorDelta > TwoLevelDriftDetector.HDDM_WARNING_CONFIDENCE)
            throw new IllegalArgumentException("variant " + v.name + ": detector_delta for HDDM must be <= "
                    + TwoLevelDriftDetector.HDDM_WARNING_CONFIDENCE + " (the warning confidence)");
        if (d.equals("DDM") && v.detectorDelta != new VariantSpec().detectorDelta)
            throw new IllegalArgumentException("variant " + v.name + ": detector_delta has no effect with DDM");
    }

    /** num_drifts / drift_width only exist for SEA, STAGGER, LED and FeatureDrift; elsewhere they would be ignored. */
    private static void validateDriftOptions(DatasetSpec d) {
        String only = ": num_drifts / drift_width apply only to SEA/STAGGER/LED/FeatureDrift";
        if (d.isArff()) {
            if (d.numDrifts != 0 || d.driftWidth != 1) throw new IllegalArgumentException(d.name + only);
            return;
        }
        String g = (d.generator == null ? d.name : d.generator).toUpperCase(java.util.Locale.ROOT);
        boolean chained = g.equals("SEA") || g.equals("STAGGER") || g.equals("LED") || g.equals("LEDDRIFT")
                || g.equals("FEATUREDRIFT") || g.equals("CUSTOMFEATUREDRIFT");
        if (!chained && (d.numDrifts != 0 || d.driftWidth != 1)) throw new IllegalArgumentException(d.name + only);
        if (d.numDrifts < 0) throw new IllegalArgumentException(d.name + ": num_drifts must be >= 0");
        if (d.driftWidth < 1) throw new IllegalArgumentException(d.name + ": drift_width must be >= 1");
        if (d.driftWidth > 1 && d.numDrifts == 0)
            throw new IllegalArgumentException(d.name + ": drift_width needs num_drifts > 0");
    }

    private static void require(String value, String key) {
        if (value == null || value.isEmpty())
            throw new IllegalArgumentException("missing required field: " + key);
    }
}
