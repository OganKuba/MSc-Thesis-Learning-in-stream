package thesis.experiments.config;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** E1-E5 experiment matrix, bound from snake_case JSON; unknown keys are rejected. */
public final class ExperimentConfig {

    public String outputDir = "results";
    public int warmup = 1500;
    public int windowSize = 1000;
    public int ramSampleEvery = 200;
    public int numThreads = 12;
    public long defaultMaxInstances = Long.MAX_VALUE;
    public boolean skipMissingArff = true;
    public boolean realDatasetsReadAll = true;
    public double statisticalAlpha = 0.05;
    public List<Integer> seeds = new ArrayList<>();
    public List<Block> blocks = new ArrayList<>();

    public static final class Block {
        public String id;
        public String description = "";
        public String outputFile;
        public List<DatasetSpec> datasets = new ArrayList<>();
        public List<VariantSpec> variants = new ArrayList<>();
    }

    public static final class DatasetSpec {
        public String name;
        public String type = "synthetic";
        public String generator;
        public String path;
        public int n = 100_000;
        public int noiseFeatures = 0;
        public int numDrifts = 0;
        // SEA/STAGGER/LED with num_drifts > 0: width of each drift in instances (1 = abrupt, larger = gradual).
        public int driftWidth = 1;
        public double sigma = 0.01;
        public double speed = 0.001;
        public int driftFeatures = 5;
        public long maxInstances = -1;
        // Rows per time step whose labels are revealed together after all of them are predicted (1 = test-then-train per row).
        public int labelBatch = 1;
        // Rows back to the same entity's previous label, used by NoChange and temporal kappa (1 = previous row).
        public int persistenceLag = 1;

        public boolean isArff() { return "arff".equalsIgnoreCase(type); }
    }

    public static final class VariantSpec {
        public String name;
        public String model;
        public String selector = "S1";
        public String detector = "ADWIN";
        public int pidB2 = 8;

        // selectors S2-S4
        public int periodicInterval = 1000;
        public int wPostDrift = 1000;

        // adaptive feature count (G-test + BH-FDR)
        public boolean adaptiveCount = false;
        public double countFdrQ = 0.10;
        public int countMinSamples = 200;
        public int countKMin = 1;

        // drift detector
        public double detectorDelta = 0.002;
        public double kswinAlpha = 0.005;
        public int kswinWindow = 200;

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
        public double maxBlendAlpha = 0.5;
        public double unlocalizedFallbackFraction = 0.20;
        public double unstableImportanceQuantile = 0.50;
        public double surgicalReplacementTolerance = 0.95;

        // DA-ARF only
        @JsonProperty("daarf_subspace_fraction") public double daArfSubspaceFraction = 0.5;
        @JsonProperty("daarf_use_background") public boolean daArfUseBackground = true;
        @JsonProperty("daarf_warning_delta") public double daArfWarningDelta = 1e-4;
        @JsonProperty("daarf_drift_delta") public double daArfDriftDelta = 1e-5;
        @JsonProperty("daarf_external_mode") public String daArfExternalMode = "RESET";
        @JsonProperty("daarf_tree_grace_period") public int daArfTreeGracePeriod = 50;
        @JsonProperty("daarf_tree_split_confidence") public double daArfTreeSplitConfidence = 0.01;
    }

    public static ExperimentConfig load(Path path) throws IOException {
        ExperimentConfig c = mapper().readValue(path.toFile(), ExperimentConfig.class);
        c.validate();
        return c;
    }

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
                if (v.periodicInterval < 100)
                    throw new IllegalArgumentException("variant " + v.name + ": periodic_interval must be >= 100");
                if (v.kswinWindow < 10)
                    throw new IllegalArgumentException("variant " + v.name + ": kswin_window must be >= 10");
            }
        }
    }

    /** num_drifts / drift_width only exist for SEA, STAGGER and LED; elsewhere they would be ignored. */
    private static void validateDriftOptions(DatasetSpec d) {
        if (d.isArff()) {
            if (d.numDrifts != 0 || d.driftWidth != 1)
                throw new IllegalArgumentException(d.name + ": num_drifts / drift_width apply only to SEA/STAGGER/LED");
            return;
        }
        String g = (d.generator == null ? d.name : d.generator).toUpperCase(java.util.Locale.ROOT);
        boolean chained = g.equals("SEA") || g.equals("STAGGER") || g.equals("LED") || g.equals("LEDDRIFT");
        if (!chained && (d.numDrifts != 0 || d.driftWidth != 1))
            throw new IllegalArgumentException(d.name + ": num_drifts / drift_width apply only to SEA/STAGGER/LED");
        if (d.numDrifts < 0) throw new IllegalArgumentException(d.name + ": num_drifts must be >= 0");
        if (d.driftWidth < 1) throw new IllegalArgumentException(d.name + ": drift_width must be >= 1");
        if (d.driftWidth > 1 && d.numDrifts == 0)
            throw new IllegalArgumentException(d.name + ": drift_width needs num_drifts > 0 (SEA/STAGGER/LED)");
    }

    private static void require(String value, String key) {
        if (value == null || value.isEmpty())
            throw new IllegalArgumentException("missing required field: " + key);
    }
}
