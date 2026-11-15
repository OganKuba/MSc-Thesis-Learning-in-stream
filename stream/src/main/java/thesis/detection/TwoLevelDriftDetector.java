package thesis.detection;

import lombok.Getter;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;

/**
 * The two-level drift detector.
 * <ul>
 *   <li><b>Level 1</b> (ADWIN, HDDM_A, HDDM_W or DDM) watches the 0/1 prediction error and
 *       raises a candidate drift.</li>
 *   <li><b>Level 2</b> then collects {@code kswinWindowSize} (W) more rows and compares, feature
 *       by feature, a reference window with the window after the candidate (KS test + BH).</li>
 * </ul>
 * The reference is the W rows that end W rows before the Level 1 alarm. Level 1 reacts with a
 * delay, so the W rows right before the alarm may already be post-drift; the gap keeps a
 * detection delay of up to W rows out of the reference.
 * The global alarm is raised when Level 2 finishes, i.e. kswinWindowSize rows after the
 * Level 1 detection, together with the set of drifting features (possibly empty). Level 1
 * alarms while the post window is being collected are ignored.
 */
public class TwoLevelDriftDetector {

    public enum Level1Type { ADWIN, HDDM_A, HDDM_W, DDM }

    /** HDDM warning confidence; the drift confidence (level1Delta) must not exceed it. */
    public static final double HDDM_WARNING_CONFIDENCE = 0.01;

    /** Detector settings; fields are set directly before construction. */
    public static final class Config {
        public Level1Type level1Type = Level1Type.ADWIN;
        /** ADWIN delta or HDDM drift confidence; DDM uses MOA's defaults and ignores it. */
        public double level1Delta = 0.002;
        /** HDDM warning confidence. */
        public double level1AlphaW = HDDM_WARNING_CONFIDENCE;
        /** HDDM_W weight of the newest value. */
        public double level1Lambda = 0.05;
        public int numFeatures;
        /** Rows in the pre- and post-drift windows; also the alarm delay after Level 1. */
        public int kswinWindowSize = 200;
        /** BH false discovery rate across features. */
        public double bhQ = 0.10;

        public Config(int numFeatures) {
            this.numFeatures = numFeatures;
        }
    }

    @Getter private final Config config;
    private final DriftDetector level1;
    private final FeatureBuffers buffers;
    private final PerFeatureKSWIN level2;

    private boolean collectingPost;
    private int postCount;
    private double[][] reference;   // frozen at the Level 1 alarm; null if too few rows were seen

    private boolean lastGlobalDrift;
    private Set<Integer> lastDriftingFeatures = Collections.emptySet();
    private final double[] lastPValues;
    private final double[] lastStatistics;
    @Getter private long updateCount;
    @Getter private long globalAlarms;
    @Getter private long localizedAlarms;

    public TwoLevelDriftDetector(Config cfg) {
        if (cfg == null) throw new IllegalArgumentException("cfg must not be null");
        if (cfg.numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        if (!(cfg.bhQ > 0.0 && cfg.bhQ < 1.0))
            throw new IllegalArgumentException("bhQ must be in (0,1)");
        if (cfg.kswinWindowSize < 10)
            throw new IllegalArgumentException("kswinWindowSize must be >= 10");

        this.config = cfg;
        this.level1 = buildLevel1(cfg);
        this.buffers = new FeatureBuffers(cfg.numFeatures, cfg.kswinWindowSize);
        this.level2 = new PerFeatureKSWIN(cfg.numFeatures, cfg.bhQ);
        this.lastPValues = new double[cfg.numFeatures];
        Arrays.fill(this.lastPValues, 1.0);
        this.lastStatistics = new double[cfg.numFeatures];
    }

    private static DriftDetector buildLevel1(Config cfg) {
        switch (cfg.level1Type) {
            case ADWIN:  return new ADWINChangeDetector(cfg.level1Delta);
            case HDDM_A: return HDDMChangeDetector.ofA(cfg.level1Delta, cfg.level1AlphaW);
            case HDDM_W: return HDDMChangeDetector.ofW(cfg.level1Delta, cfg.level1AlphaW, cfg.level1Lambda);
            case DDM:    return new DDMChangeDetector();
            default: throw new IllegalStateException("unknown Level1Type: " + cfg.level1Type);
        }
    }

    /**
     * Fills the Level 2 buffer with rows seen before the detector starts (the warm-up), without
     * feeding Level 1, so that an early Level 1 alarm already has a reference window.
     */
    public void prefill(double[][] rows) {
        for (double[] row : rows) {
            if (row == null || row.length != config.numFeatures)
                throw new IllegalArgumentException("prefill rows must have " + config.numFeatures + " features");
            buffers.push(row);
        }
    }

    /**
     * Processes one labelled row. Afterwards {@link #isGlobalDriftDetected} and
     * {@link #getDriftingFeatureIndices} describe this row only.
     *
     * @param predictionError 0/1 error of the model's prediction for this row
     * @param featureValues   the row's feature values (all features, not only selected ones)
     */
    public void update(double predictionError, double[] featureValues) {
        if (featureValues == null || featureValues.length != config.numFeatures) {
            throw new IllegalArgumentException(
                    "expected " + config.numFeatures + " features, got " +
                            (featureValues == null ? "null" : featureValues.length));
        }
        updateCount++;
        buffers.push(featureValues);
        lastGlobalDrift = false;
        lastDriftingFeatures = Collections.emptySet();

        // After a Level 1 alarm: once the post window is full, run Level 2 and raise the global alarm.
        if (collectingPost) {
            if (++postCount >= config.kswinWindowSize) {
                runLevel2Localization(buffers.latestWindow());
                collectingPost = false;
                lastGlobalDrift = true;
                globalAlarms++;
            }
            level1.update(predictionError);
            return;
        }

        // Monitoring: a Level 1 alarm freezes the reference and starts the post window.
        level1.update(predictionError);
        if (level1.isChangeDetected()) {
            reference = buffers.referenceWindow();
            collectingPost = true;
            postCount = 0;
            level1.reset();
        }
    }

    /**
     * Runs the per-feature tests on the reference and post windows. If the Level 1 alarm came
     * before the rolling window was full there is no reference: no feature is localized and the
     * p-values / statistics read as "no change" (1 and 0), not as those of an earlier alarm.
     */
    private void runLevel2Localization(double[][] post) {
        if (reference == null) {
            Arrays.fill(lastPValues, 1.0);
            Arrays.fill(lastStatistics, 0.0);
            return;
        }
        Set<Integer> drifting = level2.testWindows(reference, post);
        System.arraycopy(level2.getLastPValues(), 0, lastPValues, 0, lastPValues.length);
        System.arraycopy(level2.getLastStatistics(), 0, lastStatistics, 0, lastStatistics.length);
        lastDriftingFeatures = drifting;
        if (!drifting.isEmpty()) localizedAlarms++;
    }

    /** True if the last {@link #update} raised a global (Level 2 confirmed) alarm. */
    public boolean isGlobalDriftDetected()   { return lastGlobalDrift; }

    /** A copy of the features localized by the last update; empty on rows without an alarm. */
    public Set<Integer> getDriftingFeatureIndices() {
        return lastDriftingFeatures.isEmpty()
                ? Collections.emptySet()
                : new LinkedHashSet<>(lastDriftingFeatures);
    }

    /** A copy of the per-feature KS p-values of the last Level 2 test (1.0 before any test). */
    public double[] getLastPValues() {
        return lastPValues.clone();
    }

    /** A copy of the per-feature KS statistics D of the last Level 2 test (0 before any test). */
    public double[] getLastStatistics() {
        return lastStatistics.clone();
    }

    /** Clears all windows, counters and the Level 1 detector. */
    public void reset() {
        level1.reset();
        buffers.reset();
        Arrays.fill(lastPValues, 1.0);
        Arrays.fill(lastStatistics, 0.0);
        lastGlobalDrift = false;
        lastDriftingFeatures = Collections.emptySet();
        updateCount = 0;
        globalAlarms = 0;
        localizedAlarms = 0;
        collectingPost = false;
        postCount = 0;
        reference = null;
    }
}
