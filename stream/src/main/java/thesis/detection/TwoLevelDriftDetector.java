package thesis.detection;

import lombok.Getter;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;

/**
 * The two-level drift detector.
 * <ul>
 *   <li><b>Level 1</b> (ADWIN, HDDM_A, HDDM_W or DDM) watches the 0/1 prediction error and
 *       raises a candidate drift.</li>
 *   <li><b>Level 2</b> then collects {@code kswinWindowSize} more rows and compares, feature by
 *       feature, the window before the candidate with the window after it (KS test + BH).</li>
 * </ul>
 * The global alarm is raised when Level 2 finishes, i.e. kswinWindowSize rows after the
 * Level 1 detection, together with the set of drifting features (possibly empty).
 * <p>
 * Phases: COLLECT_REF (until the rolling window is full) → MONITOR → COLLECT_POST (after a
 * Level 1 alarm) → MONITOR. Level 1 alarms during COLLECT_POST and the cooldown are ignored.
 */
public class TwoLevelDriftDetector {

    public enum Level1Type { ADWIN, HDDM_A, HDDM_W, DDM }

    /** Detector settings; fields are set directly before construction. */
    public static final class Config {
        public Level1Type level1Type = Level1Type.ADWIN;
        /** ADWIN delta or HDDM drift confidence; DDM ignores it and uses MOA defaults. */
        public double level1Delta = 0.002;
        /** HDDM warning confidence. */
        public double level1AlphaW = 0.01;
        /** HDDM_W weight of the newest value. */
        public double level1Lambda = 0.05;
        public int numFeatures;
        /** Must lie in (0, 1); the window test itself uses only bhQ. */
        public double kswinAlpha = 0.005;
        /** Rows in the pre- and post-drift windows; also the alarm delay after Level 1. */
        public int kswinWindowSize = 200;
        /** BH false discovery rate across features. */
        public double bhQ = 0.10;
        /** Rows after a global alarm during which Level 1 alarms are ignored. */
        public int postDriftCooldown = 0;
        /** After an alarm, use the post-drift window as the next reference. */
        public boolean promoteReferenceOnDrift = true;

        public Config(int numFeatures) {
            this.numFeatures = numFeatures;
        }
    }

    private enum Phase { COLLECT_REF, MONITOR, COLLECT_POST }

    @Getter private final Config config;
    private final DriftDetector level1;
    private final FeatureBuffers buffers;
    private final PerFeatureKSWIN level2;

    private Phase phase;
    private int postCount;
    private int cooldownLeft;

    @Getter private boolean lastGlobalDrift;
    @Getter private Set<Integer> lastDriftingFeatures = Collections.emptySet();
    @Getter private double[] lastPValues;
    @Getter private long updateCount;
    @Getter private long globalAlarms;
    @Getter private long localizedAlarms;

    public TwoLevelDriftDetector(Config cfg) {
        if (cfg == null) throw new IllegalArgumentException("cfg must not be null");
        if (cfg.numFeatures < 1) throw new IllegalArgumentException("numFeatures must be >= 1");
        if (!(cfg.kswinAlpha > 0.0 && cfg.kswinAlpha < 1.0))
            throw new IllegalArgumentException("kswinAlpha must be in (0,1)");
        if (!(cfg.bhQ > 0.0 && cfg.bhQ < 1.0))
            throw new IllegalArgumentException("bhQ must be in (0,1)");
        if (cfg.kswinWindowSize < 10)
            throw new IllegalArgumentException("kswinWindowSize must be >= 10");
        if (cfg.postDriftCooldown < 0)
            throw new IllegalArgumentException("postDriftCooldown must be >= 0");

        this.config = cfg;
        this.level1 = buildLevel1(cfg);
        this.buffers = new FeatureBuffers(cfg.numFeatures, cfg.kswinWindowSize);
        this.level2 = new PerFeatureKSWIN(cfg.numFeatures, cfg.kswinAlpha,
                cfg.kswinWindowSize, cfg.bhQ);
        this.lastPValues = new double[cfg.numFeatures];
        java.util.Arrays.fill(this.lastPValues, 1.0);
        this.phase = Phase.COLLECT_REF;
        this.postCount = 0;
        this.cooldownLeft = 0;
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

        buffers.pushRolling(featureValues);

        lastGlobalDrift = false;
        lastDriftingFeatures = Collections.emptySet();

        // Cooldown: Level 1 keeps learning, but its alarms are not acted on.
        if (cooldownLeft > 0) {
            cooldownLeft--;
            level1.update(predictionError);
            return;
        }

        // After a Level 1 alarm: fill the post window, then run Level 2 and raise the global alarm.
        if (phase == Phase.COLLECT_POST) {
            buffers.pushPost(featureValues);
            postCount++;
            if (postCount >= config.kswinWindowSize) {
                runLevel2Localization();
                phase = Phase.MONITOR;
                postCount = 0;
                cooldownLeft = config.postDriftCooldown;
                lastGlobalDrift = true;
                globalAlarms++;
            }
            level1.update(predictionError);
            return;
        }


        // Normal monitoring: a Level 1 alarm freezes the reference and starts the post window.
        level1.update(predictionError);

        if (level1.isChangeDetected()) {
            buffers.snapshotReferenceFromRolling();
            buffers.clearPost();
            postCount = 0;
            phase = Phase.COLLECT_POST;
            level1.reset();
        } else if (phase == Phase.COLLECT_REF && buffers.isRollingFull()) {
            phase = Phase.MONITOR;
        }
    }

    /**
     * Runs the per-feature tests on the reference and post windows. If the Level 1 alarm came
     * before the rolling window was full there is no reference, and no feature is localized.
     */
    private void runLevel2Localization() {
        double[][] ref = buffers.getReference();
        double[][] post = buffers.getPost();
        if (ref == null) return;
        Set<Integer> drifting = level2.testWindows(ref, post);
        double[] p = level2.getLastPValues();
        System.arraycopy(p, 0, lastPValues, 0, p.length);
        lastDriftingFeatures = drifting;
        if (!drifting.isEmpty()) localizedAlarms++;
        if (config.promoteReferenceOnDrift) {
            buffers.promotePostToReference();
        }
    }

    /** True if the last {@link #update} raised a global (Level 2 confirmed) alarm. */
    public boolean isGlobalDriftDetected()   { return lastGlobalDrift; }

    /** A copy of the features localized by the last update; empty on rows without an alarm. */
    public Set<Integer> getDriftingFeatureIndices() {
        return (lastDriftingFeatures == null || lastDriftingFeatures.isEmpty())
                ? Collections.emptySet()
                : new LinkedHashSet<>(lastDriftingFeatures);
    }

    /** Clears all windows, counters and the Level 1 detector. */
    public void reset() {
        level1.reset();
        buffers.reset();
        java.util.Arrays.fill(lastPValues, 1.0);
        lastGlobalDrift = false;
        lastDriftingFeatures = Collections.emptySet();
        updateCount = 0;
        globalAlarms = 0;
        localizedAlarms = 0;
        phase = Phase.COLLECT_REF;
        postCount = 0;
        cooldownLeft = 0;
    }
}