package thesis.stream;

import moa.options.OptionHandler;
import moa.streams.ConceptDriftStream;
import moa.streams.InstanceStream;
import moa.streams.generators.HyperplaneGenerator;
import moa.streams.generators.LEDGeneratorDrift;
import moa.streams.generators.RandomRBFGeneratorDrift;
import moa.streams.generators.SEAGenerator;
import moa.streams.generators.STAGGERGenerator;

/** Synthetic MOA streams used in the experiments (generators, drift chains, noise, length limit). */
public final class SyntheticStreamFactory {

    private SyntheticStreamFactory() {}

    // ---- fixed drift chains (3 drifts) ----

    /**
     * SEA with three abrupt drifts at n/4, n/2 and 3n/4 (functions 1 -> 2 -> 3 -> 4).
     *
     * <p>Drifts are chained by nesting {@link ConceptDriftStream}s. A nested stream counts only the
     * instances drawn from it, so each inner position is the length of the previous segment
     * (relative), not an absolute stream position.
     */
    public static InstanceStream createSEA(int seed, int numInstances) {
        if (numInstances < 4) throw new IllegalArgumentException("SEA: n must be >= 4 (drifts at n/4, n/2, 3n/4)");
        int seg = numInstances / 4;

        SEAGenerator g1 = newSEA(subSeed(seed, SEGMENT, 0), 1);
        SEAGenerator g2 = newSEA(subSeed(seed, SEGMENT, 1), 2);
        SEAGenerator g3 = newSEA(subSeed(seed, SEGMENT, 2), 3);
        SEAGenerator g4 = newSEA(subSeed(seed, SEGMENT, 3), 4);

        ConceptDriftStream s34   = newDrift(g3, g4, seg, 1, subSeed(seed, TRANSITION, 2));
        ConceptDriftStream s234  = newDrift(g2, s34, seg, 1, subSeed(seed, TRANSITION, 1));
        ConceptDriftStream s1234 = newDrift(g1, s234, seg, 1, subSeed(seed, TRANSITION, 0));
        s1234.prepareForUse();
        return limit(s1234, numInstances);
    }

    /** STAGGER with drifts at n/5, 2n/5 and 3n/5 (functions 1 -> 2 -> 3 -> 1); inner positions are relative. */
    public static InstanceStream createSTAGGER(int seed, int numInstances) {
        if (numInstances < 5) throw new IllegalArgumentException("STAGGER: n must be >= 5 (drifts at n/5, 2n/5, 3n/5)");
        int seg = numInstances / 5;

        STAGGERGenerator s1  = newStagger(subSeed(seed, SEGMENT, 0), 1);
        STAGGERGenerator s2  = newStagger(subSeed(seed, SEGMENT, 1), 2);
        STAGGERGenerator s3  = newStagger(subSeed(seed, SEGMENT, 2), 3);
        STAGGERGenerator s1b = newStagger(subSeed(seed, SEGMENT, 3), 1);

        ConceptDriftStream d3 = newDrift(s3, s1b, seg, 1, subSeed(seed, TRANSITION, 2));
        ConceptDriftStream d2 = newDrift(s2, d3,  seg, 1, subSeed(seed, TRANSITION, 1));
        ConceptDriftStream d1 = newDrift(s1, d2,  seg, 1, subSeed(seed, TRANSITION, 0));
        d1.prepareForUse();
        return limit(d1, numInstances);
    }

    // ---- cyclic drift chains (num_drifts equally spaced drifts) ----

    /** Abrupt variant of {@link #createMultiDriftSEA(int, int, int, int)}. */
    public static InstanceStream createMultiDriftSEA(int seed, int numInstances, int numDrifts) {
        return createMultiDriftSEA(seed, numInstances, numDrifts, 1);
    }

    /**
     * SEA with {@code numDrifts} equally spaced drifts cycling through functions 1..4;
     * {@code driftWidth > 1} makes them gradual (rows over which the two concepts mix).
     */
    public static InstanceStream createMultiDriftSEA(int seed, int numInstances, int numDrifts, int driftWidth) {
        return buildCyclicStream(seed, numInstances, numDrifts, driftWidth,
                /*numFunctions=*/4, /*tag=*/"SEA",
                (s, fn) -> newSEA(s, fn));
    }

    /** Abrupt variant of {@link #createMultiDriftSTAGGER(int, int, int, int)}. */
    public static InstanceStream createMultiDriftSTAGGER(int seed, int numInstances, int numDrifts) {
        return createMultiDriftSTAGGER(seed, numInstances, numDrifts, 1);
    }

    /** STAGGER with {@code numDrifts} equally spaced drifts cycling through functions 1..3. */
    public static InstanceStream createMultiDriftSTAGGER(int seed, int numInstances, int numDrifts, int driftWidth) {
        return buildCyclicStream(seed, numInstances, numDrifts, driftWidth,
                /*numFunctions=*/3, /*tag=*/"STAGGER",
                (s, fn) -> newStagger(s, fn));
    }

    /**
     * LED with {@code numDrifts} equally spaced drifts alternating between the plain display and the
     * display with {@code numDriftAttrs} segments swapped onto irrelevant attributes ({@code i <-> 7+i}).
     * At each drift those segments move, so which features carry the class changes (local drift).
     */
    public static InstanceStream createMultiDriftLED(int seed, int numInstances, int numDrifts, int driftWidth,
                                                     int numDriftAttrs) {
        if (numDriftAttrs < 1 || numDriftAttrs > 7) {
            throw new IllegalArgumentException("LED: drift_features must be in [1,7] for a drifting LED");
        }
        return buildCyclicStream(seed, numInstances, numDrifts, driftWidth,
                /*numFunctions=*/2, /*tag=*/"LED",
                (s, fn) -> newLED(s, fn == 1 ? 0 : numDriftAttrs));
    }

    /**
     * Local feature drift: a stationary 20-feature hyperplane with {@code numDrifts} equally spaced
     * drifts alternating between direct observation and {@code numDriftFeatures} recalibrated features
     * (see {@link RecalibratedHyperplaneGenerator}). At each drift only those features change their
     * distribution and their link to the class; the other features and the labelling rule stay.
     */
    public static InstanceStream createMultiDriftFeatureDrift(int seed, int numInstances, int numDrifts,
                                                              int driftWidth, int numDriftFeatures) {
        int numAtts = 20;
        if (numDriftFeatures < 1 || numDriftFeatures > numAtts) {
            throw new IllegalArgumentException("FeatureDrift: drift_features must be in [1," + numAtts + "]");
        }
        int modelSeed = subSeed(seed, MODEL, 0);
        return buildCyclicStream(seed, numInstances, numDrifts, driftWidth,
                /*numFunctions=*/2, /*tag=*/"FeatureDrift",
                (s, fn) -> new RecalibratedHyperplaneGenerator(modelSeed, s, numAtts, numDriftFeatures,
                        fn == 2, /*labelNoise=*/0.05));
    }

    /** Absolute drift centres used by the multi-drift SEA/STAGGER/LED/FeatureDrift streams: (i+1) * n/(numDrifts+1). */
    public static long[] multiDriftPositions(int numInstances, int numDrifts) {
        int step = numInstances / (numDrifts + 1);
        long[] out = new long[numDrifts];
        for (int i = 0; i < numDrifts; i++) out[i] = (long) (i + 1) * step;
        return out;
    }

    /** Builds the generator of one segment from its seed and 1-based concept index. */
    @FunctionalInterface
    private interface GeneratorBuilder {
        InstanceStream build(int seed, int functionIndex);
    }

    /**
     * Cycles through {@code numFunctions} concepts with {@code numDrifts} equally spaced drifts.
     * Drift i is centred at (i+1) * step. The chain is nested, and a nested ConceptDriftStream counts
     * only its own instances, so every inner position is the segment length {@code step}.
     */
    private static InstanceStream buildCyclicStream(int seed, int numInstances,
                                                    int numDrifts, int driftWidth, int numFunctions,
                                                    String tag, GeneratorBuilder gb) {
        if (numDrifts < 1) {
            throw new IllegalArgumentException(tag + ": numDrifts must be >= 1");
        }
        if (numInstances < numDrifts + 1) {
            throw new IllegalArgumentException(tag + ": numInstances must be >= numDrifts+1");
        }
        int segments = numDrifts + 1;
        int step = numInstances / segments;
        if (step < 1) {
            throw new IllegalArgumentException(tag + ": numInstances/(numDrifts+1) must be >= 1");
        }
        int width = Math.max(1, driftWidth);
        if (width > step) {
            throw new IllegalArgumentException(tag + ": drift_width (" + width
                    + ") must not exceed the segment length (" + step + ")");
        }
        InstanceStream[] gens = new InstanceStream[segments];
        for (int i = 0; i < segments; i++) {
            int fn = (i % numFunctions) + 1;
            gens[i] = gb.build(subSeed(seed, SEGMENT, i), fn);
        }
        InstanceStream chain = gens[segments - 1];
        for (int i = segments - 2; i >= 0; i--) {
            chain = newDrift(gens[i], chain, step, width, subSeed(seed, TRANSITION, i));
        }
        if (chain instanceof OptionHandler) {
            ((OptionHandler) chain).prepareForUse();
        }
        return limit(chain, numInstances);
    }

    // ---- single generators, no change points (Hyperplane/RBF drift incrementally; LED is stationary) ----

    /**
     * Rotating hyperplane: 15 attributes, 5 of them drifting by {@code sigma} per instance,
     * 5% label noise, 10% chance per instance of reversing the drift direction.
     */
    public static InstanceStream createHyperplane(int seed, double sigma, int numInstances) {
        HyperplaneGenerator g = new HyperplaneGenerator();
        g.instanceRandomSeedOption.setValue(seed);
        g.numAttsOption.setValue(15);
        g.numDriftAttsOption.setValue(5);
        g.magChangeOption.setValue(sigma);
        g.noisePercentageOption.setValue(5);
        g.sigmaPercentageOption.setValue(10);
        g.prepareForUse();
        return limit(g, numInstances);
    }

    /**
     * Random RBF: 15 attributes, 2 classes, 20 centroids of which 5 move by {@code speed} per
     * instance. The centroid model uses {@code seed}, the instance sampling its own sub-seed.
     */
    public static InstanceStream createRandomRBF(int seed, double speed, int numInstances) {
        RandomRBFGeneratorDrift g = new RandomRBFGeneratorDrift();
        g.modelRandomSeedOption.setValue(seed);
        g.instanceRandomSeedOption.setValue(subSeed(seed, INSTANCES, 0));
        g.numAttsOption.setValue(15);
        g.numCentroidsOption.setValue(20);
        g.numDriftCentroidsOption.setValue(5);
        g.speedChangeOption.setValue(speed);
        g.numClassesOption.setValue(2);
        g.prepareForUse();
        return limit(g, numInstances);
    }

    /** A single LED generator (stationary; see {@link #newLED}), used when num_drifts is 0. */
    public static InstanceStream createLEDDrift(int seed, int numDriftAttrs, int numInstances) {
        if (numDriftAttrs < 0 || numDriftAttrs > 7) {
            throw new IllegalArgumentException("numDriftAttrs must be in [0,7] (LED has 7 relevant attributes)");
        }
        return limit(newLED(seed, numDriftAttrs), numInstances);
    }

    /** Hyperplane with 20 attributes, of which {@code numDriftFeatures} drift (localized drift). */
    public static InstanceStream createCustomFeatureDrift(int seed,
                                                          int numDriftFeatures,
                                                          double sigma,
                                                          int numInstances) {
        if (numDriftFeatures < 1 || numDriftFeatures > 20) {
            throw new IllegalArgumentException("numDriftFeatures must be in [1,20]");
        }
        HyperplaneGenerator g = new HyperplaneGenerator();
        g.instanceRandomSeedOption.setValue(seed);
        g.numAttsOption.setValue(20);
        g.numDriftAttsOption.setValue(numDriftFeatures);
        g.magChangeOption.setValue(sigma);
        g.noisePercentageOption.setValue(5);
        g.sigmaPercentageOption.setValue(10);
        g.prepareForUse();
        return limit(g, numInstances);
    }

    // ---- wrappers and helpers ----

    /** Roles of the random sources of a run, for {@link #subSeed}. */
    private static final int SEGMENT = 1, TRANSITION = 2, NOISE = 3, INSTANCES = 4, MODEL = 5;

    /**
     * Seed of one random source of a run (SplitMix64 of run seed, role, index), so that no two
     * sources share a random sequence, within a run or across run seeds. Plain offsets would not
     * do: with {@code seed + k}, run seed 1's segment 2 would be run seed 2's segment 1.
     * Changing this function changes every synthetic stream.
     */
    static int subSeed(int seed, int role, int index) {
        long z = seed * 0x9E3779B97F4A7C15L + role * 0xD1B54A32D192ED03L + index * 0x94D049BB133111EBL;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        z ^= z >>> 31;
        return (int) (z >>> 33); // non-negative, as MOA seed options expect
    }

    /** Appends {@code nNoise} irrelevant uniform features, drawn from their own sub-seed. */
    public static InstanceStream addNoiseFeatures(InstanceStream stream, int nNoise, int seed) {
        if (nNoise < 0 || nNoise > 1000) {
            throw new IllegalArgumentException("nNoise must be in [0, 1000]");
        }
        if (nNoise == 0) return stream;
        return new NoiseAugmentedStream(stream, nNoise, subSeed(seed, NOISE, 0));
    }

    /** SEA concept {@code function} (1..4) with 10% label noise and unbalanced classes. */
    private static SEAGenerator newSEA(int seed, int function) {
        SEAGenerator g = new SEAGenerator();
        g.instanceRandomSeedOption.setValue(seed);
        g.functionOption.setValue(function);
        g.balanceClassesOption.setValue(false);
        g.noisePercentageOption.setValue(10);
        g.prepareForUse();
        return g;
    }

    /**
     * MOA LED with {@code numDriftAttrs} segments swapped onto irrelevant attributes once, at start:
     * on its own it is stationary; drift comes only from chaining two of them.
     */
    private static LEDGeneratorDrift newLED(int seed, int numDriftAttrs) {
        LEDGeneratorDrift g = new LEDGeneratorDrift();
        g.instanceRandomSeedOption.setValue(seed);
        g.numberAttributesDriftOption.setValue(numDriftAttrs);
        g.noisePercentageOption.setValue(10);
        // keep the 17 irrelevant LED attributes (suppressIrrelevantAttributesOption off)
        g.prepareForUse();
        return g;
    }

    private static STAGGERGenerator newStagger(int seed, int function) {
        STAGGERGenerator s = new STAGGERGenerator();
        s.instanceRandomSeedOption.setValue(seed);
        s.functionOption.setValue(function);
        s.prepareForUse();
        return s;
    }

    /**
     * Drift from {@code a} to {@code b} centred at {@code position} (counted in rows drawn from this
     * stream); {@code width} 1 is abrupt. The seed drives the choice between a and b in the mix.
     */
    private static ConceptDriftStream newDrift(InstanceStream a, InstanceStream b,
                                               int position, int width, int seed) {
        ConceptDriftStream d = new ConceptDriftStream();
        d.streamOption.setCurrentObject(a);
        d.driftstreamOption.setCurrentObject(b);
        d.positionOption.setValue(position);
        d.widthOption.setValue(Math.max(1, width));
        d.randomSeedOption.setValue(seed);
        return d;
    }

    /** Caps the stream at numInstances rows; numInstances <= 0 means no cap. */
    private static InstanceStream limit(InstanceStream s, int numInstances) {
        if (numInstances <= 0) return s;
        return new LimitedStream(s, numInstances);
    }
}
