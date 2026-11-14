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

        SEAGenerator g1 = newSEA(seed,     1);
        SEAGenerator g2 = newSEA(seed + 1, 2);
        SEAGenerator g3 = newSEA(seed + 2, 3);
        SEAGenerator g4 = newSEA(seed + 3, 4);

        ConceptDriftStream s34   = newDrift(g3, g4, seg, 1, seed);
        ConceptDriftStream s234  = newDrift(g2, s34, seg, 1, seed + 10);
        ConceptDriftStream s1234 = newDrift(g1, s234, seg, 1, seed + 20);
        s1234.prepareForUse();
        return limit(s1234, numInstances);
    }

    /** STAGGER with drifts at n/5, 2n/5 and 3n/5 (functions 1 -> 2 -> 3 -> 1); inner positions are relative. */
    public static InstanceStream createSTAGGER(int seed, int numInstances) {
        if (numInstances < 5) throw new IllegalArgumentException("STAGGER: n must be >= 5 (drifts at n/5, 2n/5, 3n/5)");
        int seg = numInstances / 5;

        STAGGERGenerator s1  = newStagger(seed,     1);
        STAGGERGenerator s2  = newStagger(seed + 1, 2);
        STAGGERGenerator s3  = newStagger(seed + 2, 3);
        STAGGERGenerator s1b = newStagger(seed + 3, 1);

        ConceptDriftStream d3 = newDrift(s3, s1b, seg, 1, seed + 30);
        ConceptDriftStream d2 = newDrift(s2, d3,  seg, 1, seed + 40);
        ConceptDriftStream d1 = newDrift(s1, d2,  seg, 1, seed + 50);
        d1.prepareForUse();
        return limit(d1, numInstances);
    }

    // ---- cyclic drift chains (num_drifts equally spaced drifts) ----

    public static InstanceStream createMultiDriftSEA(int seed, int numInstances, int numDrifts) {
        return createMultiDriftSEA(seed, numInstances, numDrifts, 1);
    }

    /** SEA with {@code numDrifts} equally spaced drifts; {@code driftWidth > 1} makes them gradual. */
    public static InstanceStream createMultiDriftSEA(int seed, int numInstances, int numDrifts, int driftWidth) {
        return buildCyclicStream(seed, numInstances, numDrifts, driftWidth,
                /*numFunctions=*/4, /*tag=*/"SEA",
                (s, fn) -> newSEA(s, fn));
    }

    public static InstanceStream createMultiDriftSTAGGER(int seed, int numInstances, int numDrifts) {
        return createMultiDriftSTAGGER(seed, numInstances, numDrifts, 1);
    }

    public static InstanceStream createMultiDriftSTAGGER(int seed, int numInstances, int numDrifts, int driftWidth) {
        return buildCyclicStream(seed, numInstances, numDrifts, driftWidth,
                /*numFunctions=*/3, /*tag=*/"STAGGER",
                (s, fn) -> newStagger(s, fn));
    }

    /** Absolute drift centres used by the multi-drift SEA/STAGGER streams: (i+1) * n/(numDrifts+1). */
    public static long[] multiDriftPositions(int numInstances, int numDrifts) {
        int step = numInstances / (numDrifts + 1);
        long[] out = new long[numDrifts];
        for (int i = 0; i < numDrifts; i++) out[i] = (long) (i + 1) * step;
        return out;
    }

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
            gens[i] = gb.build(seed + 7 * i, fn);
        }
        InstanceStream chain = gens[segments - 1];
        for (int i = segments - 2; i >= 0; i--) {
            chain = newDrift(gens[i], chain, step, width, seed + 1000 + i);
        }
        if (chain instanceof OptionHandler) {
            ((OptionHandler) chain).prepareForUse();
        }
        return limit(chain, numInstances);
    }

    // ---- single generators, no change points (Hyperplane/RBF drift incrementally; LED is stationary) ----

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

    public static InstanceStream createRandomRBF(int seed, double speed, int numInstances) {
        RandomRBFGeneratorDrift g = new RandomRBFGeneratorDrift();
        g.modelRandomSeedOption.setValue(seed);
        g.instanceRandomSeedOption.setValue(seed + 1);
        g.numAttsOption.setValue(15);
        g.numCentroidsOption.setValue(20);
        g.numDriftCentroidsOption.setValue(5);
        g.speedChangeOption.setValue(speed);
        g.numClassesOption.setValue(2);
        g.prepareForUse();
        return limit(g, numInstances);
    }

    public static InstanceStream createLEDDrift(int seed, int numDriftAttrs, int numInstances) {
        if (numDriftAttrs < 0 || numDriftAttrs > 7) {
            throw new IllegalArgumentException("numDriftAttrs must be in [0,7] (LED has 7 relevant attributes)");
        }
        LEDGeneratorDrift g = new LEDGeneratorDrift();
        g.instanceRandomSeedOption.setValue(seed);
        g.numberAttributesDriftOption.setValue(numDriftAttrs);
        g.noisePercentageOption.setValue(10);
        // keep the 17 irrelevant LED attributes (suppressIrrelevantAttributesOption off)
        g.prepareForUse();
        return limit(g, numInstances);
    }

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

    public static InstanceStream addNoiseFeatures(InstanceStream stream, int nNoise, int seed) {
        if (nNoise < 0 || nNoise > 1000) {
            throw new IllegalArgumentException("nNoise must be in [0, 1000]");
        }
        if (nNoise == 0) return stream;
        return new NoiseAugmentedStream(stream, nNoise, seed);
    }

    private static SEAGenerator newSEA(int seed, int function) {
        SEAGenerator g = new SEAGenerator();
        g.instanceRandomSeedOption.setValue(seed);
        g.functionOption.setValue(function);
        g.balanceClassesOption.setValue(false);
        g.noisePercentageOption.setValue(10);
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

    private static InstanceStream limit(InstanceStream s, int numInstances) {
        if (numInstances <= 0) return s;
        return new LimitedStream(s, numInstances);
    }
}
