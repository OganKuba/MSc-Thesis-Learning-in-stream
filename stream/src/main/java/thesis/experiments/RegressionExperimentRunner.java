package thesis.experiments;

import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.DenseInstance;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.MOAObject;
import moa.classifiers.Classifier;
import moa.options.ClassOption;
import moa.streams.ArffFileStream;
import thesis.models.FeatureSpace;
import thesis.models.FilteredHeaderBuilder;
import thesis.models.ModelSize;
import thesis.selection.ranking.AdaptiveFeatureCount;

import java.io.FileWriter;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * E6 regression check, independent of E1-E5: FIMT-DD, ARF-Reg, SRP-Reg and a running mean on two
 * drifting-hyperplane and two real streams. ARF-Reg+S1 reuses the G-test + BH-FDR feature count
 * with the target discretised into equal-frequency bins. Metrics: RMSE, MAE, R^2 as means over the
 * windows, and cumulative RMSE, MAE, R^2, RRSE.
 */
public final class RegressionExperimentRunner {

    /** An ARFF file ("arff") or the synthetic drifting hyperplane ("synth_hyperplane_reg"). */
    public static final class DatasetSpec {
        public String name;
        public String type = "arff";
        public String path;
        public int d = 10;
        public int driftFeatures = 0;
        public int n = 100_000;
        public double speed = 0.0;
        public double sigma = 0.05;
        public long maxInstances = -1;
        // Rows per time step whose targets are revealed together after all of them are predicted (1 = per row).
        public int labelBatch = 1;
    }

    /**
     * Model FIMTDD, ARF_REG, SRP_REG, MEAN_REG (running mean) or LAST_VALUE (persistence: the
     * target label_batch rows earlier, i.e. the same position one time step back); selector NONE or S1.
     */
    public static final class VariantSpec {
        public String name;
        public String model;
        public String selector = "NONE";
        public int ensembleSize = 10;
        public double countFdrQ = 0.10;
        public int countMinSamples = 200;
    }

    private record WorkItem(DatasetSpec ds, VariantSpec v, int seed) {}

    /** E6 config, bound like ExperimentConfig (snake_case, unknown keys rejected). */
    public static final class Cfg {
        public String outputDir = "results_regression";
        public String blockId = "E6";
        public String outputFile = "E6_regression.csv";
        public int warmup = 1500;
        public int windowSize = 1000;
        public int numThreads = 8;
        public int ramSampleEvery = 1000;
        /** Cap for synthetic streams without max_instances; ARFF streams are read to the end. */
        public long defaultMaxInstances = 100_000;
        public List<Integer> seeds = new ArrayList<>();
        public List<DatasetSpec> datasets = new ArrayList<>();
        public List<VariantSpec> variants = new ArrayList<>();

        static Cfg load(Path p) throws Exception {
            Cfg c = ExperimentConfig.mapper().readValue(p.toFile(), Cfg.class);
            if (c.seeds.isEmpty()) c.seeds.addAll(List.of(1, 2, 3, 4, 5));
            return c;
        }
    }

    /**
     * Result of one run; rmse/mae/r2 are the means of the per-window values over the run's full
     * windows (as accuracy and kappa in E1-E5; windows with zero target variance are left out of
     * r2), *Cum over the whole run.
     */
    static final class Res {
        String block, dataset, variant, model, selector; int seed; long instances;
        double rmse, mae, r2, rmseCum, maeCum, r2Cum, rrseCum;
        double peakMB, ramHoursGB, throughput; long wallMs; int selCount;
        String status = "OK", error = "";
    }

    /** Minimal stream interface shared by ARFF files and the synthetic generator. */
    interface RegStream { boolean hasNext(); Instance next(); InstancesHeader header(); }

    static final class ArffRegStream implements RegStream {
        private final ArffFileStream s;
        ArffRegStream(String path) { s = new ArffFileStream(path, -1); s.prepareForUse(); }
        public boolean hasNext() { return s.hasMoreInstances(); }
        public Instance next() { return s.nextInstance().getData(); }
        public InstancesHeader header() { return s.getHeader(); }
    }

    /** Moving-hyperplane regression: y = sum_i w_i x_i + noise, weights drift over time. */
    static final class SynthHyperplaneReg implements RegStream {
        private final InstancesHeader h;
        private final int d, driftFeatures, n;
        private final double speed, sigma;
        private final Random rnd;
        private final double[] w;
        private final int[] dir;
        private int produced = 0;
        SynthHyperplaneReg(int d, int driftFeatures, double speed, double sigma, int n, long seed) {
            this.d = d; this.driftFeatures = Math.min(driftFeatures, d); this.speed = speed;
            this.sigma = sigma; this.n = n; this.rnd = new Random(seed);
            this.w = new double[d]; this.dir = new int[d];
            for (int i = 0; i < d; i++) { w[i] = rnd.nextDouble(); dir[i] = rnd.nextBoolean() ? 1 : -1; }
            ArrayList<Attribute> attrs = new ArrayList<>(d + 1);
            for (int i = 0; i < d; i++) attrs.add(new Attribute("f" + i));
            attrs.add(new Attribute("y"));
            Instances ins = new Instances("synth_hyperplane_reg", attrs, 0);
            ins.setClassIndex(d);
            this.h = new InstancesHeader(ins);
        }
        public boolean hasNext() { return produced < n; }
        public InstancesHeader header() { return h; }
        public Instance next() {
            double[] x = new double[d + 1];
            double y = 0.0;
            for (int i = 0; i < d; i++) { x[i] = rnd.nextDouble(); y += w[i] * x[i]; }
            y += sigma * rnd.nextGaussian();
            x[d] = y;
            // drift: nudge the first driftFeatures weights, occasionally flip direction
            for (int i = 0; i < driftFeatures; i++) {
                if (rnd.nextDouble() < 0.001) dir[i] = -dir[i];
                w[i] += dir[i] * speed;
                if (w[i] > 1.0) { w[i] = 1.0; dir[i] = -1; }
                if (w[i] < 0.0) { w[i] = 0.0; dir[i] = 1; }
            }
            produced++;
            Instance inst = new DenseInstance(1.0, x);
            inst.setDataset(h);
            return inst;
        }
    }

    static RegStream openStream(DatasetSpec ds, long seed) {
        if ("arff".equalsIgnoreCase(ds.type)) return new ArffRegStream(ds.path);
        if ("synth_hyperplane_reg".equalsIgnoreCase(ds.type))
            return new SynthHyperplaneReg(ds.d, ds.driftFeatures, ds.speed, ds.sigma, ds.n, seed);
        throw new IllegalArgumentException("unknown dataset type: " + ds.type);
    }

    /**
     * MOA regressor from its CLI string, seeded with the run seed (MEAN_REG and SRP_REG are built
     * elsewhere; MOA's StreamingRandomPatches is classification-only).
     */
    private static Classifier buildRegressor(VariantSpec v, int seed) throws Exception {
        String cli;
        switch (v.model.toUpperCase(Locale.ROOT)) {
            case "FIMTDD":   cli = "trees.FIMTDD"; break;
            case "ARF_REG":  cli = "meta.AdaptiveRandomForestRegressor -s " + v.ensembleSize; break;
            default: throw new IllegalArgumentException("unknown model: " + v.model);
        }
        Classifier c = (Classifier) ClassOption.cliStringToObject(cli, Classifier.class, null);
        c.setRandomSeed(seed);
        return c;
    }

    /**
     * Random-patches bagging for regression (MOA's StreamingRandomPatches is classification-only):
     * FIMT-DD members (grace 50, split confidence 0.01 as ARF-Reg's trees, seeded from the run
     * seed) on fixed random subspaces, Poisson bagging, mean prediction; no per-member drift
     * detector, adaptation only through FIMT-DD's Page-Hinkley test.
     */
    static final class SrpRegEnsemble {
        final FeatureSpace space;
        final int[][] subspaces;
        final InstancesHeader[] headers;
        final Classifier[] members;
        final Random rnd;
        final double lambda;
        SrpRegEnsemble(InstancesHeader h, FeatureSpace space, int ensembleSize, double subFrac,
                       double lambda, long seed) throws Exception {
            this.space = space; this.rnd = new Random(seed); this.lambda = lambda;
            int d = h.numAttributes() - 1;
            int m = Math.max(1, Math.min(d, (int) Math.ceil(subFrac * d)));
            members = new Classifier[ensembleSize];
            subspaces = new int[ensembleSize][];
            headers = new InstancesHeader[ensembleSize];
            for (int i = 0; i < ensembleSize; i++) {
                subspaces[i] = randomSubspace(d, m, rnd);
                headers[i] = FilteredHeaderBuilder.build(space, subspaces[i], "-srpreg-" + i);
                // Same tree settings as the ARF-Reg members (ARFFIMTDD -g 50 -c 0.01), own seed each.
                Classifier c = (Classifier) ClassOption.cliStringToObject("trees.FIMTDD -g 50 -c 0.01",
                        Classifier.class, null);
                c.setRandomSeed(rnd.nextInt());
                c.setModelContext(headers[i]); c.prepareForUse();
                members[i] = c;
            }
        }
        double predict(Instance full) {
            double s = 0; int n = 0;
            for (int i = 0; i < members.length; i++) {
                Instance fi = FilteredHeaderBuilder.filteredInstance(full, space, subspaces[i], headers[i]);
                double[] v = members[i].getVotesForInstance(fi);
                if (v != null && v.length > 0 && Double.isFinite(v[0])) { s += v[0]; n++; }
            }
            return n > 0 ? s / n : 0.0;
        }
        void train(Instance full) {
            for (int i = 0; i < members.length; i++) {
                int k = poisson(lambda, rnd);
                if (k <= 0) continue;
                Instance fi = FilteredHeaderBuilder.filteredInstance(full, space, subspaces[i], headers[i]);
                fi.setWeight(k);
                members[i].trainOnInstance(fi);
            }
        }
        long byteSize() {
            long b = 0;
            for (Classifier c : members) {
                if (!(c instanceof MOAObject)) return -1;
                long x = ModelSize.of((MOAObject) c);
                if (x < 0) return -1;
                b += x;
            }
            return b;
        }
    }

    private static int[] randomSubspace(int d, int m, Random rnd) {
        int[] idx = new int[d];
        for (int i = 0; i < d; i++) idx[i] = i;
        for (int i = d - 1; i > 0; i--) { int j = rnd.nextInt(i + 1); int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
        int[] out = java.util.Arrays.copyOf(idx, m);
        java.util.Arrays.sort(out);
        return out;
    }

    private static int poisson(double lambda, Random rnd) {
        double l = Math.exp(-lambda); int k = 0; double p = 1.0;
        do { k++; p *= rnd.nextDouble(); } while (p > l);
        return k - 1;
    }

    /** Warm-up rows: consumed, not trained on (as in E1-E5); features and targets for S1 and the clip range. */
    private static final class Warmup {
        final double[][] features;
        final double[] targets;
        final int collected;

        Warmup(RegStream stream, FeatureSpace space, int rows) {
            features = new double[rows][];
            targets = new double[rows];
            int n = 0;
            while (n < rows && stream.hasNext()) {
                Instance x = stream.next();
                features[n] = space.extractFeatures(x);
                targets[n] = x.classValue();
                n++;
            }
            collected = n;
        }
    }

    /** The model of one run: a MOA regressor, the SRP-Reg ensemble, or none (the two baselines). */
    private static final class Predictor {
        final boolean mean, lastValue;
        final Classifier clf;
        final SrpRegEnsemble srp;

        Predictor(VariantSpec v, InstancesHeader fullHeader, InstancesHeader header, FeatureSpace space,
                  int seed) throws Exception {
            mean = "MEAN_REG".equalsIgnoreCase(v.model);
            lastValue = "LAST_VALUE".equalsIgnoreCase(v.model);
            boolean srpReg = "SRP_REG".equalsIgnoreCase(v.model);
            Classifier c = null;
            SrpRegEnsemble e = null;
            if (srpReg) {
                e = new SrpRegEnsemble(fullHeader, space, v.ensembleSize, 0.6, 6.0, seed);
            } else if (!mean && !lastValue) {
                c = buildRegressor(v, seed);
                c.setModelContext(header);
                c.prepareForUse();
            }
            clf = c;
            srp = e;
        }

        boolean noModel() { return mean || lastValue; }

        /** Prediction of the learned models; the baselines are predicted by the loop. */
        double predict(Instance full, Instance filtered) {
            if (srp != null) return srp.predict(full);
            double[] votes = clf.getVotesForInstance(filtered);
            return (votes != null && votes.length > 0) ? votes[0] : 0.0;
        }

        void train(Instance full, Instance filtered) {
            if (srp != null) srp.train(full);
            else if (clf != null) clf.trainOnInstance(filtered);
        }

        /** Model size in bytes, -1 if there is none or it cannot be measured. */
        long byteSize() {
            if (srp != null) return srp.byteSize();
            if (!noModel() && clf instanceof MOAObject) return ModelSize.of((MOAObject) clf);
            return -1;
        }
    }

    /** Error sums over the whole run and over the current window, and the per-window sums. */
    private static final class ErrorAccumulator {
        double seCum, aeCum, sy, syy; long m;
        double seW, aeW, syW, syyW; long mw;
        // sums of the per-window metrics over the run's full windows
        double sumRmse, sumMae, sumR2; long nWin, nWinR2;

        void add(double e, double yTrue) {
            seCum += e * e; aeCum += Math.abs(e); sy += yTrue; syy += yTrue * yTrue; m++;
            seW += e * e; aeW += Math.abs(e); syW += yTrue; syyW += yTrue * yTrue; mw++;
        }

        /** Closes the window once it is full; R^2 = 1 - SSE / SST within the window. */
        void closeWindowIfFull(int windowSize) {
            if (mw < windowSize) return;
            double denom = syyW - syW * syW / mw;
            sumRmse += Math.sqrt(seW / mw);
            sumMae += aeW / mw;
            nWin++;
            if (denom > 0) { sumR2 += 1.0 - seW / denom; nWinR2++; }
            seW = aeW = syW = syyW = 0; mw = 0;
        }

        void writeTo(Res res) {
            res.instances = m;
            res.rmse = nWin > 0 ? sumRmse / nWin : Double.NaN;
            res.mae = nWin > 0 ? sumMae / nWin : Double.NaN;
            res.r2 = nWinR2 > 0 ? sumR2 / nWinR2 : Double.NaN;
            res.rmseCum = Math.sqrt(seCum / Math.max(1, m));
            res.maeCum = aeCum / Math.max(1, m);
            double denomCum = syy - sy * sy / Math.max(1, m);
            res.r2Cum = denomCum > 0 ? 1.0 - seCum / denomCum : Double.NaN;
            res.rrseCum = denomCum > 0 ? Math.sqrt(seCum / denomCum) : Double.NaN;
        }
    }

    /** Sampled model sizes of a run (mean and peak) and the time spent measuring them. */
    private static final class SizeSampler {
        double byteSum; long byteCnt, peakBytes, measureNanos;

        void sample(Predictor model) {
            long start = System.nanoTime();
            long bytes = model.byteSize();
            measureNanos += System.nanoTime() - start;
            if (bytes < 0) return;
            byteSum += bytes; byteCnt++;
            if (bytes > peakBytes) peakBytes = bytes;
        }
    }

    /**
     * One run: warm-up, optional S1 selection on the warm-up, then a prequential loop with the
     * same delayed-target rule as E1-E5. Failures become a FAIL result.
     */
    static Res runOne(Cfg cfg, DatasetSpec ds, VariantSpec v, int seed) {
        Res res = new Res();
        res.block = cfg.blockId; res.dataset = ds.name; res.variant = v.name;
        res.model = v.model; res.selector = v.selector; res.seed = seed;
        long t0 = System.currentTimeMillis();
        try {
            RegStream stream = openStream(ds, seed);
            InstancesHeader fullHeader = stream.header();
            int d = fullHeader.numAttributes() - 1;
            FeatureSpace space = new FeatureSpace(fullHeader);
            Warmup warm = new Warmup(stream, space, cfg.warmup);

            // Feature selection (S1 only) and model.
            boolean useS1 = "S1".equalsIgnoreCase(v.selector);
            int[] selection = null; InstancesHeader header = fullHeader;
            if (useS1) {
                selection = selectByFdrRegression(warm.features, warm.targets, warm.collected, d,
                        v.countFdrQ, v.countMinSamples);
                header = FilteredHeaderBuilder.build(space, selection, "-reg-s1");
            }
            res.selCount = useS1 ? selection.length : d;
            Predictor model = new Predictor(v, fullHeader, header, space, seed);

            ErrorAccumulator acc = new ErrorAccumulator();
            SizeSampler sizes = new SizeSampler();
            runPrequential(cfg, ds, stream, space, warm, model, useS1 ? selection : null, header, acc, sizes);
            acc.writeTo(res);

            res.wallMs = System.currentTimeMillis() - t0;
            // Processing time = wall time minus the sizeof walks, for RAM-Hours and throughput.
            double procMs = Math.max(0.0, res.wallMs - sizes.measureNanos / 1e6);
            double wallH = procMs / 3_600_000.0;
            // Mean sampled model size x processing hours, in decimal MB/GB (unlike RAMHours in E1-E5).
            // Baselines keep no model; for the others no size sample means sizeof is unavailable.
            boolean noModel = model.noModel();
            res.peakMB = sizes.byteCnt > 0 ? sizes.peakBytes / 1e6 : (noModel ? 0.0 : Double.NaN);
            res.ramHoursGB = sizes.byteCnt > 0
                    ? (sizes.byteSum / sizes.byteCnt) / 1e9 * wallH : (noModel ? 0.0 : Double.NaN);
            res.throughput = procMs > 0 ? acc.m / (procMs / 1000.0) : 0.0;
            return res;
        } catch (Throwable t) {
            res.status = "FAIL";
            res.error = String.valueOf(t).replace(',', ';').replace('\n', ' ');
            res.wallMs = System.currentTimeMillis() - t0;
            return res;
        }
    }

    /**
     * The prequential loop: predict, add the error, train once a whole time step (label_batch
     * rows) has been predicted, close windows, sample the model size. {@code selection} is null
     * without S1.
     */
    private static void runPrequential(Cfg cfg, DatasetSpec ds, RegStream stream, FeatureSpace space,
                                       Warmup warm, Predictor model, int[] selection,
                                       InstancesHeader header, ErrorAccumulator acc, SizeSampler sizes) {
        int collected = warm.collected;
        double[] wy = warm.targets;
        boolean useS1 = selection != null;
        // ARFF streams are read to the end unless max_instances is set (as E1-E5 read real data).
        long maxN = ds.maxInstances > 0 ? ds.maxInstances
                : "arff".equalsIgnoreCase(ds.type) ? Long.MAX_VALUE : cfg.defaultMaxInstances;
        // running-mean baseline predictor state
        double meanSum = 0; long meanCnt = 0;
        // range of the targets revealed so far (warm-up included): predictions are clipped to it
        double yMin = Double.POSITIVE_INFINITY, yMax = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < collected; i++) { yMin = Math.min(yMin, wy[i]); yMax = Math.max(yMax, wy[i]); }
        // delayed targets: train only once the whole time step has been predicted
        int batch = Math.max(1, ds.labelBatch);
        // persistence baseline: revealed targets by absolute row index modulo the lag (= batch)
        double[] lastTargets = new double[batch];
        for (int i = 0; i < collected; i++) lastTargets[i % batch] = wy[i];
        long revealed = collected;
        List<Instance> pendingFull = new ArrayList<>(batch);
        List<Instance> pendingInst = new ArrayList<>(batch);

        while (stream.hasNext() && acc.m < maxN) {
            // 1. Predict before the target is known.
            Instance x = stream.next();
            double yTrue = x.classValue();
            Instance inst = useS1
                    ? FilteredHeaderBuilder.filteredInstance(x, space, selection, header)
                    : x;
            double pred;
            if (model.mean) {
                pred = meanCnt > 0 ? meanSum / meanCnt : 0.0;
            } else if (model.lastValue) {
                long ref = collected + acc.m - batch;   // this row's index minus the lag
                if (ref >= 0 && ref < revealed) pred = lastTargets[(int) (ref % batch)];
                else pred = revealed > 0 ? lastTargets[(int) ((revealed - 1) % batch)] : 0.0;
            } else {
                pred = model.predict(x, inst);
            }
            if (!Double.isFinite(pred)) pred = meanCnt > 0 ? meanSum / meanCnt : 0.0;
            // FIMT-DD's leaf models can diverge on unscaled features (NYC: predictions up to
            // 1e8 for targets in [0, 645]); clipping keeps a few such rows from dominating RMSE.
            if (yMin <= yMax) pred = Math.max(yMin, Math.min(yMax, pred));

            // 2. Errors into the cumulative and the current-window accumulators.
            acc.add(pred - yTrue, yTrue);

            // 3. Train on a time step once all its rows are predicted.
            pendingFull.add(x);
            pendingInst.add(inst);
            if ((collected + acc.m) % batch == 0) {  // aligned to the absolute row index, warm-up included
                for (int i = 0; i < pendingFull.size(); i++) {
                    double yt = pendingFull.get(i).classValue();
                    if (yt < yMin) yMin = yt;
                    if (yt > yMax) yMax = yt;
                    lastTargets[(int) (revealed % batch)] = yt;
                    revealed++;
                    if (model.mean) { meanSum += pendingFull.get(i).classValue(); meanCnt++; }
                    else model.train(pendingFull.get(i), pendingInst.get(i));
                }
                pendingFull.clear();
                pendingInst.clear();
            }

            // 4. Close the window.
            acc.closeWindowIfFull(cfg.windowSize);

            if (acc.m % cfg.ramSampleEvery == 0) sizes.sample(model);
        }
    }

    /** S1 for regression: equal-frequency target bins as classes, then G-test + BH-FDR. */
    private static int[] selectByFdrRegression(double[][] wf, double[] wy, int nRows, int d,
                                               double q, int minSamples) {
        final int Q = 10;      // target bins (treated as classes)
        final int B1 = 32;     // equal-width feature bins (Layer-1-style)
        // equal-frequency target edges
        double[] ys = new double[nRows];
        for (int i = 0; i < nRows; i++) ys[i] = wy[i];
        java.util.Arrays.sort(ys);
        double[] edges = new double[Q - 1];
        for (int k = 1; k < Q; k++) edges[k - 1] = ys[(int) ((long) k * nRows / Q)];
        int[] yBin = new int[nRows];
        for (int i = 0; i < nRows; i++) yBin[i] = binOf(wy[i], edges);
        // per-feature min/max
        double[] p = new double[d];
        for (int f = 0; f < d; f++) {
            double mn = Double.POSITIVE_INFINITY, mx = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < nRows; i++) {
                double val = wf[i][f];
                if (!Double.isFinite(val)) continue;
                if (val < mn) mn = val; if (val > mx) mx = val;
            }
            if (!(mx > mn)) { p[f] = 1.0; continue; }
            int[] binTotals = new int[B1];
            int[][] binClass = new int[B1][Q];
            double range = mx - mn;
            for (int i = 0; i < nRows; i++) {
                double val = wf[i][f];
                if (!Double.isFinite(val)) continue;
                int b = (int) ((val - mn) / range * B1);
                if (b >= B1) b = B1 - 1; if (b < 0) b = 0;
                binTotals[b]++; binClass[b][yBin[i]]++;
            }
            p[f] = AdaptiveFeatureCount.gTestPValue(binTotals, binClass, 8, minSamples);
        }
        return AdaptiveFeatureCount.selectByFDR(p, q, 1, d);
    }

    private static int binOf(double v, double[] edges) {
        int b = 0;
        while (b < edges.length && v > edges[b]) b++;
        return b;
    }

    /** Runs every dataset x variant x seed on a thread pool and writes one CSV, sorted by run. */
    public static void main(String[] args) throws Exception {
        Path configPath = args.length > 0 ? Paths.get(args[0])
                : Paths.get("src/main/java/thesis/experiments/master_experiments_regression.json");
        if (!Files.exists(configPath)) throw new RuntimeException("Config not found: " + configPath.toAbsolutePath());
        Cfg cfg = Cfg.load(configPath);
        Files.createDirectories(Paths.get(cfg.outputDir));

        List<WorkItem> work = new ArrayList<>();
        for (DatasetSpec ds : cfg.datasets) {
            if ("arff".equalsIgnoreCase(ds.type) && (ds.path == null || !Files.exists(Paths.get(ds.path)))) {
                System.err.println("[E6] missing ARFF, skip: " + ds.name + " path=" + ds.path);
                continue;
            }
            for (VariantSpec v : cfg.variants)
                for (int seed : cfg.seeds) work.add(new WorkItem(ds, v, seed));
        }
        System.out.printf(Locale.ROOT, "[E6] launching %d runs on %d threads%n", work.size(), cfg.numThreads);

        ConcurrentLinkedQueue<Res> sink = new ConcurrentLinkedQueue<>();
        AtomicInteger done = new AtomicInteger();
        ExecutorService pool = Executors.newFixedThreadPool(cfg.numThreads);
        List<Future<?>> fs = new ArrayList<>();
        for (WorkItem wi : work) {
            fs.add(pool.submit(() -> {
                Res r = runOne(cfg, wi.ds(), wi.v(), wi.seed());
                int k = done.incrementAndGet();
                System.out.printf(Locale.ROOT, "[E6] (%d/%d) %s | %s | seed=%d -> n=%d rmse=%.4f r2=%.4f sel=%d [%s]%n",
                        k, work.size(), r.dataset, r.variant, r.seed, r.instances, r.rmse, r.r2, r.selCount, r.status);
                if ("FAIL".equals(r.status)) System.err.println("   err: " + r.error);
                sink.add(r);
            }));
        }
        for (Future<?> f : fs) { try { f.get(); } catch (Exception e) { e.printStackTrace(); } }
        pool.shutdown(); pool.awaitTermination(120, TimeUnit.SECONDS);

        List<Res> sorted = new ArrayList<>(sink);
        sorted.sort((a, b) -> {
            int c = a.dataset.compareTo(b.dataset); if (c != 0) return c;
            c = a.variant.compareTo(b.variant); if (c != 0) return c;
            return Integer.compare(a.seed, b.seed);
        });
        Path out = Paths.get(cfg.outputDir, cfg.outputFile);
        try (PrintWriter w = new PrintWriter(new FileWriter(out.toFile()))) {
            w.println("block,dataset,variant,model,selector,seed,instances,"
                    + "rmse,mae,r2,rmse_cumulative,mae_cumulative,r2_cumulative,rrse_cumulative,"
                    + "sel_count,peak_mb,ram_hours_gb,throughput,wall_ms,status,error");
            for (Res r : sorted) {
                w.printf(Locale.ROOT, "%s,%s,%s,%s,%s,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.9e,%.2f,%d,%s,%s%n",
                        r.block, r.dataset, r.variant, r.model, r.selector, r.seed, r.instances,
                        r.rmse, r.mae, r.r2, r.rmseCum, r.maeCum, r.r2Cum, r.rrseCum,
                        r.selCount, r.peakMB, r.ramHoursGB, r.throughput, r.wallMs, r.status, r.error);
            }
        }
        long fails = sorted.stream().filter(r -> "FAIL".equals(r.status)).count();
        System.out.printf(Locale.ROOT, "[E6] wrote %s (%d rows, %d failures)%n", out, sorted.size(), fails);
    }

    private RegressionExperimentRunner() {}
}
