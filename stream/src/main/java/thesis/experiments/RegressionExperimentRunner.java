package thesis.experiments;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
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
import thesis.selection.AdaptiveFeatureCount;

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
 * E6 — regression external-validity experiment. Self-contained: it does not touch the
 * classification pipeline (E1-E5). Native MOA regressors (FIMTDD, ARF-Reg, SRP-Reg) plus a
 * running-mean baseline are run prequentially on two synthetic drifting-hyperplane regression
 * streams and two real streams re-cast to a continuous target. One variant (ARF-Reg+S1) reuses
 * the thesis's data-driven feature-count rule (G-test -> BH-FDR) with the target discretised into
 * equal-frequency bins, to show the count mechanism transfers to regression.
 *
 * Metrics are computed here (prequential test-then-train): RMSE, MAE, R^2 and RRSE, both windowed
 * and cumulative. R^2 = 1 - SSE_model / SSE_mean; RRSE = sqrt(SSE_model / SSE_mean).
 */
public final class RegressionExperimentRunner {

    // ---- configuration ----
    static final class DatasetSpec {
        String name, type, path;
        int d = 10, driftFeatures = 0, n = 100_000;
        double speed = 0.0, sigma = 0.05;
        long maxInstances = -1;
    }
    static final class VariantSpec {
        String name, model, selector = "NONE";
        int ensembleSize = 10;
        double countFdrQ = 0.10;
        int countMinSamples = 200;
    }
    static final class Cfg {
        String outputDir = "results_regression";
        String blockId = "E6";
        String outputFile = "E6_regression.csv";
        int warmup = 1500, windowSize = 1000, numThreads = 8, ramSampleEvery = 500;
        long defaultMaxInstances = 100_000;
        List<Integer> seeds = new ArrayList<>();
        List<DatasetSpec> datasets = new ArrayList<>();
        List<VariantSpec> variants = new ArrayList<>();

        static Cfg load(Path p) throws Exception {
            JsonNode r = new ObjectMapper().readTree(p.toFile());
            Cfg c = new Cfg();
            c.outputDir = r.path("output_dir").asText(c.outputDir);
            c.blockId = r.path("block_id").asText(c.blockId);
            c.outputFile = r.path("output_file").asText(c.outputFile);
            c.warmup = r.path("warmup").asInt(c.warmup);
            c.windowSize = r.path("window_size").asInt(c.windowSize);
            c.numThreads = r.path("num_threads").asInt(c.numThreads);
            c.ramSampleEvery = r.path("ram_sample_every").asInt(c.ramSampleEvery);
            c.defaultMaxInstances = r.path("default_max_instances").asLong(c.defaultMaxInstances);
            r.path("seeds").forEach(n -> c.seeds.add(n.asInt()));
            if (c.seeds.isEmpty()) c.seeds.addAll(List.of(1, 2, 3, 4, 5));
            for (JsonNode dj : r.path("datasets")) {
                DatasetSpec d = new DatasetSpec();
                d.name = dj.path("name").asText();
                d.type = dj.path("type").asText("arff");
                d.path = dj.path("path").asText(null);
                d.d = dj.path("d").asInt(d.d);
                d.driftFeatures = dj.path("drift_features").asInt(d.driftFeatures);
                d.n = dj.path("n").asInt(d.n);
                d.speed = dj.path("speed").asDouble(d.speed);
                d.sigma = dj.path("sigma").asDouble(d.sigma);
                d.maxInstances = dj.path("max_instances").asLong(d.maxInstances);
                c.datasets.add(d);
            }
            for (JsonNode vj : r.path("variants")) {
                VariantSpec v = new VariantSpec();
                v.name = vj.path("name").asText();
                v.model = vj.path("model").asText();
                v.selector = vj.path("selector").asText(v.selector);
                v.ensembleSize = vj.path("ensemble_size").asInt(v.ensembleSize);
                v.countFdrQ = vj.path("count_fdr_q").asDouble(v.countFdrQ);
                v.countMinSamples = vj.path("count_min_samples").asInt(v.countMinSamples);
                c.variants.add(v);
            }
            return c;
        }
    }

    // ---- result ----
    static final class Res {
        String block, dataset, variant, model, selector; int seed; long instances;
        double rmse, mae, r2, rmseCum, maeCum, r2Cum, rrseCum;
        double peakMB, ramHoursGB, throughput; long wallMs; int selCount;
        String status = "OK", error = "";
    }

    // ---- unified stream ----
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

    // ---- model construction ----
    private static Classifier buildRegressor(VariantSpec v, int seed) throws Exception {
        String cli;
        switch (v.model.toUpperCase(Locale.ROOT)) {
            case "FIMTDD":   cli = "trees.FIMTDD"; break;
            case "ARF_REG":  cli = "meta.AdaptiveRandomForestRegressor -s " + v.ensembleSize; break;
            case "SRP_REG":  cli = "meta.StreamingRandomPatches -l (trees.ARFFIMTDD) -s " + v.ensembleSize; break;
            default: throw new IllegalArgumentException("unknown model: " + v.model);
        }
        return (Classifier) ClassOption.cliStringToObject(cli, Classifier.class, null);
    }

    /**
     * Random Patches for regression, hand-rolled because MOA 2024.07's StreamingRandomPatches only
     * exposes classification voting (its getVotesForInstance returns class-vote counts, not a
     * regression value). Each member is an FIMT-DD trained on a fixed random feature subspace with
     * Poisson($\lambda$) online bagging; the ensemble prediction is the mean of the members'
     * predictions --- the same subspace-plus-bagging mechanism SRP uses, aggregated for a continuous
     * target.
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
                Classifier c = (Classifier) ClassOption.cliStringToObject("trees.FIMTDD", Classifier.class, null);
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

    // ---- one run ----
    static Res runOne(Cfg cfg, DatasetSpec ds, VariantSpec v, int seed) {
        Res res = new Res();
        res.block = cfg.blockId; res.dataset = ds.name; res.variant = v.name;
        res.model = v.model; res.selector = v.selector; res.seed = seed;
        long t0 = System.currentTimeMillis();
        try {
            RegStream stream = openStream(ds, seed);
            InstancesHeader fullHeader = stream.header();
            int d = fullHeader.numAttributes() - 1;

            // warm-up buffer (consumed, not trained on — mirrors the E1-E5 protocol)
            int warm = cfg.warmup;
            double[][] wf = new double[warm][]; double[] wy = new double[warm];
            FeatureSpace space = new FeatureSpace(fullHeader);
            int collected = 0;
            while (collected < warm && stream.hasNext()) {
                Instance x = stream.next();
                wf[collected] = space.extractFeatures(x);
                wy[collected] = x.classValue();
                collected++;
            }

            // optional static S1 selection (data-driven count via G-test -> BH-FDR)
            boolean useS1 = "S1".equalsIgnoreCase(v.selector);
            int[] selection = null; InstancesHeader header = fullHeader;
            if (useS1) {
                selection = selectByFdrRegression(wf, wy, collected, d, v.countFdrQ, v.countMinSamples);
                header = FilteredHeaderBuilder.build(space, selection, "-reg-s1");
            }
            res.selCount = useS1 ? selection.length : d;

            boolean meanBaseline = "MEAN_REG".equalsIgnoreCase(v.model);
            boolean srpReg = "SRP_REG".equalsIgnoreCase(v.model);
            Classifier clf = null;
            SrpRegEnsemble srp = null;
            if (srpReg) {
                srp = new SrpRegEnsemble(fullHeader, space, v.ensembleSize, 0.6, 6.0, seed);
            } else if (!meanBaseline) {
                clf = buildRegressor(v, seed);
                clf.setModelContext(header);
                clf.prepareForUse();
            }

            long maxN = ds.maxInstances > 0 ? ds.maxInstances : cfg.defaultMaxInstances;
            // metric accumulators
            double seCum = 0, aeCum = 0, sy = 0, syy = 0; long m = 0;
            double seW = 0, aeW = 0, syW = 0, syyW = 0; long mw = 0;
            double lastRmse = Double.NaN, lastMae = Double.NaN, lastR2 = Double.NaN;
            // running-mean baseline predictor state
            double meanSum = 0; long meanCnt = 0;
            // resource sampling
            double byteSum = 0; long byteCnt = 0, peakBytes = 0;

            while (stream.hasNext() && m < maxN) {
                Instance x = stream.next();
                double yTrue = x.classValue();
                Instance inst = useS1
                        ? FilteredHeaderBuilder.filteredInstance(x, space, selection, header)
                        : x;
                double pred;
                if (meanBaseline) {
                    pred = meanCnt > 0 ? meanSum / meanCnt : 0.0;
                } else if (srpReg) {
                    pred = srp.predict(x);
                } else {
                    double[] votes = clf.getVotesForInstance(inst);
                    pred = (votes != null && votes.length > 0) ? votes[0] : 0.0;
                }
                if (!Double.isFinite(pred)) pred = meanCnt > 0 ? meanSum / meanCnt : 0.0;

                double e = pred - yTrue;
                seCum += e * e; aeCum += Math.abs(e); sy += yTrue; syy += yTrue * yTrue; m++;
                seW += e * e; aeW += Math.abs(e); syW += yTrue; syyW += yTrue * yTrue; mw++;

                if (meanBaseline) { meanSum += yTrue; meanCnt++; }
                else if (srpReg) srp.train(x);
                else clf.trainOnInstance(inst);

                if (mw >= cfg.windowSize) {
                    double denom = syyW - syW * syW / mw;
                    lastRmse = Math.sqrt(seW / mw);
                    lastMae = aeW / mw;
                    lastR2 = denom > 0 ? 1.0 - seW / denom : Double.NaN;
                    seW = aeW = syW = syyW = 0; mw = 0;
                }

                if (m % cfg.ramSampleEvery == 0) {
                    long b = -1;
                    if (srpReg) b = srp.byteSize();
                    else if (!meanBaseline && clf instanceof MOAObject) b = ModelSize.of((MOAObject) clf);
                    if (b >= 0) { byteSum += b; byteCnt++; if (b > peakBytes) peakBytes = b; }
                }
            }

            res.instances = m;
            res.rmse = lastRmse; res.mae = lastMae; res.r2 = lastR2;
            res.rmseCum = Math.sqrt(seCum / Math.max(1, m));
            res.maeCum = aeCum / Math.max(1, m);
            double denomCum = syy - sy * sy / Math.max(1, m);
            res.r2Cum = denomCum > 0 ? 1.0 - seCum / denomCum : Double.NaN;
            res.rrseCum = denomCum > 0 ? Math.sqrt(seCum / denomCum) : Double.NaN;
            res.wallMs = System.currentTimeMillis() - t0;
            double wallH = res.wallMs / 3_600_000.0;
            res.peakMB = peakBytes / 1e6;
            res.ramHoursGB = byteCnt > 0 ? (byteSum / byteCnt) / 1e9 * wallH : 0.0;
            res.throughput = res.wallMs > 0 ? m / (res.wallMs / 1000.0) : 0.0;
            return res;
        } catch (Throwable t) {
            res.status = "FAIL";
            res.error = String.valueOf(t).replace(',', ';').replace('\n', ' ');
            res.wallMs = System.currentTimeMillis() - t0;
            return res;
        }
    }

    /** S1 feature count for regression: discretise the target into equal-frequency bins, then
     *  reuse the classification G-test -> BH-FDR machinery on Layer-1-style equal-width feature bins. */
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

    public static void main(String[] args) throws Exception {
        Path configPath = args.length > 0 ? Paths.get(args[0])
                : Paths.get("src/main/java/thesis/experiments/master_experiments_regression.json");
        if (!Files.exists(configPath)) throw new RuntimeException("Config not found: " + configPath.toAbsolutePath());
        Cfg cfg = Cfg.load(configPath);
        Files.createDirectories(Paths.get(cfg.outputDir));

        List<int[]> ignore = new ArrayList<>();
        List<Object[]> work = new ArrayList<>();
        for (DatasetSpec ds : cfg.datasets) {
            if ("arff".equalsIgnoreCase(ds.type) && (ds.path == null || !Files.exists(Paths.get(ds.path)))) {
                System.err.println("[E6] missing ARFF, skip: " + ds.name + " path=" + ds.path);
                continue;
            }
            for (VariantSpec v : cfg.variants)
                for (int seed : cfg.seeds) work.add(new Object[]{ds, v, seed});
        }
        System.out.printf(Locale.ROOT, "[E6] launching %d runs on %d threads%n", work.size(), cfg.numThreads);

        ConcurrentLinkedQueue<Res> sink = new ConcurrentLinkedQueue<>();
        AtomicInteger done = new AtomicInteger();
        ExecutorService pool = Executors.newFixedThreadPool(cfg.numThreads);
        List<Future<?>> fs = new ArrayList<>();
        for (Object[] wi : work) {
            fs.add(pool.submit(() -> {
                Res r = runOne(cfg, (DatasetSpec) wi[0], (VariantSpec) wi[1], (Integer) wi[2]);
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
