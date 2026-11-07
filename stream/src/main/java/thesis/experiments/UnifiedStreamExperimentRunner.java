package thesis.experiments;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.options.OptionHandler;
import moa.streams.InstanceStream;
import thesis.detection.TwoLevelDriftDetector;
import thesis.discretization.PiDDiscretizer;
import thesis.evaluation.metrics.MetricsCollector;
import thesis.experiments.config.ExperimentConfig.Block;
import thesis.experiments.config.ExperimentConfig.DatasetSpec;
import thesis.experiments.config.ExperimentConfig.VariantSpec;
import thesis.experiments.config.ExperimentConfig;
import thesis.experiments.factory.ComponentFactory;
import thesis.experiments.output.ResultCsvWriter;
import thesis.experiments.output.RunArtifacts;
import thesis.experiments.output.RunDetailedRecorder;
import thesis.experiments.output.RunResult;
import thesis.models.FeatureSpace;
import thesis.models.ModelSize;
import thesis.models.ModelWrapper;
import thesis.models.driftaware.DAARFWrapper;
import thesis.models.driftaware.DriftAwareEnsemble;
import thesis.models.driftaware.FeatureImportance;
import thesis.models.driftaware.NativeDriftAwareSRP;
import thesis.selection.FeatureSelector;
import thesis.selection.ranking.FilterRanker;
import thesis.selection.ranking.InformationGainRanker;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Runs the E1-E5 matrix (blocks x datasets x variants x seeds) on a thread pool. Each run is an
 * explicit prequential loop: predict, reveal label, update detector and selector, train.
 */
public final class UnifiedStreamExperimentRunner {

    record WorkItem(Block block, DatasetSpec ds, VariantSpec v, int seed) {}

    public static void main(String[] args) throws Exception {
        Path configPath = args.length > 0
                ? Paths.get(args[0])
                : Paths.get("src/main/java/thesis/experiments/master_experiments_adaptive.json");
        if (!Files.exists(configPath)) {
            throw new RuntimeException("Config not found: " + configPath.toAbsolutePath());
        }
        ExperimentConfig cfg = ExperimentConfig.load(configPath);
        new UnifiedStreamExperimentRunner().run(cfg);
    }

    public void run(ExperimentConfig cfg) throws Exception {
        Files.createDirectories(Paths.get(cfg.outputDir));
        warnIfModelSizeUnavailable();

        List<WorkItem> work = expandWork(cfg);
        if (work.isEmpty()) {
            System.err.println("[Unified] no work after filtering — exiting.");
            return;
        }

        // Blocks are comparison views: a run shared by several blocks is computed once.
        Map<String, List<WorkItem>> byKey = groupByRunKey(work);
        List<WorkItem> unique = new ArrayList<>(byKey.size());
        for (List<WorkItem> group : byKey.values()) unique.add(group.get(0));
        System.out.printf(Locale.ROOT, "[Unified] %d block runs -> %d unique runs (%d shared)%n",
                work.size(), unique.size(), work.size() - unique.size());

        ConcurrentLinkedQueue<RunArtifacts> computed = executeAll(cfg, unique);
        ConcurrentLinkedQueue<RunArtifacts> sink = fanOut(computed, byKey);
        List<RunArtifacts> sorted = sortDeterministically(sink);

        ResultCsvWriter.writeAll(cfg, sorted);
    }

    private static void warnIfModelSizeUnavailable() {
        if (ModelSize.agentAvailable()) return;
        System.err.println("[Unified][WARN] sizeof agent not loaded — ram_hours_gb and peak_mb "
                + "will be NaN for every run.");
        System.err.println("[Unified][WARN] re-launch with: "
                + "-javaagent:<m2>/com/github/fracpete/sizeofag/1.1.0/sizeofag-1.1.0.jar "
                + "(run_experiments.sh does this for you).");
    }

    static List<WorkItem> expandWork(ExperimentConfig cfg) {
        List<WorkItem> work = new ArrayList<>();
        for (Block b : cfg.blocks) {
            for (DatasetSpec ds : b.datasets) {
                if (ds.isArff() && (ds.path == null || !Files.exists(Paths.get(ds.path)))) {
                    if (cfg.skipMissingArff) {
                        System.err.printf("[Unified] missing ARFF, skip: %s [%s] path=%s%n",
                                ds.name, b.id, ds.path);
                        continue;
                    }
                    throw new RuntimeException("ARFF not found: " + ds.path);
                }
                for (VariantSpec v : b.variants) {
                    for (int seed : cfg.seeds) work.add(new WorkItem(b, ds, v, seed));
                }
            }
        }
        return work;
    }

    /**
     * Identity of a run: the resolved variant (defaults filled in) and dataset, without their display
     * names, plus the seed. Runs are deterministic, so equal keys give identical results. The dataset
     * name is replaced by the generator it resolves to, because a synthetic spec without "generator"
     * uses its name as the generator.
     */
    static String runKey(DatasetSpec ds, VariantSpec v, int seed) {
        ObjectMapper m = ExperimentConfig.mapper();
        ObjectNode vn = m.valueToTree(v);
        vn.remove("name");
        ObjectNode dn = m.valueToTree(ds);
        dn.remove("name");
        if (!ds.isArff()) dn.put("generator", ds.generator == null ? ds.name : ds.generator);
        return vn + "|" + dn + "|" + seed;
    }

    static Map<String, List<WorkItem>> groupByRunKey(List<WorkItem> work) {
        Map<String, List<WorkItem>> byKey = new LinkedHashMap<>();
        for (WorkItem wi : work) {
            byKey.computeIfAbsent(runKey(wi.ds(), wi.v(), wi.seed()), k -> new ArrayList<>()).add(wi);
        }
        return byKey;
    }

    /** Copies each computed run to every block (and variant/dataset name) that uses it. */
    private static ConcurrentLinkedQueue<RunArtifacts> fanOut(ConcurrentLinkedQueue<RunArtifacts> computed,
                                                              Map<String, List<WorkItem>> byKey) {
        Map<String, RunArtifacts> byRepresentative = new HashMap<>();
        for (RunArtifacts ra : computed) {
            RunResult r = ra.result();
            byRepresentative.put(r.blockId() + "|" + r.dataset() + "|" + r.variant() + "|" + r.seed(), ra);
        }
        ConcurrentLinkedQueue<RunArtifacts> out = new ConcurrentLinkedQueue<>();
        for (List<WorkItem> group : byKey.values()) {
            WorkItem rep = group.get(0);
            RunArtifacts ra = byRepresentative.get(
                    rep.block().id + "|" + rep.ds().name + "|" + rep.v().name + "|" + rep.seed());
            if (ra == null) continue;
            for (WorkItem wi : group) {
                out.add(wi == rep ? ra : new RunArtifacts(
                        ra.result().relabel(wi.block().id, wi.ds().name, wi.v().name), ra.recorder()));
            }
        }
        return out;
    }

    private ConcurrentLinkedQueue<RunArtifacts> executeAll(ExperimentConfig cfg, List<WorkItem> work)
            throws InterruptedException {
        AtomicInteger done = new AtomicInteger();
        ConcurrentLinkedQueue<RunArtifacts> sink = new ConcurrentLinkedQueue<>();
        long serialCount = work.stream().filter(UnifiedStreamExperimentRunner::usesSharedStateDetector).count();
        if (serialCount > 0) {
            System.out.printf(Locale.ROOT,
                    "[Unified][WARN] %d run(s) use HDDM_W and will be serialised — MOA's "
                            + "HDDM_W_Test keeps its counters in STATIC fields, so concurrent "
                            + "detectors overwrite each other%n", serialCount);
        }
        long t0 = System.currentTimeMillis();
        System.out.printf(Locale.ROOT, "[Unified] launching %d runs on %d threads%n",
                work.size(), cfg.numThreads);

        ExecutorService pool = Executors.newFixedThreadPool(cfg.numThreads, r -> {
            Thread t = new Thread(r, "exp-worker");
            t.setDaemon(false);
            return t;
        });
        List<Future<RunArtifacts>> futures = new ArrayList<>(work.size());
        try {
            for (WorkItem wi : work) {
                final boolean serialise = usesSharedStateDetector(wi);
                futures.add(pool.submit(() -> {
                    RunArtifacts ra = serialise
                            ? runSerialised(cfg, wi)
                            : new RunWorker(cfg, wi).call();
                    int k = done.incrementAndGet();
                    System.out.printf(Locale.ROOT,
                            "[Unified] (%d/%d) %s | %s | %s | seed=%d → n=%d k=%.4f acc=%.4f thr=%.0f/s [%s]%n",
                            k, work.size(), wi.block().id, wi.ds().name, wi.v().name, wi.seed(),
                            ra.result().instances(), ra.result().kappa(), ra.result().accuracy(),
                            ra.result().throughput(), ra.result().status());
                    sink.add(ra);
                    return ra;
                }));
            }
            for (Future<RunArtifacts> f : futures) {
                try { f.get(); }
                catch (ExecutionException ex) { ex.printStackTrace(); }
            }
        } finally {
            pool.shutdown();
            if (!pool.awaitTermination(120, TimeUnit.SECONDS)) pool.shutdownNow();
        }
        long t1 = System.currentTimeMillis();
        System.out.printf(Locale.ROOT, "[Unified] all done in %.1fs%n", (t1 - t0) / 1000.0);
        return sink;
    }

    private static List<RunArtifacts> sortDeterministically(ConcurrentLinkedQueue<RunArtifacts> sink) {
        List<RunArtifacts> sorted = new ArrayList<>(sink);
        sorted.sort(ARTIFACT_ORDER);
        return sorted;
    }

    private static final Comparator<RunArtifacts> ARTIFACT_ORDER = Comparator
            .comparing((RunArtifacts a) -> a.result().blockId())
            .thenComparing(a -> a.result().dataset())
            .thenComparing(a -> a.result().variant())
            .thenComparingInt(a -> a.result().seed());

    private static final class RunWorker {
        private final ExperimentConfig cfg;
        private final WorkItem wi;
        private final long t0;

        private InstanceStream stream;
        private InstancesHeader header;
        private FeatureSpace space;
        private int numFeatures;
        private int numClasses;
        private double[][] warmupWindow;
        private int[] warmupLabels;
        private int warmupCollected;

        private FeatureSelector selector;
        private FeatureImportance importance;
        private PiDDiscretizer fullRankingPid;
        private FilterRanker fullRanker;
        private ModelWrapper model;
        private TwoLevelDriftDetector detector;
        private MetricsCollector metrics;
        private RunDetailedRecorder recorder;
        private boolean selectorDrivesModel = true;

        RunWorker(ExperimentConfig cfg, WorkItem wi) {
            this.cfg = cfg;
            this.wi = wi;
            this.t0 = System.currentTimeMillis();
        }

        RunArtifacts call() {
            try {
                openStream();
                collectWarmup();
                buildComponents();
                attachRecorder();
                long n = runPrequentialLoop();
                recorder.finalizeAtEnd(n, metrics);
                return new RunArtifacts(buildSuccessResult(n), recorder);
            } catch (Throwable t) {
                long wall = System.currentTimeMillis() - t0;
                return new RunArtifacts(buildFailResult(t, wall), null);
            }
        }

        private void openStream() {
            stream = ComponentFactory.buildStream(wi.ds(), wi.seed());
            if (stream instanceof OptionHandler h) h.prepareForUse();
            header = stream.getHeader();
            numFeatures = header.numAttributes() - 1;
            numClasses  = header.numClasses();
            if (numFeatures < 1) throw new IllegalStateException("numFeatures < 1");
            if (numClasses  < 2) throw new IllegalStateException("numClasses < 2");
            space = new FeatureSpace(header);
        }

        private void collectWarmup() {
            int collected = 0;
            warmupWindow = new double[cfg.warmup][];
            warmupLabels = new int[cfg.warmup];
            while (collected < cfg.warmup && stream.hasMoreInstances()) {
                Instance x = stream.nextInstance().getData();
                warmupWindow[collected] = space.extractFeatures(x);
                warmupLabels[collected] = (int) x.classValue();
                collected++;
            }
            if (collected == 0) throw new IllegalStateException("no instances during warmup");
            if (collected < cfg.warmup) {
                warmupWindow = Arrays.copyOf(warmupWindow, collected);
                warmupLabels = Arrays.copyOf(warmupLabels, collected);
            }
            this.warmupCollected = collected;
        }

        private void buildComponents() {
            selector = ComponentFactory.buildSelector(wi.v(), numFeatures, numClasses);
            selector.initialize(warmupWindow, warmupLabels);
            importance = new FeatureImportance(numFeatures, wi.v().w1, 0.3, 1e-6);
            buildFullFeatureRankerFromWarmup();
            model = ComponentFactory.buildModel(wi.v(), selector, header, numClasses, wi.seed(), importance,
                    wi.ds().persistenceLag);
            detector = ComponentFactory.buildDetector(wi.v(), numFeatures);
            metrics = new MetricsCollector(numClasses, cfg.windowSize, cfg.ramSampleEvery, wi.ds().persistenceLag);
            metrics.setModelSizeSupplier(model::modelByteSize);
            selectorDrivesModel = !(model instanceof DriftAwareEnsemble);
        }

        /** Full-feature IG ranker feeding FeatureImportance (independent of the selector). */
        private void buildFullFeatureRankerFromWarmup() {
            fullRankingPid = ComponentFactory.newPid(numFeatures, numClasses, wi.v().pidB2);
            fullRanker = new InformationGainRanker(numFeatures, fullRankingPid.getB2(), numClasses);
            for (int i = 0; i < warmupWindow.length; i++) {
                if (!rowAllFinite(warmupWindow[i])) continue;
                fullRankingPid.update(warmupWindow[i], warmupLabels[i]);
            }
            if (!fullRankingPid.isReady()) return;
            for (int i = 0; i < warmupWindow.length; i++) {
                if (!rowAllFinite(warmupWindow[i])) continue;
                fullRanker.update(fullRankingPid.discretizeAll(warmupWindow[i]), warmupLabels[i]);
            }
            if (fullRanker.isReady()) {
                importance.update(fullRanker.getFeatureScores(), new double[numFeatures]);
            }
        }

        private void attachRecorder() {
            recorder = new RunDetailedRecorder(
                    wi.block().id, wi.ds().name, wi.v().name, wi.v().model, wi.v().selector, wi.v().detector,
                    wi.seed(), numFeatures, cfg.windowSize);
            recorder.onInitialSelection(warmupCollected, model.getCurrentSelection());
            recorder.onImportanceSnapshot(warmupCollected, importance.getImportance(),
                    model.getCurrentSelection(), Set.of());

            if (model instanceof NativeDriftAwareSRP da) {
                da.setDriftListener(ev -> recorder.onDASRPEvent(ev.instanceIdx(), ev.summary()));
            }
        }

        /** A predicted row waiting for its label. */
        private record Pending(Instance x, double[] feats, int yTrue, int yHat, long predictNanos) {}

        private long labeled;
        private DAARFWrapper daArf;
        private DAARFWrapper.Counters daArfPrev;

        /**
         * Prequential loop with delayed labels: every row is predicted on arrival; labels of a time step
         * (labelBatch rows) are revealed together once all its rows are predicted. labelBatch = 1 is plain
         * test-then-train.
         */
        private long runPrequentialLoop() {
            long effMax = effectiveMaxInstances(cfg, wi.ds());
            int batch = Math.max(1, wi.ds().labelBatch);
            daArf = (model instanceof DAARFWrapper d) ? d : null;
            daArfPrev = daArf == null ? null : daArf.counters();
            labeled = warmupCollected;

            List<Pending> pending = new ArrayList<>(batch);
            long n = warmupCollected;
            while (stream.hasMoreInstances() && n < effMax) {
                Instance x = stream.nextInstance().getData();
                double[] feats = space.extractFeatures(x);
                long predictStart = System.nanoTime();
                int yHat = model.predict(x);
                long predictNanos = System.nanoTime() - predictStart;
                pending.add(new Pending(x, feats, (int) x.classValue(), yHat, predictNanos));
                n++;
                // Steps are aligned to the absolute row index (warm-up included), so a step never spans two time units.
                if (n % batch == 0) {
                    for (Pending p : pending) learnFromLabel(p);
                    pending.clear();
                }
            }
            for (Pending p : pending) learnFromLabel(p);
            return n;
        }

        /** Everything that needs the true label: rankers, detector, selector, model, metrics, recorder. */
        private void learnFromLabel(Pending p) {
            updateFullFeatureRanker(p.feats(), p.yTrue());

            long stepStart = System.nanoTime();
            double err = (p.yHat() == p.yTrue()) ? 0.0 : 1.0;
            detector.update(err, p.feats());
            boolean alarm = detector.isGlobalDriftDetected();
            Set<Integer> drifting = alarm ? detector.getDriftingFeatureIndices() : Set.of();
            if (alarm) updateFeatureImportanceFromDetector();
            selector.update(p.feats(), p.yTrue(), alarm, drifting);
            model.train(p.x(), p.yTrue(), alarm, drifting);
            long stepNanos = p.predictNanos() + (System.nanoTime() - stepStart);

            metrics.update(p.yTrue(), p.yHat(), p.predictNanos(), stepNanos);
            if (alarm) metrics.onDriftAlarm();
            labeled++;

            recorder.onInstance(labeled, p.yTrue(), p.yHat(),
                    model.getCurrentSelection(), alarm, drifting, metrics,
                    selector.lastSelectionTrigger(), selectorDrivesModel);
            if (alarm) {
                recorder.onImportanceSnapshot(labeled, importance.getImportance(),
                        selector.getCurrentSelection(), drifting);
            }
            if (daArf != null) {
                DAARFWrapper.Counters cur = daArf.counters();
                if (!cur.equals(daArfPrev)) {
                    recorder.onDAARFEvent(labeled, cur.minus(daArfPrev));
                    daArfPrev = cur;
                }
            }
        }

        private void updateFullFeatureRanker(double[] feats, int classLabel) {
            if (fullRankingPid == null || fullRanker == null) return;
            if (feats == null || feats.length != numFeatures || !rowAllFinite(feats)) return;
            fullRankingPid.update(feats, classLabel);
            if (fullRankingPid.isReady()) {
                fullRanker.update(fullRankingPid.discretizeAll(feats), classLabel);
            }
        }

        private void updateFeatureImportanceFromDetector() {
            if (importance == null || fullRanker == null || !fullRanker.isReady()) return;
            double[] scores = fullRanker.getFeatureScores();
            if (scores == null || scores.length != numFeatures) return;
            double[] p = detector == null ? null : detector.getLastPValues();
            double[] ksProxy = invertPValues(p, numFeatures);
            importance.update(scores, ksProxy);
        }

        private static boolean rowAllFinite(double[] row) {
            if (row == null) return false;
            for (double v : row) if (!Double.isFinite(v)) return false;
            return true;
        }

        private RunResult buildSuccessResult(long n) {
            MetricsCollector.Snapshot snap = metrics.snapshot();
            long wall = System.currentTimeMillis() - t0;
            double secs = wall / 1000.0;
            double thr = secs > 0.0 ? (double) n / secs : 0.0;
            double stepThr = snap.avgStepMicros() > 0.0 ? 1_000_000.0 / snap.avgStepMicros() : 0.0;
            long extKeep = 0, extFull = 0;
            long daKept = 0, daSurg = 0, daFull = 0, daNoRep = 0;
            if (model instanceof DAARFWrapper d) {
                extKeep = d.getExtKeepCount();
                extFull = d.getExtFullCount();
            } else if (model instanceof NativeDriftAwareSRP d) {
                daKept = d.getTotalKept();
                daSurg = d.getTotalSurgical();
                daFull = d.getTotalFull();
                daNoRep = d.getTotalNoReplacement();
            }
            return new RunResult(wi.block().id, wi.ds().name, wi.v().name, wi.v().model,
                    wi.v().selector, wi.v().detector, wi.seed(), n,
                    snap.accuracyWindow(), snap.kappa(), snap.kappaCumulative(),
                    snap.accuracyOverall(), snap.kappaTemporal(),
                    snap.driftCount(),
                    snap.ramHoursGB(), snap.peakMB(), thr, stepThr, wall,
                    extKeep, extFull, daKept, daSurg, daFull, daNoRep,
                    "OK", null);
        }

        private RunResult buildFailResult(Throwable t, long wall) {
            return new RunResult(wi.block().id, wi.ds().name, wi.v().name, wi.v().model,
                    wi.v().selector, wi.v().detector, wi.seed(), 0,
                    Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, 0,
                    0.0, 0.0, 0.0, 0.0, wall,
                    0, 0, 0, 0, 0, 0,
                    "FAIL", t.toString());
        }
    }

    private static long effectiveMaxInstances(ExperimentConfig cfg, DatasetSpec ds) {
        if (ds.maxInstances > 0) return ds.maxInstances;
        if (ds.isArff() && cfg.realDatasetsReadAll) return Long.MAX_VALUE;
        return cfg.defaultMaxInstances;
    }

    /** MOA's HDDM_W_Test keeps counters in static fields, so HDDM_W runs are serialised. */
    private static final Object SHARED_DETECTOR_LOCK = new Object();

    private static boolean usesSharedStateDetector(WorkItem wi) {
        String d = wi.v().detector == null ? "" : wi.v().detector.toUpperCase(Locale.ROOT);
        return d.contains("HDDM_W");
    }

    private static RunArtifacts runSerialised(ExperimentConfig cfg, WorkItem wi) throws Exception {
        synchronized (SHARED_DETECTOR_LOCK) {
            return new RunWorker(cfg, wi).call();
        }
    }

    /** Level-2 KS p-values mapped to a [0,1] drift-strength proxy (1 - p). */
    private static double[] invertPValues(double[] pValues, int expectedLength) {
        double[] out = new double[expectedLength];
        if (pValues == null || pValues.length != expectedLength) return out;
        for (int i = 0; i < expectedLength; i++) {
            double p = pValues[i];
            if (!Double.isFinite(p)) p = 1.0;
            if (p < 0.0) p = 0.0;
            if (p > 1.0) p = 1.0;
            out[i] = 1.0 - p;
        }
        return out;
    }
}
