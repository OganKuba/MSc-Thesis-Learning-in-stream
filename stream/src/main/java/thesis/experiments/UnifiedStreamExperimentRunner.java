package thesis.experiments;

import thesis.experiments.RunPlan.WorkItem;
import thesis.experiments.config.ExperimentConfig;
import thesis.experiments.output.ResultCsvWriter;
import thesis.experiments.output.RunArtifacts;
import thesis.models.ModelSize;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Runs the E1-E5 matrix (blocks x datasets x variants x seeds) on a thread pool. Each run is an
 * explicit prequential loop: predict, reveal label, update detector and selector, train.
 * Which runs to compute is decided in {@link RunPlan}; a single run is a {@link RunWorker}.
 */
public final class UnifiedStreamExperimentRunner {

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

        List<WorkItem> work = RunPlan.expandWork(cfg);
        if (work.isEmpty()) {
            System.err.println("[Unified] no work after filtering — exiting.");
            return;
        }

        // Blocks are comparison views: a run shared by several blocks is computed once.
        List<List<WorkItem>> groups = new ArrayList<>(RunPlan.groupByRunKey(work).values());
        List<WorkItem> unique = RunPlan.representatives(groups);
        System.out.printf(Locale.ROOT, "[Unified] %d block runs -> %d unique runs (%d shared)%n",
                work.size(), unique.size(), work.size() - unique.size());

        List<RunArtifacts> computed = executeAll(cfg, unique);
        List<RunArtifacts> sorted = sortDeterministically(RunPlan.fanOut(groups, computed));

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

    /** Runs every work item; the result list is in the order of {@code work}. */
    private List<RunArtifacts> executeAll(ExperimentConfig cfg, List<WorkItem> work)
            throws InterruptedException {
        AtomicInteger done = new AtomicInteger();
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
        List<RunArtifacts> results = new ArrayList<>(work.size());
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
                    return ra;
                }));
            }
            for (int i = 0; i < futures.size(); i++) {
                try {
                    results.add(futures.get(i).get());
                } catch (ExecutionException ex) {
                    // RunWorker.call() reports its own failures; this is a failure around it.
                    ex.getCause().printStackTrace();
                    results.add(RunWorker.failed(work.get(i), ex.getCause(), 0));
                }
            }
        } finally {
            pool.shutdown();
            if (!pool.awaitTermination(120, TimeUnit.SECONDS)) pool.shutdownNow();
        }
        long t1 = System.currentTimeMillis();
        System.out.printf(Locale.ROOT, "[Unified] all done in %.1fs%n", (t1 - t0) / 1000.0);
        return results;
    }

    private static List<RunArtifacts> sortDeterministically(List<RunArtifacts> runs) {
        List<RunArtifacts> sorted = new ArrayList<>(runs);
        sorted.sort(ARTIFACT_ORDER);
        return sorted;
    }

    private static final Comparator<RunArtifacts> ARTIFACT_ORDER = Comparator
            .comparing((RunArtifacts a) -> a.result().blockId())
            .thenComparing(a -> a.result().dataset())
            .thenComparing(a -> a.result().variant())
            .thenComparingInt(a -> a.result().seed());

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
}
