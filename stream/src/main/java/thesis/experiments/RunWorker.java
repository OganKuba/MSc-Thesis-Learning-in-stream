package thesis.experiments;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.streams.InstanceStream;
import thesis.detection.TwoLevelDriftDetector;
import thesis.discretization.PiDDiscretizer;
import thesis.evaluation.metrics.MetricsCollector;
import thesis.experiments.RunPlan.WorkItem;
import thesis.experiments.config.ExperimentConfig;
import thesis.experiments.config.ExperimentConfig.DatasetSpec;
import thesis.experiments.factory.ComponentFactory;
import thesis.experiments.output.RunArtifacts;
import thesis.experiments.output.RunDetailedRecorder;
import thesis.experiments.output.RunResult;
import thesis.models.FeatureSpace;
import thesis.models.ModelWrapper;
import thesis.models.driftaware.DAARFWrapper;
import thesis.models.driftaware.DriftAwareEnsemble;
import thesis.models.driftaware.FeatureImportance;
import thesis.models.driftaware.NativeDriftAwareSRP;
import thesis.selection.FeatureSelector;
import thesis.selection.ranking.FilterRanker;
import thesis.selection.ranking.InformationGainRanker;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

/**
 * One run (dataset x variant x seed): opens the stream, fills the warm-up window, builds the
 * selector, model and detector, then runs the prequential loop and returns its result.
 */
final class RunWorker {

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
    /** False for DA ensembles, which ignore the selector and pick their own subspaces. */
    private boolean selectorDrivesModel = true;

    RunWorker(ExperimentConfig cfg, WorkItem wi) {
        this.cfg = cfg;
        this.wi = wi;
        this.t0 = System.currentTimeMillis();
    }

    /** Runs to the end of the stream; any exception becomes a FAIL result instead of propagating. */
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
            return failed(wi, t, wall);
        }
    }

    private void openStream() {
        stream = ComponentFactory.buildStream(wi.ds(), wi.seed()); // already prepared
        header = stream.getHeader();
        numFeatures = header.numAttributes() - 1;
        numClasses  = header.numClasses();
        if (numFeatures < 1) throw new IllegalStateException("numFeatures < 1");
        if (numClasses  < 2) throw new IllegalStateException("numClasses < 2");
        space = new FeatureSpace(header);
    }

    /** Reads the warm-up rows; they train the selector and rankers but are never predicted. */
    private void collectWarmup() {
        int size = warmupSize(cfg.warmup, wi.ds().labelBatch);
        int collected = 0;
        warmupWindow = new double[size][];
        warmupLabels = new int[size];
        while (collected < size && stream.hasMoreInstances()) {
            Instance x = stream.nextInstance().getData();
            warmupWindow[collected] = space.extractFeatures(x);
            warmupLabels[collected] = (int) x.classValue();
            collected++;
        }
        if (collected == 0) throw new IllegalStateException("no instances during warmup");
        if (collected < size) {
            warmupWindow = Arrays.copyOf(warmupWindow, collected);
            warmupLabels = Arrays.copyOf(warmupLabels, collected);
        }
        this.warmupCollected = collected;
    }

    /**
     * Builds the selector (trained on the warm-up), the importance, the model, the detector and
     * the metrics. The importance is built for every model; only DA-*-AB/ABC read it.
     */
    private void buildComponents() {
        selector = ComponentFactory.buildSelector(wi.v(), numFeatures, numClasses);
        selector.initialize(warmupWindow, warmupLabels);
        importance = new FeatureImportance(numFeatures, wi.v().w1, wi.v().w2, 1e-6);
        buildFullFeatureRankerFromWarmup();
        model = ComponentFactory.buildModel(wi.v(), selector, header, numClasses, wi.seed(), importance,
                wi.ds().persistenceLag);
        detector = ComponentFactory.buildDetector(wi.v(), numFeatures);
        metrics = new MetricsCollector(numClasses, cfg.windowSize, cfg.ramSampleEvery, wi.ds().persistenceLag);
        metrics.setModelSizeSupplier(model::modelByteSize);
        selectorDrivesModel = !(model instanceof DriftAwareEnsemble);
    }

    /**
     * Full-feature IG ranker feeding FeatureImportance (independent of the selector). It sees
     * every labelled row and is never reset, so IG covers the whole stream so far.
     */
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
        recorder = new RunDetailedRecorder(numFeatures, cfg.windowSize);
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

        // 1. Detector, importance, selector and model see the row in this order (timed as a step).
        long stepStart = System.nanoTime();
        double err = (p.yHat() == p.yTrue()) ? 0.0 : 1.0;
        detector.update(err, p.feats());
        boolean alarm = detector.isGlobalDriftDetected();
        Set<Integer> drifting = alarm ? detector.getDriftingFeatureIndices() : Set.of();
        if (alarm) updateFeatureImportanceFromDetector();
        selector.update(p.feats(), p.yTrue(), alarm, drifting);
        model.train(p.x(), p.yTrue(), alarm, drifting);
        long stepNanos = p.predictNanos() + (System.nanoTime() - stepStart);

        // 2. Metrics and the detailed log.
        metrics.update(p.yTrue(), p.yHat(), p.predictNanos(), stepNanos);
        if (alarm) metrics.onDriftAlarm();
        labeled++;

        recorder.onInstance(labeled, p.yTrue(), p.yHat(),
                model.getCurrentSelection(), alarm, drifting, metrics,
                selector.lastSelectionTrigger(), selectorDrivesModel);
        if (alarm) {
            // DA ensembles ignore the selector; their selection is the union of member subspaces.
            recorder.onImportanceSnapshot(labeled, importance.getImportance(),
                    selectorDrivesModel ? selector.getCurrentSelection() : model.getCurrentSelection(),
                    drifting);
        }
        if (daArf != null) {
            DAARFWrapper.Counters cur = daArf.counters();
            if (!cur.equals(daArfPrev)) {
                recorder.onDAARFEvent(labeled, cur.minus(daArfPrev));
                daArfPrev = cur;
            }
        }
    }

    /** Adds a labelled row to the full-feature ranker; rows with non-finite values are skipped. */
    private void updateFullFeatureRanker(double[] feats, int classLabel) {
        if (fullRankingPid == null || fullRanker == null) return;
        if (feats == null || feats.length != numFeatures || !rowAllFinite(feats)) return;
        fullRankingPid.update(feats, classLabel);
        if (fullRankingPid.isReady()) {
            fullRanker.update(fullRankingPid.discretizeAll(feats), classLabel);
        }
    }

    /** On a global alarm: importance from the current IG and the alarm's KS p-values (as 1 - p). */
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

    /** Final metrics; throughput counts all rows, warm-up included, over the run's wall time. */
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
            daSurg = d.getExtSurgicalCount();
            daNoRep = d.getExtNoReplacementCount();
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

    /** A FAIL result for {@code wi}; also used by the runner if a run's task dies outside {@link #call()}. */
    static RunArtifacts failed(WorkItem wi, Throwable t, long wall) {
        return new RunArtifacts(failResult(wi, t, wall), null);
    }

    private static RunResult failResult(WorkItem wi, Throwable t, long wall) {
        return new RunResult(wi.block().id, wi.ds().name, wi.v().name, wi.v().model,
                wi.v().selector, wi.v().detector, wi.seed(), 0,
                Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, 0,
                0.0, 0.0, 0.0, 0.0, wall,
                0, 0, 0, 0, 0, 0,
                "FAIL", t.toString());
    }

    /**
     * The warm-up ends on a time-step boundary: it is rounded down to a multiple of label_batch
     * (at least one step), so no step has some labels in the warm-up and the rest predicted.
     */
    static int warmupSize(int warmup, int labelBatch) {
        int batch = Math.max(1, labelBatch);
        return Math.max(batch, warmup - warmup % batch);
    }

    /** Row cap: the dataset's max_instances, else all rows for ARFF files, else the config default. */
    private static long effectiveMaxInstances(ExperimentConfig cfg, DatasetSpec ds) {
        if (ds.maxInstances > 0) return ds.maxInstances;
        if (ds.isArff() && cfg.realDatasetsReadAll) return Long.MAX_VALUE;
        return cfg.defaultMaxInstances;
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
