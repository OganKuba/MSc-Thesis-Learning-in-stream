package thesis.experiments;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.streams.InstanceStream;
import thesis.detection.TwoLevelDriftDetector;
import thesis.metrics.MetricsCollector;
import thesis.experiments.RunPlan.WorkItem;
import thesis.experiments.ExperimentConfig.DatasetSpec;
import thesis.experiments.output.RunArtifacts;
import thesis.experiments.output.RunDetailedRecorder;
import thesis.experiments.output.RunResult;
import thesis.stream.SyntheticStreamFactory;
import thesis.models.FeatureSpace;
import thesis.models.ModelSize;
import thesis.models.ModelWrapper;
import thesis.models.baseline.FilteredModelWrapper;
import thesis.models.driftaware.DAARFWrapper;
import thesis.models.driftaware.DriftActionSummary;
import thesis.models.driftaware.DriftAwareEnsemble;
import thesis.models.driftaware.FeatureImportance;
import thesis.models.driftaware.NativeDriftAwareSRP;
import thesis.selection.FeatureSelector;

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
    private FullFeatureImportance fullImportance;
    private ModelWrapper model;
    private TwoLevelDriftDetector detector;
    private MetricsCollector metrics;
    private RunDetailedRecorder recorder;
    /** False for DA ensembles, which ignore the selector and pick their own subspaces. */
    private boolean selectorDrivesModel = true;
    /** The variant reads the detector's alarms / the feature importance; otherwise both only feed the logs. */
    private boolean alarmUsed, importanceUsed;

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
            if (n <= warmupCollected) {
                throw new IllegalStateException("stream ended within the warm-up (" + n + " rows): nothing evaluated");
            }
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
        importance = new FeatureImportance(numFeatures, wi.v().w1, wi.v().w2);
        fullImportance = new FullFeatureImportance(numFeatures, numClasses, wi.v().pidB2, wi.v().kswinWindow, importance);
        fullImportance.seedFromWarmup(warmupWindow, warmupLabels);
        model = ComponentFactory.buildModel(wi.v(), selector, header, numClasses, wi.seed(), importance,
                wi.ds().persistenceLag);
        detector = ComponentFactory.buildDetector(wi.v(), numFeatures);
        detector.prefill(warmupWindow);   // so an early alarm already has a Level 2 reference
        metrics = new MetricsCollector(numClasses, cfg.windowSize, ramSampleStep(cfg, wi.ds()), wi.ds().persistenceLag);
        metrics.setModelSizeSupplier(this::pipelineByteSize);
        selectorDrivesModel = !(model instanceof DriftAwareEnsemble);
        if (model instanceof DriftAwareEnsemble da) {
            alarmUsed = da.usesDriftAlarm();
            importanceUsed = da.usesImportance();
        } else {
            alarmUsed = selector.usesDriftAlarm();
        }
    }

    private void attachRecorder() {
        recorder = new RunDetailedRecorder(numFeatures, cfg.windowSize);
        recorder.setTrueDrifts(trueDriftStarts(wi.ds()), wi.ds().driftWidth);
        recorder.onInitialSelection(warmupCollected, model.getCurrentSelection());
        recorder.onImportanceSnapshot(warmupCollected, importance.getImportance(),
                model.getCurrentSelection(), Set.of());

        // Logged after the row, at the same absolute row index as the alarm.
        // The listener must not capture this worker: the model's measured object graph would then
        // include the stream, warm-up rows and recorder.
        if (model instanceof NativeDriftAwareSRP da) da.setDriftListener(daSrpPending::set);
    }

    /**
     * Known drifts of a multi-drift SEA / STAGGER / LED stream as 1-based rows where each starts
     * (centre minus half the width); none for other streams (continuous drift, real data).
     */
    static long[] trueDriftStarts(DatasetSpec ds) {
        if (!"synthetic".equalsIgnoreCase(ds.type) || ds.numDrifts <= 0) return new long[0];
        long[] centres = SyntheticStreamFactory.multiDriftPositions(ds.n, ds.numDrifts);
        long[] out = new long[centres.length];
        for (int i = 0; i < centres.length; i++) out[i] = centres[i] - ds.driftWidth / 2 + 1;
        return out;
    }

    /**
     * Memory of everything the variant keeps to predict and adapt: model, selector (its buffers and
     * PiD), the detector if the variant reads its alarms, and the full-feature PiD, recent-row window
     * and importance for DA ensembles that read the importance. Measured as one object graph, so shared objects (e.g.
     * headers) count once; the recorder and metrics are not part of the method and are left out.
     */
    private long pipelineByteSize() {
        List<Object> parts = new ArrayList<>(List.of(model, selector));
        if (alarmUsed) parts.add(detector);
        if (importanceUsed) fullImportance.addMemoryParts(parts);
        return ModelSize.ofGraph(parts.toArray());
    }

    /** A predicted row waiting for its label. */
    private record Pending(Instance x, double[] feats, int yTrue, int yHat, long predictNanos) {}

    private long labeled;
    private DAARFWrapper daArf;
    private DAARFWrapper.Counters daArfPrev;
    /** DA-SRP reaction to this row's alarm, logged once the row is counted. */
    private final java.util.concurrent.atomic.AtomicReference<DriftActionSummary> daSrpPending =
            new java.util.concurrent.atomic.AtomicReference<>();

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
        // 1. Importance, detector, selector and model see the row in this order (timed as a step).
        // Importance and detector always run, for the logs; their time counts only where the variant
        // uses them.
        long stepStart = System.nanoTime();
        fullImportance.addRow(p.feats(), p.yTrue());
        long detectorStart = System.nanoTime();
        long unused = importanceUsed ? 0L : detectorStart - stepStart;
        double err = (p.yHat() == p.yTrue()) ? 0.0 : 1.0;
        // Rows with non-finite features skip the detector, as they skip the rankers (KS takes NaN silently).
        boolean finiteRow = FullFeatureImportance.rowAllFinite(p.feats());
        if (finiteRow) detector.update(err, p.feats());
        boolean alarm = finiteRow && detector.isGlobalDriftDetected();
        Set<Integer> drifting = alarm ? detector.getDriftingFeatureIndices() : Set.of();
        long importanceStart = System.nanoTime();
        if (!alarmUsed) unused += importanceStart - detectorStart;
        if (alarm) fullImportance.updateOnAlarm(detector.getLastStatistics());
        if (!importanceUsed) unused += System.nanoTime() - importanceStart;
        selector.update(p.feats(), p.yTrue(), alarm, drifting);
        model.train(p.x(), p.yTrue(), alarm, drifting);
        long stepNanos = p.predictNanos() + (System.nanoTime() - stepStart) - unused;

        // 2. Metrics and the detailed log.
        metrics.addUnusedNanos(unused);
        metrics.update(p.yTrue(), p.yHat(), p.predictNanos(), stepNanos);
        if (alarm) metrics.onDriftAlarm();
        labeled++;

        recorder.onInstance(labeled, p.yTrue(), p.yHat(),
                model.getCurrentSelection(), alarm, drifting, metrics,
                selector.lastSelectionTrigger(), selectorDrivesModel);
        if (alarm) {
            // DA ensembles ignore the selector; their selection is the union of member subspaces.
            recorder.onImportanceSnapshot(labeled, importance.getImportance(),
                    selectorDrivesModel ? selector.getSelectedFeatures() : model.getCurrentSelection(),
                    drifting);
        }
        DriftActionSummary daSrp = daSrpPending.getAndSet(null);
        if (daSrp != null) recorder.onDASRPEvent(labeled, daSrp);
        if (daArf != null) {
            DAARFWrapper.Counters cur = daArf.counters();
            if (!cur.equals(daArfPrev)) {
                recorder.onDAARFEvent(labeled, cur.minus(daArfPrev));
                daArfPrev = cur;
            }
        }
    }

    /**
     * Final metrics; throughput counts all rows, warm-up included, over the run's wall time
     * minus the time spent measuring the model size and on work the variant does not use.
     */
    private RunResult buildSuccessResult(long n) {
        MetricsCollector.Snapshot snap = metrics.snapshot();
        long wall = System.currentTimeMillis() - t0;
        double secs = Math.max(0.0, wall / 1000.0 - (metrics.getSizeMeasureNanos() + metrics.getUnusedNanos()) / 1e9);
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
        long rebuilds = model instanceof FilteredModelWrapper f ? f.getRebuildCount() : 0;
        return new RunResult(wi.block().id, wi.ds().name, wi.v().name, wi.v().model,
                wi.v().selector, wi.v().detector, wi.seed(), n,
                recorder.meanWindowedAccuracy(), recorder.meanWindowedKappa(), snap.kappaCumulative(),
                snap.accuracyOverall(), snap.kappaTemporal(),
                snap.driftCount(),
                snap.ramHoursGB(), snap.peakMB(), thr, stepThr, wall,
                extKeep, extFull, daKept, daSurg, daFull, daNoRep, rebuilds,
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
                0, 0, 0, 0, 0, 0, 0,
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
    /** Memory-sample step: max(ram_sample_every, ceil(rows / ram_samples_per_run)). */
    static int ramSampleStep(ExperimentConfig cfg, DatasetSpec ds) {
        if (cfg.ramSamplesPerRun <= 0) return cfg.ramSampleEvery;
        long rows = Math.min(effectiveMaxInstances(cfg, ds),
                ds.isArff() ? ComponentFactory.arffRowCount(ds.path) : ds.n);
        long step = (rows + cfg.ramSamplesPerRun - 1) / cfg.ramSamplesPerRun;
        return (int) Math.max(cfg.ramSampleEvery, Math.min(step, Integer.MAX_VALUE));
    }

    private static long effectiveMaxInstances(ExperimentConfig cfg, DatasetSpec ds) {
        if (ds.maxInstances > 0) return ds.maxInstances;
        if (ds.isArff() && cfg.realDatasetsReadAll) return Long.MAX_VALUE;
        return cfg.defaultMaxInstances;
    }
}
