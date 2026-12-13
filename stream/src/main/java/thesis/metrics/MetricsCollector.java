package thesis.metrics;

import lombok.Getter;
import thesis.models.ModelSize;

import java.util.function.LongSupplier;

/** Per-run prequential metrics: windowed/cumulative accuracy and kappa, RAM-Hours, latency. */
public class MetricsCollector {

    private final int ramSampleEvery;
    private final CohenKappa kappa;
    private final CumulativeKappa kappaCumulative;
    private final TemporalKappa kappaTemporal;
    @Getter private final PrequentialAccuracy accuracy;
    @Getter private final RAMHours ram;

    private long instances;
    private long totalPredictNanos;
    private long totalStepNanos;
    private long correctTotal;
    @Getter private long driftCount;

    private LongSupplier modelSizeSupplier;
    /** Total time spent in the model-size supplier; left out of RAM-Hours and throughput. */
    @Getter private long sizeMeasureNanos;
    /**
     * Time of work the variant does not use (logging-only detector or importance); like the size
     * measurement it is left out of RAM-Hours and throughput.
     */
    @Getter private long unusedNanos;
    /** The part of {@link #unusedNanos} since the last memory sample. */
    private long pendingUnusedNanos;

    public MetricsCollector(int numClasses, int windowSize, int ramSampleEvery) {
        this(numClasses, windowSize, ramSampleEvery, 1);
    }

    /**
     * @param windowSize     rows in the sliding windows of accuracy, kappa and temporal kappa
     * @param ramSampleEvery rows between memory samples for RAM-Hours
     * @param persistenceLag lag of the no-change reference in temporal kappa
     */
    public MetricsCollector(int numClasses, int windowSize, int ramSampleEvery, int persistenceLag) {
        if (numClasses < 2) throw new IllegalArgumentException("numClasses must be >= 2");
        if (windowSize < 1) throw new IllegalArgumentException("windowSize must be >= 1");
        if (ramSampleEvery < 1) throw new IllegalArgumentException("ramSampleEvery must be >= 1");
        this.ramSampleEvery = ramSampleEvery;
        this.kappa = new CohenKappa(numClasses, windowSize);
        this.kappaCumulative = new CumulativeKappa(numClasses);
        this.kappaTemporal = new TemporalKappa(windowSize, persistenceLag);
        this.accuracy = new PrequentialAccuracy(windowSize);
        this.ram = new RAMHours();
        this.ram.start();
    }

    public void update(int yTrue, int yPred, long elapsedNanos) {
        update(yTrue, yPred, elapsedNanos, elapsedNanos);
    }

    /**
     * Adds one evaluated row.
     *
     * @param predictNanos time spent in predict for this row
     * @param stepNanos    predict plus detector, selector and training time for this row
     */
    public void update(int yTrue, int yPred, long predictNanos, long stepNanos) {
        if (predictNanos < 0) predictNanos = 0;
        if (stepNanos < 0) stepNanos = 0;
        kappa.update(yTrue, yPred);
        kappaCumulative.update(yTrue, yPred);
        kappaTemporal.update(yTrue, yPred);
        accuracy.update(yTrue, yPred);
        instances++;
        totalPredictNanos += predictNanos;
        totalStepNanos += stepNanos;
        if (yTrue == yPred) correctTotal++;
        if (instances % ramSampleEvery == 0) sampleRam();
    }

    /** Model size from the supplier; without one, RAM-Hours and peak are unavailable (NaN). */
    private void sampleRam() {
        long start = System.nanoTime();
        long bytes = modelSizeSupplier != null ? modelSizeSupplier.getAsLong() : ModelSize.UNAVAILABLE;
        long took = System.nanoTime() - start;
        sizeMeasureNanos += took;
        ram.sampleModelSize(bytes, took + pendingUnusedNanos);
        pendingUnusedNanos = 0L;
    }

    /** Adds {@code nanos} of work the variant does not use; call before {@link #update} of the row. */
    public void addUnusedNanos(long nanos) {
        if (nanos <= 0L) return;
        unusedNanos += nanos;
        pendingUnusedNanos += nanos;
    }

    public void setModelSizeSupplier(LongSupplier supplier) {
        this.modelSizeSupplier = supplier;
    }

    public void onDriftAlarm() {
        driftCount++;
    }

    public Snapshot snapshot() {
        return new Snapshot(
                instances,
                instances == 0 ? 0.0 : (double) correctTotal / instances,
                accuracy.getAccuracy(),
                kappa.getKappa(),
                kappaCumulative.getKappa(),
                kappaTemporal.getKappaTemporal(),
                driftCount,
                ram.getRamHours(),
                ram.getPeakMB(),
                instances == 0 ? 0.0 : (totalPredictNanos / 1000.0) / instances,
                instances == 0 ? 0.0 : (totalStepNanos / 1000.0) / instances);
    }

    /** Metrics at one point of the run; "window" values use the last windowSize rows. */
    public record Snapshot(long instances, double accuracyOverall, double accuracyWindow,
                           double kappa, double kappaCumulative, double kappaTemporal,
                           long driftCount, double ramHoursGB, double peakMB,
                           double avgPredictMicros, double avgStepMicros) {}
}
