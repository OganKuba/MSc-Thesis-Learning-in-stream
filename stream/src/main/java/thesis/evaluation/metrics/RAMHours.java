package thesis.evaluation.metrics;

import lombok.Getter;

/**
 * RAM-Hours (Bifet et al., 2010): memory in GB integrated over wall-clock hours, by the
 * trapezoid rule between consecutive samples. Also tracks the peak sample.
 */
public class RAMHours {

    private long startNanos;
    private long lastNanos;
    private long peakBytes;
    private double accumulatedGBHours;
    private long lastBytes;
    private boolean started;
    private boolean firstSample;
    @Getter private long negativeSampleCount;
    @Getter private boolean unavailable;

    public void start() {
        startNanos = System.nanoTime();
        lastNanos = startNanos;
        peakBytes = -1;
        lastBytes = 0;
        accumulatedGBHours = 0.0;
        started = true;
        firstSample = true;
        negativeSampleCount = 0;
        unavailable = false;
    }

    /**
     * Adds a model-size sample. A negative size (sizeof agent missing) marks the whole run as
     * unavailable: RAM-Hours and peak then read NaN.
     */
    public void sampleModelSize(long modelBytes) {
        if (!started) start();
        if (modelBytes < 0) {
            unavailable = true;
            return;
        }
        sample(modelBytes);
    }


    /** Adds a memory sample in bytes; negative values are clamped to 0 with one warning. */
    public void sample(long usedBytes) {
        if (!started) start();
        if (usedBytes < 0) {
            if (negativeSampleCount == 0) {
                System.err.printf(
                        "[RAMHours][WARN] negative usedBytes=%d clamped to 0 "
                                + "(transient GC / non-atomic Runtime read); further occurrences suppressed%n",
                        usedBytes);
            }
            negativeSampleCount++;
            usedBytes = 0L;
        }
        long now = System.nanoTime();
        if (firstSample) {
            firstSample = false;
        } else {
            long dt = now - lastNanos;
            if (dt > 0) {
                double hours = dt / 3_600_000_000_000.0;
                double avgGB = ((lastBytes + usedBytes) / 2.0) / (1024.0 * 1024.0 * 1024.0);
                accumulatedGBHours += avgGB * hours;
            }
        }
        lastNanos = now;
        lastBytes = usedBytes;
        if (peakBytes < 0 || usedBytes > peakBytes) peakBytes = usedBytes;
    }

    /** Samples JVM heap in use (includes everything, not only the model). */
    public void sampleFromRuntime() {
        Runtime r = Runtime.getRuntime();
        long total = r.totalMemory();
        long free  = r.freeMemory();
        long used  = total - free;
        sample(used < 0 ? 0L : used);
    }


    public double getRamHours()     { return unavailable ? Double.NaN : accumulatedGBHours; }
    public long getPeakBytes()      { return peakBytes < 0 ? 0 : peakBytes; }
    public double getPeakMB()       { return unavailable ? Double.NaN : getPeakBytes() / (1024.0 * 1024.0); }
    public double getPeakGB()       { return unavailable ? Double.NaN : getPeakBytes() / (1024.0 * 1024.0 * 1024.0); }
    public double getElapsedHours() { return started ? (System.nanoTime() - startNanos) / 3_600_000_000_000.0 : 0.0; }

    public void reset() {
        started = false;
        firstSample = true;
        unavailable = false;
        startNanos = 0;
        lastNanos = 0;
        peakBytes = -1;
        lastBytes = 0;
        accumulatedGBHours = 0.0;
        negativeSampleCount = 0;
    }
}