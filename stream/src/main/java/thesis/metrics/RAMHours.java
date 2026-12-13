package thesis.metrics;

import lombok.Getter;

/**
 * RAM-Hours (Bifet et al., 2010): memory in GB integrated over wall-clock hours, by the
 * trapezoid rule between consecutive samples. Also tracks the peak sample. Time spent measuring
 * the model size is left out of the integral, so the cost of the sizeof walk is not counted.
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
        sampleModelSize(modelBytes, 0L);
    }

    /** As {@link #sampleModelSize(long)}; {@code measureNanos} = time the size measurement took. */
    public void sampleModelSize(long modelBytes, long measureNanos) {
        if (!started) start();
        lastNanos += Math.max(0L, measureNanos);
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

    public double getRamHours()     { return unavailable ? Double.NaN : accumulatedGBHours; }
    public long getPeakBytes()      { return peakBytes < 0 ? 0 : peakBytes; }
    public double getPeakMB()       { return unavailable ? Double.NaN : getPeakBytes() / (1024.0 * 1024.0); }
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