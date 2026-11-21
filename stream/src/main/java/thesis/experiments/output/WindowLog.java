package thesis.experiments.output;

import thesis.experiments.output.RunDetailedRecorder.WindowRow;
import thesis.metrics.MetricsCollector;

import java.util.List;

/** Metric window rows, one per windowSize rows, plus a shorter last one at the end of the run. */
final class WindowLog {
    private final int windowSize;
    private final List<WindowRow> rows;
    private long lastWindowEnd;
    private long windowDriftCount;
    private long totalDriftCount;

    WindowLog(int windowSize, List<WindowRow> rows) {
        this.windowSize = windowSize;
        this.rows = rows;
    }

    /** The first window starts after this row. */
    void startAfter(long instanceIndex) {
        lastWindowEnd = instanceIndex;
    }

    void onAlarm() {
        windowDriftCount++;
        totalDriftCount++;
    }

    void closeIfDue(long instanceIndex, MetricsCollector metrics) {
        if (instanceIndex - lastWindowEnd < windowSize) return;
        emit(instanceIndex, metrics);
        windowDriftCount = 0;
    }

    /** The last partial window, if any rows came after the previous one. */
    void flush(long lastInstance, MetricsCollector metrics) {
        if (lastInstance > lastWindowEnd) emit(lastInstance, metrics);
    }

    private void emit(long end, MetricsCollector metrics) {
        MetricsCollector.Snapshot snap = metrics.snapshot();
        double throughput = snap.avgStepMicros() > 0.0
                ? 1_000_000.0 / snap.avgStepMicros()
                : 0.0;
        WindowRow r = new WindowRow();
        r.windowId = rows.size();
        r.startInstance = lastWindowEnd + 1;
        r.endInstance = end;
        r.accuracy = snap.accuracyWindow();
        r.kappa = snap.kappa();
        r.kappaTemporal = snap.kappaTemporal();
        r.ramHoursGB = snap.ramHoursGB();
        r.peakMB = snap.peakMB();
        r.throughput = throughput;
        r.predictLatencyMicros = snap.avgPredictMicros();
        r.driftCountInWindow = windowDriftCount;
        r.totalDriftCount = totalDriftCount;
        rows.add(r);
        lastWindowEnd = end;
    }
}
