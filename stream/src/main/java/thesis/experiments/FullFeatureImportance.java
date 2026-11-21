package thesis.experiments;

import thesis.discretization.PiDDiscretizer;
import thesis.models.driftaware.FeatureImportance;
import thesis.selection.ranking.InformationGainRanker;

import java.util.ArrayDeque;
import java.util.List;

/**
 * Feeds FeatureImportance from a full-feature PiD that is independent of the selector. It sees
 * every labelled row and is never decayed; its bins are reused for the post-alarm IG, and its own
 * counts give the initial IG over the warm-up. Also keeps the last kswinWindow labelled rows (the
 * detector's post window at an alarm) and their labels.
 */
final class FullFeatureImportance {

    private final int numFeatures;
    private final int numClasses;
    private final int recentCapacity;
    private final PiDDiscretizer pid;
    private final FeatureImportance importance;
    private final ArrayDeque<double[]> recentRows = new ArrayDeque<>();
    private final ArrayDeque<Integer> recentLabels = new ArrayDeque<>();

    FullFeatureImportance(int numFeatures, int numClasses, int pidB2, int kswinWindow,
                          FeatureImportance importance) {
        this.numFeatures = numFeatures;
        this.numClasses = numClasses;
        this.recentCapacity = kswinWindow;
        this.pid = ComponentFactory.newPid(numFeatures, numClasses, pidB2);
        this.importance = importance;
    }

    /** Trains the PiD on the warm-up rows and sets the initial importance from its counts. */
    void seedFromWarmup(double[][] rows, int[] labels) {
        for (int i = 0; i < rows.length; i++) {
            if (!rowAllFinite(rows[i])) continue;
            pid.update(rows[i], labels[i]);
        }
        double[] scores = cumulativeScores();
        if (scores != null) importance.update(scores, new double[numFeatures]);
    }

    /** Adds a labelled row to the PiD and the recent-row window; non-finite rows are skipped. */
    void addRow(double[] feats, int classLabel) {
        if (feats == null || feats.length != numFeatures || !rowAllFinite(feats)) return;
        pid.update(feats, classLabel);
        recentRows.addLast(feats.clone());
        recentLabels.addLast(classLabel);
        if (recentRows.size() > recentCapacity) {
            recentRows.removeFirst();
            recentLabels.removeFirst();
        }
    }

    /** On a global alarm: importance from the post-alarm IG and the alarm's KS statistics D. */
    void updateOnAlarm(double[] ksStatistics) {
        double[] scores = postAlarmScores();
        if (scores == null) return;
        importance.update(scores, finiteOrZero(ksStatistics));
    }

    /** Objects whose memory belongs to the method (measured with the model by the pipeline size). */
    void addMemoryParts(List<Object> parts) {
        parts.add(pid);
        parts.add(recentRows);
        parts.add(recentLabels);
        parts.add(importance);
    }

    /**
     * IG per feature from the PiD's own counts, grouped by its current Layer 2 bins, so every row
     * counts under the same bins; null until PiD and IG are ready. (Counting rows by the bin index
     * they had when they arrived would mix bins from different merges.)
     */
    private double[] cumulativeScores() {
        if (!pid.isReady()) return null;
        InformationGainRanker ig = new InformationGainRanker(numFeatures, pid.getB2(), numClasses);
        for (int f = 0; f < numFeatures; f++) ig.setFeatureCounts(f, pid.getL2ClassCounts(f));
        return ig.isReady() ? ig.getFeatureScores() : null;
    }

    /**
     * IG per feature over the last kswinWindow labelled rows, i.e. the rows after the alarm that
     * the KS statistics D also come from, counted under the PiD's current Layer 2 bins; null until
     * PiD is ready. The cumulative counts would mostly describe the old concept.
     */
    private double[] postAlarmScores() {
        if (!pid.isReady() || recentRows.isEmpty()) return null;
        int[][][] counts = new int[numFeatures][pid.getB2()][numClasses];
        var labels = recentLabels.iterator();
        for (double[] row : recentRows) {
            int y = labels.next();
            int[] bins = pid.discretizeAll(row);
            for (int f = 0; f < numFeatures; f++) if (bins[f] >= 0) counts[f][bins[f]][y]++;
        }
        InformationGainRanker ig = new InformationGainRanker(numFeatures, pid.getB2(), numClasses);
        for (int f = 0; f < numFeatures; f++) ig.setFeatureCounts(f, counts[f]);
        return ig.getFeatureScores();
    }

    static boolean rowAllFinite(double[] row) {
        if (row == null) return false;
        for (double v : row) if (!Double.isFinite(v)) return false;
        return true;
    }

    /** Level 2 KS statistics with non-finite entries (e.g. from NaN features) read as "no change". */
    private static double[] finiteOrZero(double[] statistics) {
        double[] out = statistics.clone();
        for (int i = 0; i < out.length; i++) if (!Double.isFinite(out[i])) out[i] = 0.0;
        return out;
    }
}
