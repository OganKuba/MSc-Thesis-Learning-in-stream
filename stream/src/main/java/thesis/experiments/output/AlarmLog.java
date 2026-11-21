package thesis.experiments.output;

import thesis.experiments.output.RunDetailedRecorder.DriftAlarmRow;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;
import java.util.Set;

/** Drift alarm rows; the accuracy "after" is filled in windowSize rows after each alarm. */
final class AlarmLog {
    private final int windowSize;
    private final List<DriftAlarmRow> rows;
    /** {alarm row index, instance at which its "after" accuracy is taken}. */
    private final List<long[]> pendingAfter = new ArrayList<>();

    AlarmLog(int windowSize, List<DriftAlarmRow> rows) {
        this.windowSize = windowSize;
        this.rows = rows;
    }

    void record(long instanceIndex, Set<Integer> drifting, double error, double windowAccuracyBefore) {
        DriftAlarmRow r = new DriftAlarmRow();
        r.instanceIndex = instanceIndex;
        r.globalAlarm = true;
        r.driftingFeatures = drifting == null || drifting.isEmpty()
                ? new int[0] : toSortedArray(drifting);
        r.numDriftingFeatures = r.driftingFeatures.length;
        r.errorAtAlarm = error;
        r.windowAccuracyBefore = windowAccuracyBefore;
        r.windowAccuracyAfter = Double.NaN;
        rows.add(r);
        pendingAfter.add(new long[]{rows.size() - 1, instanceIndex + windowSize});
    }

    /** Fills in the accuracy of every alarm that is a window old. */
    void fillDue(long instanceIndex, double windowAcc) {
        if (pendingAfter.isEmpty()) return;
        Iterator<long[]> it = pendingAfter.iterator();
        while (it.hasNext()) {
            long[] e = it.next();
            if (instanceIndex >= e[1]) {
                rows.get((int) e[0]).windowAccuracyAfter = windowAcc;
                it.remove();
            }
        }
    }

    /** Alarms near the end get the last window accuracy. */
    void fillRemaining(double windowAcc) {
        for (long[] e : pendingAfter) {
            DriftAlarmRow row = rows.get((int) e[0]);
            if (Double.isNaN(row.windowAccuracyAfter)) {
                row.windowAccuracyAfter = windowAcc;
            }
        }
        pendingAfter.clear();
    }

    private static int[] toSortedArray(Set<Integer> s) {
        int[] out = new int[s.size()];
        int i = 0;
        for (Integer v : s) out[i++] = v == null ? -1 : v;
        Arrays.sort(out);
        return out;
    }
}
