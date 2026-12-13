package thesis.experiments.output;

import thesis.experiments.output.RunDetailedRecorder.SelectionRow;
import thesis.metrics.FeatureStabilityRatio;

import java.util.Arrays;
import java.util.BitSet;
import java.util.List;
import java.util.Set;

/** Selection-change rows with the Jaccard to the previous selection and the running stability. */
final class SelectionLog {
    private final List<SelectionRow> rows;
    private final FeatureStabilityRatio stability = new FeatureStabilityRatio();
    private int[] last;

    SelectionLog(List<SelectionRow> rows) {
        this.rows = rows;
    }

    void initial(long instanceIndex, int[] selection) {
        stability.update(selection == null ? new int[0] : selection);
        add(instanceIndex, "initial", selection, null);
        if (selection != null) last = selection.clone();
    }

    /** True if the selection differs from the last logged one as a set. */
    boolean differs(int[] current) {
        return current != null && !sameSelection(current, last);
    }

    void change(long instanceIndex, String trigger, int[] current, Set<Integer> drifting) {
        stability.update(current);
        add(instanceIndex, trigger, current, drifting);
        last = current.clone();
    }

    double averageStabilityRatio() {
        double v = stability.getAverageRatio();
        return Double.isNaN(v) ? 1.0 : v;
    }

    private void add(long instanceIndex, String trigger, int[] selection, Set<Integer> drifting) {
        SelectionRow r = new SelectionRow();
        r.instanceIndex = instanceIndex;
        r.triggerType = trigger;
        r.selectedFeatures = selection == null ? new int[0] : selection.clone();
        Arrays.sort(r.selectedFeatures);
        r.selectedFeatureCount = r.selectedFeatures.length;
        if (last != null) {
            r.changedFeatures = diff(last, r.selectedFeatures);
            r.jaccardToPrevious = jaccard(last, r.selectedFeatures);
        } else {
            r.changedFeatures = new int[0];
            r.jaccardToPrevious = Double.NaN;
        }
        double avgStab = stability.getAverageRatio();
        r.stabilityRatio = Double.isNaN(avgStab) ? 1.0 : avgStab;
        rows.add(r);
    }

    private static boolean sameSelection(int[] a, int[] b) {
        if (a == null && b == null) return true;
        if (a == null || b == null) return false;
        if (a.length != b.length) return false;
        int[] aa = a.clone();
        int[] bb = b.clone();
        Arrays.sort(aa);
        Arrays.sort(bb);
        return Arrays.equals(aa, bb);
    }

    /** Features added or removed (symmetric difference), ascending. */
    private static int[] diff(int[] prev, int[] curr) {
        BitSet pa = new BitSet();
        BitSet pb = new BitSet();
        for (int v : prev) if (v >= 0) pa.set(v);
        for (int v : curr) if (v >= 0) pb.set(v);
        BitSet sym = (BitSet) pa.clone();
        sym.xor(pb);
        int[] out = new int[sym.cardinality()];
        int j = 0;
        for (int i = sym.nextSetBit(0); i >= 0; i = sym.nextSetBit(i + 1)) out[j++] = i;
        return out;
    }

    private static double jaccard(int[] a, int[] b) {
        if ((a == null || a.length == 0) && (b == null || b.length == 0)) return 1.0;
        BitSet pa = new BitSet();
        BitSet pb = new BitSet();
        if (a != null) for (int v : a) if (v >= 0) pa.set(v);
        if (b != null) for (int v : b) if (v >= 0) pb.set(v);
        BitSet inter = (BitSet) pa.clone(); inter.and(pb);
        BitSet union = (BitSet) pa.clone(); union.or(pb);
        return union.cardinality() == 0 ? 1.0 : (double) inter.cardinality() / union.cardinality();
    }
}
