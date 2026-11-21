package thesis.evaluation.metrics;

import lombok.Getter;

/**
 * Temporal kappa (Žliobaitė et al., 2015) over a sliding window: (p_o - p_nc) / (1 - p_nc),
 * where p_nc is the accuracy of the no-change classifier that predicts the true label
 * {@code lag} rows earlier. Below 0 means worse than persistence. The first {@code lag} rows
 * have no reference and are not counted.
 */
public class TemporalKappa {

    @Getter private final int windowSize;
    private final int[] winTrue;
    private final int[] winPred;
    private final int[] winNc;
    private int head;
    private int size;
    private long total;
    private long correct;
    private long noChangeCorrect;
    // No-change reference: the true label `lag` rows earlier (lag 1 = previous row).
    private final int[] pastTrue;
    private long seen;

    public TemporalKappa(int windowSize) { this(windowSize, 1); }

    public TemporalKappa(int windowSize, int lag) {
        if (windowSize < 1) throw new IllegalArgumentException("windowSize must be >= 1");
        if (lag < 1) throw new IllegalArgumentException("lag must be >= 1");
        this.windowSize = windowSize;
        this.winTrue = new int[windowSize];
        this.winPred = new int[windowSize];
        this.winNc   = new int[windowSize];
        this.pastTrue = new int[lag];
    }

    public void update(int yTrue, int yPred) {
        if (yTrue < 0) throw new IllegalArgumentException("yTrue must be >= 0");
        if (yPred < 0) throw new IllegalArgumentException("yPred must be >= 0");
        int slot = (int) (seen % pastTrue.length);
        boolean hasReference = seen >= pastTrue.length;
        int yNc = pastTrue[slot];
        pastTrue[slot] = yTrue;
        seen++;
        if (!hasReference) return;

        int writeIdx;
        if (size == windowSize) {
            int ot = winTrue[head], op = winPred[head], onc = winNc[head];
            total--;
            if (ot == op)  correct--;
            if (ot == onc) noChangeCorrect--;
            writeIdx = head;
            head = (head + 1) % windowSize;
        } else {
            writeIdx = (head + size) % windowSize;
            size++;
        }
        winTrue[writeIdx] = yTrue;
        winPred[writeIdx] = yPred;
        winNc[writeIdx]   = yNc;
        total++;
        if (yTrue == yPred) correct++;
        if (yTrue == yNc)   noChangeCorrect++;
    }

    public double getKappaTemporal() {
        if (total == 0) return 0.0;
        double po  = (double) correct / total;
        double pnc = (double) noChangeCorrect / total;
        double denom = 1.0 - pnc;
        if (Math.abs(denom) < 1e-12) return po >= 1.0 - 1e-12 ? 1.0 : 0.0;
        double k = (po - pnc) / denom;
        return k;   // not clamped: below -1 is possible and meaningful, as in MOA
    }

    public double getNoChangeAccuracy() {
        return total == 0 ? 0.0 : (double) noChangeCorrect / total;
    }

    public long getWindowCount() { return total; }

    public void reset() {
        head = 0;
        size = 0;
        total = 0;
        correct = 0;
        noChangeCorrect = 0;
        seen = 0;
    }
}