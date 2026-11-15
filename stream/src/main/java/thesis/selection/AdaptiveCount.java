package thesis.selection;

/** Data-driven selection size: BH-FDR level, minimum samples per p-value, minimum set size. */
public record AdaptiveCount(double fdrQ, int minSamples, int kMin) {

    /** Same settings with minSamples >= 1 and kMin in [1, numFeatures]. */
    public AdaptiveCount clampedTo(int numFeatures) {
        return new AdaptiveCount(fdrQ, Math.max(1, minSamples), Math.max(1, Math.min(numFeatures, kMin)));
    }
}
