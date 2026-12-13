package thesis.experiments.output;

/**
 * Final metrics of one block/dataset/variant/seed run. accuracy and kappa are the means of the
 * windowed values over the run's full windows (as windows.csv); kappaTemporalFinal is the last
 * window's temporal kappa; the cumulative values use every evaluated row. modelRebuilds counts the
 * from-scratch rebuilds forced by a selection change (0 for models without a hard filter).
 */
public record RunResult(String blockId, String dataset, String variant, String model,
                        String selector, String detector, int seed, long instances,
                        double accuracy, double kappa, double kappaCumulative,
                        double accuracyCumulative, double kappaTemporalFinal, long driftCount,
                        double ramHoursGB, double peakMB, double throughput, double stepThroughput,
                        long wallMillis, long extKeepCount, long extFullCount,
                        long daSrpKept, long daSrpSurgical, long daSrpFull, long daSrpNoReplacement,
                        long modelRebuilds, String status, String error) {

    /** The same run reported under another block, dataset or variant name (shared runs). */
    public RunResult relabel(String newBlockId, String newDataset, String newVariant) {
        return new RunResult(newBlockId, newDataset, newVariant, model, selector, detector, seed, instances,
                accuracy, kappa, kappaCumulative, accuracyCumulative, kappaTemporalFinal, driftCount,
                ramHoursGB, peakMB, throughput, stepThroughput, wallMillis, extKeepCount, extFullCount,
                daSrpKept, daSrpSurgical, daSrpFull, daSrpNoReplacement, modelRebuilds, status, error);
    }
}
