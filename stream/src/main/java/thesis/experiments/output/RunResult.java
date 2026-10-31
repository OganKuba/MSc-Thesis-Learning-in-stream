package thesis.experiments.output;

/** Final metrics of one block/dataset/variant/seed run. */
public record RunResult(String blockId, String dataset, String variant, String model,
                        String selector, String detector, int seed, long instances,
                        double accuracy, double kappa, double kappaCumulative,
                        double accuracyCumulative, double kappaTemporalFinal, long driftCount,
                        double ramHoursGB, double peakMB, double throughput, double stepThroughput,
                        long wallMillis, long extKeepCount, long extFullCount,
                        long daSrpKept, long daSrpSurgical, long daSrpFull, long daSrpNoReplacement,
                        String status, String error) {}
