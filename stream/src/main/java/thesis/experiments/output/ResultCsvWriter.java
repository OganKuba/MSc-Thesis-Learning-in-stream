package thesis.experiments.output;

import thesis.experiments.config.ExperimentConfig.Block;
import thesis.experiments.config.ExperimentConfig;

import java.io.FileWriter;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.StringJoiner;
import java.util.stream.Stream;

/** Writes runs_raw.csv, summaries, per-block detailed CSVs and statistical tests. */
public final class ResultCsvWriter {

    private ResultCsvWriter() {}

    /** Replaces previous outputs; {@code sorted} must be in deterministic run order. */
    public static void writeAll(ExperimentConfig cfg, List<RunArtifacts> sorted) throws Exception {
        purgeGeneratedOutputs(cfg);
        writeRunsRaw(cfg, sorted);
        writeMasterAndBlockSummaries(cfg, sorted);
        writeDetailedPerBlockCsvs(cfg, sorted);
        writeStatisticalTests(cfg, sorted);
    }

    /** One folder per block, named by its id (ids are unique, see ExperimentConfig.validate). */
    private static Path blockFolder(ExperimentConfig cfg, String blockId) {
        return Paths.get(cfg.outputDir, blockId);
    }

    /**
     * Deletes the CSVs and stat_tests of the configured blocks before writing, so files of
     * variants or datasets that were removed from the config cannot survive. Other blocks' folders
     * are left alone.
     */
    private static void purgeGeneratedOutputs(ExperimentConfig cfg) {
        int removed = 0;
        try {
            for (String name : new String[]{"master_summary.csv", "runs_raw.csv"}) {
                if (Files.deleteIfExists(Paths.get(cfg.outputDir, name))) removed++;
            }
            for (Block b : cfg.blocks) {
                Path folder = blockFolder(cfg, b.id);
                if (!Files.isDirectory(folder)) continue;
                try (Stream<Path> s = Files.list(folder)) {
                    for (Path p : s.toList()) {
                        if (Files.isRegularFile(p) && p.getFileName().toString().endsWith(".csv")) {
                            Files.delete(p);
                            removed++;
                        }
                    }
                }
                Path stats = folder.resolve("stat_tests");
                if (Files.isDirectory(stats)) {
                    try (Stream<Path> s = Files.walk(stats)) {
                        for (Path p : s.sorted(Comparator.reverseOrder()).toList()) {
                            boolean isFile = Files.isRegularFile(p);   // must be tested BEFORE delete
                            Files.delete(p);
                            if (isFile) removed++;
                        }
                    }
                }
            }
        } catch (Exception ex) {
            System.err.println("[Unified][WARN] could not purge stale outputs: " + ex);
            return;
        }
        System.out.printf(Locale.ROOT, "[Unified] purged %d stale artefact(s) from %s%n",
                removed, cfg.outputDir);
    }

    /** One row per block run (failed runs included, with status FAIL and the error). */
    private static void writeRunsRaw(ExperimentConfig cfg, List<RunArtifacts> sorted) throws Exception {
        Path out = Paths.get(cfg.outputDir, "runs_raw.csv");
        try (PrintWriter w = new PrintWriter(new FileWriter(out.toFile()))) {
            w.println("block,dataset,variant,model,selector,detector,seed,instances,"
                    + "accuracy,kappa,kappa_cumulative,accuracy_cumulative,kappa_temporal_final,drift_count,ram_hours_gb,peak_mb,throughput,step_throughput,wall_ms,"
                    + "ext_keep_count,ext_full_count,da_kept,da_surgical,da_full,da_no_replacement,"
                    + "status,error");
            for (RunArtifacts ra : sorted) {
                RunResult r = ra.result();
                w.printf(Locale.ROOT,
                        "%s,%s,%s,%s,%s,%s,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.9e,%.6f,%.2f,%.2f,%d,%d,%d,%d,%d,%d,%d,%s,%s%n",
                        r.blockId(), r.dataset(), r.variant(), r.model(), r.selector(), r.detector(),
                        r.seed(), r.instances(),
                        r.accuracy(), r.kappa(), r.kappaCumulative(), r.accuracyCumulative(),
                        r.kappaTemporalFinal(), r.driftCount(),
                        r.ramHoursGB(), r.peakMB(), r.throughput(), r.stepThroughput(), r.wallMillis(),
                        r.extKeepCount(), r.extFullCount(),
                        r.daSrpKept(), r.daSrpSurgical(), r.daSrpFull(), r.daSrpNoReplacement(),
                        r.status(), r.error() == null ? "" : r.error().replace(',', ';').replace('\n', ' '));
            }
        }
        System.out.println("[Unified] per-run   -> " + out);
    }

    /**
     * One row per block x dataset x variant, aggregated over the OK seeds: master_summary.csv for
     * all blocks, and the same rows split into each block's own file.
     */
    private static void writeMasterAndBlockSummaries(ExperimentConfig cfg, List<RunArtifacts> sorted) throws Exception {
        Map<String, List<RunArtifacts>> agg = new LinkedHashMap<>();
        for (RunArtifacts ra : sorted) {
            if (!ra.ok()) continue;
            String key = ra.result().blockId() + "|" + ra.result().dataset() + "|" + ra.result().variant();
            agg.computeIfAbsent(key, k -> new ArrayList<>()).add(ra);
        }
        List<String> keys = new ArrayList<>(agg.keySet());
        keys.sort(String::compareTo);

        Path master = Paths.get(cfg.outputDir, "master_summary.csv");
        try (PrintWriter w = new PrintWriter(new FileWriter(master.toFile()))) {
            w.println(summaryHeader());
            for (String k : keys) w.println(summaryRow(agg.get(k)));
        }
        System.out.println("[Unified] master    -> " + master);

        Map<String, List<String>> rowsByBlock = new LinkedHashMap<>();
        Map<String, String> outFileByBlock = new HashMap<>();
        for (Block b : cfg.blocks) {
            outFileByBlock.put(b.id, b.outputFile != null ? b.outputFile : (b.id + ".csv"));
        }
        for (String k : keys) {
            String blockId = k.substring(0, k.indexOf('|'));
            rowsByBlock.computeIfAbsent(blockId, kk -> new ArrayList<>()).add(summaryRow(agg.get(k)));
        }
        for (Map.Entry<String, List<String>> e : rowsByBlock.entrySet()) {
            String file = outFileByBlock.getOrDefault(e.getKey(), e.getKey() + ".csv");
            Path folder = blockFolder(cfg, e.getKey());
            Files.createDirectories(folder);
            Path p = folder.resolve(file);
            try (PrintWriter w = new PrintWriter(new FileWriter(p.toFile()))) {
                w.println(summaryHeader());
                for (String row : e.getValue()) w.println(row);
            }
            System.out.println("[Unified] block " + e.getKey() + " -> " + p);
        }
    }

    private static String summaryHeader() {
        return "block,dataset,variant,model,selector,detector,num_seeds,instances_mean,"
                + "accuracy_mean,accuracy_std,kappa_mean,kappa_std,"
                + "kappa_cumulative_mean,kappa_cumulative_std,"
                + "accuracy_cumulative_mean,accuracy_cumulative_std,"
                + "kappa_temporal_final_mean,kappa_temporal_final_std,"
                + "drift_count_mean,drift_count_std,ram_hours_gb_mean,ram_hours_gb_std,"
                + "peak_mb_mean,throughput_mean,step_throughput_mean,wall_ms_mean,"
                + "ext_keep_count_mean,ext_full_count_mean,"
                + "da_kept_mean,da_surgical_mean,da_full_mean,da_no_replacement_mean,"
                + "kappa_temporal_windowed_mean,kappa_temporal_windowed_std,"
                + "recovery_time_mean,recovery_time_std,"
                + "recovery_max_drop_mean,recovery_max_drop_std,"
                + "recovery_recovered_mean,recovery_unrecovered_mean,"
                + "recovery_nodrop_mean,recovery_cancelled_mean,"
                + "feature_stability_mean,feature_stability_std,"
                + "selection_changes_mean,selection_changes_std,"
                + "drift_alarms_mean,drift_alarms_std,"
                + "mean_selected_feature_count";
    }

    private static double[] outcomeCounts(List<RunArtifacts> rs,
                                          RunDetailedRecorder.RecoveryOutcome outcome) {
        return doubles(rs, r -> r.recorder() == null
                ? Double.NaN
                : (double) r.recorder().recoveryOutcomeCount(outcome));
    }

    /**
     * Mean and sample std over the seeds of one group. Recorder-based columns skip NaN seeds
     * (meanNan/stdNan); the others use all seeds.
     */
    private static String summaryRow(List<RunArtifacts> rs) {
        RunResult any = rs.get(0).result();
        double[] inst = doubles(rs, r -> (double) r.result().instances());
        double[] acc  = doubles(rs, r -> r.result().accuracy());
        double[] kap  = doubles(rs, r -> r.result().kappa());
        double[] kcum = doubles(rs, r -> r.result().kappaCumulative());
        double[] acum = doubles(rs, r -> r.result().accuracyCumulative());
        double[] kper = doubles(rs, r -> r.result().kappaTemporalFinal());
        double[] dc   = doubles(rs, r -> (double) r.result().driftCount());
        double[] rh   = doubles(rs, r -> r.result().ramHoursGB());
        double[] peak = doubles(rs, r -> r.result().peakMB());
        double[] thr  = doubles(rs, r -> r.result().throughput());
        double[] sthr = doubles(rs, r -> r.result().stepThroughput());
        double[] wall = doubles(rs, r -> (double) r.result().wallMillis());
        double[] xk   = doubles(rs, r -> (double) r.result().extKeepCount());
        double[] xf   = doubles(rs, r -> (double) r.result().extFullCount());
        double[] dak  = doubles(rs, r -> (double) r.result().daSrpKept());
        double[] das  = doubles(rs, r -> (double) r.result().daSrpSurgical());
        double[] daf  = doubles(rs, r -> (double) r.result().daSrpFull());
        double[] dan  = doubles(rs, r -> (double) r.result().daSrpNoReplacement());

        double[] tkap = doubles(rs, r -> r.recorder() == null ? Double.NaN : r.recorder().meanWindowedTemporalKappa());
        double[] recT = doubles(rs, r -> r.recorder() == null ? Double.NaN : r.recorder().meanRecoveryLength());
        double[] stab = doubles(rs, r -> r.recorder() == null ? Double.NaN : r.recorder().averageStabilityRatio());
        double[] sch  = doubles(rs, r -> r.recorder() == null ? Double.NaN : (double) r.recorder().selectionChangeCount());
        double[] dal  = doubles(rs, r -> r.recorder() == null ? Double.NaN : (double) r.recorder().driftAlarms.size());
        double[] msel = doubles(rs, r -> r.recorder() == null ? Double.NaN : r.recorder().meanSelectedFeatureCount());

        double[] drop = doubles(rs, r -> r.recorder() == null ? Double.NaN : r.recorder().meanMaxDrop());
        double[] nRec = outcomeCounts(rs, RunDetailedRecorder.RecoveryOutcome.RECOVERED);
        double[] nUnr = outcomeCounts(rs, RunDetailedRecorder.RecoveryOutcome.UNRECOVERED);
        double[] nNod = outcomeCounts(rs, RunDetailedRecorder.RecoveryOutcome.NO_DROP);
        double[] nCan = outcomeCounts(rs, RunDetailedRecorder.RecoveryOutcome.CANCELLED);

        return String.format(Locale.ROOT,
                "%s,%s,%s,%s,%s,%s,%d,%.0f,"
                        + "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
                        + "%.2f,%.2f,%.9e,%.9e,"
                        + "%.6f,%.2f,%.2f,%.0f,"
                        + "%.2f,%.2f,"
                        + "%.2f,%.2f,%.2f,%.2f,"
                        + "%s,%s,%s,%s,"
                        + "%s,%s,%.2f,%.2f,%.2f,%.2f,"
                        + "%s,%s,%s,%s,%s,%s,%s",
                any.blockId(), any.dataset(), any.variant(), any.model(), any.selector(), any.detector(),
                rs.size(), mean(inst),
                mean(acc), std(acc), mean(kap), std(kap), mean(kcum), std(kcum),
                mean(acum), std(acum),
                mean(kper), std(kper),
                mean(dc), std(dc), mean(rh), std(rh),
                mean(peak), mean(thr), mean(sthr), mean(wall),
                mean(xk), mean(xf),
                mean(dak), mean(das), mean(daf), mean(dan),
                fmt(meanNan(tkap)), fmt(stdNan(tkap)),
                fmt(meanNan(recT)), fmt(stdNan(recT)),
                fmt(meanNan(drop)), fmt(stdNan(drop)),
                mean(nRec), mean(nUnr), mean(nNod), mean(nCan),
                fmt(meanNan(stab)), fmt(stdNan(stab)),
                fmt(meanNan(sch)),  fmt(stdNan(sch)),
                fmt(meanNan(dal)),  fmt(stdNan(dal)),
                fmt(meanNan(msel)));
    }

    /** The six event CSVs of each block, from the OK runs' recorders. */
    private static void writeDetailedPerBlockCsvs(ExperimentConfig cfg, List<RunArtifacts> sorted) throws Exception {
        Map<String, List<RunArtifacts>> byBlock = new LinkedHashMap<>();
        for (RunArtifacts ra : sorted) {
            if (!ra.ok() || ra.recorder() == null) continue;
            byBlock.computeIfAbsent(ra.result().blockId(), k -> new ArrayList<>()).add(ra);
        }
        for (Map.Entry<String, List<RunArtifacts>> e : byBlock.entrySet()) {
            Path folder = blockFolder(cfg, e.getKey());
            Files.createDirectories(folder);
            List<RunArtifacts> runs = e.getValue();
            writeWindows(folder.resolve("windows.csv"), runs);
            writeDriftAlarms(folder.resolve("drift_alarms.csv"), runs);
            writeFeatureSelections(folder.resolve("feature_selections.csv"), runs);
            writeFeatureImportance(folder.resolve("feature_importance.csv"), runs);
            writeRecoveryTime(folder.resolve("recovery_time.csv"), runs, rec -> rec.trueDriftRecoveries);
            writeRecoveryTime(folder.resolve("alarm_recovery.csv"), runs, rec -> rec.recoveries);
            writeAdaptationEvents(folder.resolve("adaptation_events.csv"), runs);
            System.out.println("[Unified] detailed " + e.getKey() + " -> " + folder);
        }
    }

    private static void writeWindows(Path out, List<RunArtifacts> runs) throws Exception {
        try (PrintWriter w = new PrintWriter(new FileWriter(out.toFile()))) {
            w.println("block,dataset,variant,model,selector,detector,seed,"
                    + "window_id,start_instance,end_instance,"
                    + "accuracy,kappa,kappa_temporal,"
                    + "ram_hours_gb,peak_mb,throughput,predict_latency_us,"
                    + "drift_count_in_window,total_drift_count");
            for (RunArtifacts ra : runs) {
                RunResult r = ra.result();
                for (RunDetailedRecorder.WindowRow row : ra.recorder().windows) {
                    w.printf(Locale.ROOT,
                            "%s,%s,%s,%s,%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.9e,%.6f,%.2f,%.3f,%d,%d%n",
                            r.blockId(), r.dataset(), r.variant(), r.model(), r.selector(), r.detector(),
                            r.seed(), row.windowId, row.startInstance, row.endInstance,
                            row.accuracy, row.kappa, row.kappaTemporal,
                            row.ramHoursGB, row.peakMB, row.throughput, row.predictLatencyMicros,
                            row.driftCountInWindow, row.totalDriftCount);
                }
            }
        }
    }

    private static void writeDriftAlarms(Path out, List<RunArtifacts> runs) throws Exception {
        try (PrintWriter w = new PrintWriter(new FileWriter(out.toFile()))) {
            w.println("block,dataset,variant,model,selector,detector,seed,"
                    + "instance_index,global_alarm,drifting_features,num_drifting_features,"
                    + "error_at_alarm,window_accuracy_before,window_accuracy_after");
            for (RunArtifacts ra : runs) {
                RunResult r = ra.result();
                List<RunDetailedRecorder.DriftAlarmRow> rows = new ArrayList<>(ra.recorder().driftAlarms);
                rows.sort(Comparator.comparingLong(a -> a.instanceIndex));
                for (RunDetailedRecorder.DriftAlarmRow row : rows) {
                    w.printf(Locale.ROOT,
                            "%s,%s,%s,%s,%s,%s,%d,%d,%d,%s,%d,%s,%s,%s%n",
                            r.blockId(), r.dataset(), r.variant(), r.model(), r.selector(), r.detector(),
                            r.seed(), row.instanceIndex,
                            row.globalAlarm ? 1 : 0,
                            joinPipe(row.driftingFeatures), row.numDriftingFeatures,
                            fmt(row.errorAtAlarm),
                            fmt(row.windowAccuracyBefore), fmt(row.windowAccuracyAfter));
                }
            }
        }
    }

    private static void writeFeatureSelections(Path out, List<RunArtifacts> runs) throws Exception {
        try (PrintWriter w = new PrintWriter(new FileWriter(out.toFile()))) {
            w.println("block,dataset,variant,model,selector,detector,seed,"
                    + "instance_index,trigger_type,selected_features,selected_feature_count,"
                    + "changed_features,jaccard_to_previous,stability_ratio");
            for (RunArtifacts ra : runs) {
                RunResult r = ra.result();
                List<RunDetailedRecorder.SelectionRow> rows = new ArrayList<>(ra.recorder().selections);
                rows.sort(Comparator.comparingLong(a -> a.instanceIndex));
                for (RunDetailedRecorder.SelectionRow row : rows) {
                    w.printf(Locale.ROOT,
                            "%s,%s,%s,%s,%s,%s,%d,%d,%s,%s,%d,%s,%s,%s%n",
                            r.blockId(), r.dataset(), r.variant(), r.model(), r.selector(), r.detector(),
                            r.seed(), row.instanceIndex,
                            row.triggerType,
                            joinPipe(row.selectedFeatures), row.selectedFeatureCount,
                            joinPipe(row.changedFeatures),
                            fmt(row.jaccardToPrevious),
                            fmt(row.stabilityRatio));
                }
            }
        }
    }

    private static void writeFeatureImportance(Path out, List<RunArtifacts> runs) throws Exception {
        try (PrintWriter w = new PrintWriter(new FileWriter(out.toFile()))) {
            w.println("block,dataset,variant,model,selector,detector,seed,"
                    + "instance_index,feature_index,importance,rank,is_selected,is_drifting");
            for (RunArtifacts ra : runs) {
                RunResult r = ra.result();
                List<RunDetailedRecorder.ImportanceRow> rows = new ArrayList<>(ra.recorder().importanceSnapshots);
                rows.sort((a, b) -> {
                    int c = Long.compare(a.instanceIndex, b.instanceIndex);
                    return c != 0 ? c : Integer.compare(a.featureIndex, b.featureIndex);
                });
                for (RunDetailedRecorder.ImportanceRow row : rows) {
                    w.printf(Locale.ROOT,
                            "%s,%s,%s,%s,%s,%s,%d,%d,%d,%s,%d,%d,%d%n",
                            r.blockId(), r.dataset(), r.variant(), r.model(), r.selector(), r.detector(),
                            r.seed(), row.instanceIndex, row.featureIndex,
                            fmt(row.importance), row.rank,
                            row.isSelected ? 1 : 0, row.isDrifting ? 1 : 0);
                }
            }
        }
    }

    /**
     * recovery_time.csv: one row per known drift of the stream (the same episodes for every
     * variant; the run's recovery metrics). alarm_recovery.csv: one row per alarm of the run
     * (descriptive only, as each variant has its own alarms).
     */
    private static void writeRecoveryTime(Path out, List<RunArtifacts> runs,
            java.util.function.Function<RunDetailedRecorder, List<RunDetailedRecorder.RecoveryRow>> episodes)
            throws Exception {
        try (PrintWriter w = new PrintWriter(new FileWriter(out.toFile()))) {
            w.println("block,dataset,variant,model,selector,detector,seed,"
                    + "drift_id,drift_instance,outcome,drop_instance,instances_to_drop,"
                    + "recovered_instance,recovery_length,"
                    + "baseline_accuracy_before_drift,threshold_accuracy,"
                    + "max_drop,area_under_recovery_curve");
            for (RunArtifacts ra : runs) {
                RunResult r = ra.result();
                List<RunDetailedRecorder.RecoveryRow> rows = new ArrayList<>(episodes.apply(ra.recorder()));
                rows.sort(Comparator.comparingLong(a -> a.driftInstance));
                for (RunDetailedRecorder.RecoveryRow row : rows) {
                    w.printf(Locale.ROOT,
                            "%s,%s,%s,%s,%s,%s,%d,%d,%d,%s,%d,%d,%d,%d,%s,%s,%s,%s%n",
                            r.blockId(), r.dataset(), r.variant(), r.model(), r.selector(), r.detector(),
                            r.seed(), row.driftId, row.driftInstance,
                            row.outcome, row.dropInstance, row.instancesToDrop,
                            row.recoveredInstance, row.recoveryLength,
                            fmt(row.baselineAccuracyBeforeDrift),
                            fmt(row.thresholdAccuracy),
                            fmt(row.maxDrop),
                            fmt(row.areaUnderRecoveryCurve));
                }
            }
        }
    }

    /** DA-SRP and DA-ARF use the count columns differently; see RunDetailedRecorder.onDAARFEvent. */
    private static void writeAdaptationEvents(Path out, List<RunArtifacts> runs) throws Exception {
        try (PrintWriter w = new PrintWriter(new FileWriter(out.toFile()))) {
            w.println("block,dataset,variant,model,selector,detector,seed,"
                    + "instance_index,event_type,"
                    + "kept_count,surgical_count,full_replacement_count,no_replacement_count,"
                    + "ext_keep_count,ext_full_count,"
                    + "per_learner_action,per_learner_overlap,per_learner_subspace");
            for (RunArtifacts ra : runs) {
                RunResult r = ra.result();
                List<RunDetailedRecorder.AdaptationRow> rows = new ArrayList<>(ra.recorder().adaptations);
                rows.sort(Comparator.comparingLong(a -> a.instanceIndex));
                for (RunDetailedRecorder.AdaptationRow row : rows) {
                    w.printf(Locale.ROOT,
                            "%s,%s,%s,%s,%s,%s,%d,%d,%s,%d,%d,%d,%d,%d,%d,%s,%s,%s%n",
                            r.blockId(), r.dataset(), r.variant(), r.model(), r.selector(), r.detector(),
                            r.seed(), row.instanceIndex, row.eventType,
                            row.keptCount, row.surgicalCount,
                            row.fullReplacementCount, row.noReplacementCount,
                            row.extKeepCount, row.extFullCount,
                            row.perLearnerAction == null ? "" : row.perLearnerAction,
                            row.perLearnerOverlap == null ? "" : row.perLearnerOverlap,
                            row.perLearnerSubspace == null ? "" : row.perLearnerSubspace);
                }
            }
        }
    }

    /** Per-block tests (see BlockStatisticalAnalysis); a failing block is logged and skipped. */
    private static void writeStatisticalTests(ExperimentConfig cfg, List<RunArtifacts> sorted) throws Exception {
        Map<String, List<RunArtifacts>> byBlock = new LinkedHashMap<>();
        for (RunArtifacts ra : sorted) {
            if (!ra.ok()) continue;
            byBlock.computeIfAbsent(ra.result().blockId(), k -> new ArrayList<>()).add(ra);
        }
        if (byBlock.isEmpty()) {
            System.err.println("[Unified] no OK runs — skipping statistical analysis.");
            return;
        }
        BlockStatisticalAnalysis analyser = new BlockStatisticalAnalysis(cfg.statisticalAlpha);
        for (Map.Entry<String, List<RunArtifacts>> e : byBlock.entrySet()) {
            Path folder = blockFolder(cfg, e.getKey()).resolve("stat_tests");
            try {
                analyser.analyseBlock(e.getKey(), e.getValue(), folder);
                System.out.println("[Unified] stat tests " + e.getKey() + " -> " + folder);
            } catch (Exception ex) {
                System.err.println("[Unified] stat tests for " + e.getKey() + " failed: " + ex);
            }
        }
    }

    private static String joinPipe(int[] vs) {
        if (vs == null || vs.length == 0) return "";
        StringJoiner sj = new StringJoiner("|");
        for (int v : vs) sj.add(Integer.toString(v));
        return sj.toString();
    }

    @FunctionalInterface
    private interface ToDouble { double apply(RunArtifacts r); }

    private static double[] doubles(List<RunArtifacts> rs, ToDouble f) {
        double[] out = new double[rs.size()];
        for (int i = 0; i < rs.size(); i++) out[i] = f.apply(rs.get(i));
        return out;
    }

    private static double mean(double[] x) {
        if (x.length == 0) return 0.0;
        double s = 0.0;
        for (double v : x) s += v;
        return s / x.length;
    }

    /** Sample standard deviation (n - 1); 0 for fewer than 2 values. */
    private static double std(double[] x) {
        if (x.length < 2) return 0.0;
        double m = mean(x), s = 0.0;
        for (double v : x) s += (v - m) * (v - m);
        return Math.sqrt(s / (x.length - 1));
    }

    private static double meanNan(double[] x) {
        double s = 0.0; int n = 0;
        for (double v : x) if (Double.isFinite(v)) { s += v; n++; }
        return n == 0 ? Double.NaN : s / n;
    }

    private static double stdNan(double[] x) {
        double m = meanNan(x);
        if (Double.isNaN(m)) return Double.NaN;
        double s = 0.0; int n = 0;
        for (double v : x) if (Double.isFinite(v)) { s += (v - m) * (v - m); n++; }
        return n < 2 ? 0.0 : Math.sqrt(s / (n - 1));
    }

    private static String fmt(double v) {
        return Double.isNaN(v) ? "NaN" : String.format(Locale.ROOT, "%.6f", v);
    }
}
