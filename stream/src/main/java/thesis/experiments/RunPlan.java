package thesis.experiments;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import thesis.experiments.config.ExperimentConfig;
import thesis.experiments.config.ExperimentConfig.Block;
import thesis.experiments.config.ExperimentConfig.DatasetSpec;
import thesis.experiments.config.ExperimentConfig.VariantSpec;
import thesis.experiments.output.RunArtifacts;

import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Which runs to compute: expands the config into block runs, groups block runs that are the same
 * run, and copies each computed run back to every block that uses it.
 */
final class RunPlan {

    private RunPlan() {}

    /** One block run: a dataset and a variant of a block, with one seed. */
    record WorkItem(Block block, DatasetSpec ds, VariantSpec v, int seed) {}

    /** All block runs in config order; missing ARFF files are skipped or fatal (skip_missing_arff). */
    static List<WorkItem> expandWork(ExperimentConfig cfg) {
        List<WorkItem> work = new ArrayList<>();
        for (Block b : cfg.blocks) {
            for (DatasetSpec ds : b.datasets) {
                if (ds.isArff() && (ds.path == null || !Files.exists(Paths.get(ds.path)))) {
                    if (cfg.skipMissingArff) {
                        System.err.printf("[Unified] missing ARFF, skip: %s [%s] path=%s%n",
                                ds.name, b.id, ds.path);
                        continue;
                    }
                    throw new RuntimeException("ARFF not found: " + ds.path);
                }
                for (VariantSpec v : b.variants) {
                    for (int seed : cfg.seeds) work.add(new WorkItem(b, ds, v, seed));
                }
            }
        }
        return work;
    }

    /**
     * Identity of a run: every variant and dataset setting except the names, plus the seed. Two
     * block runs with the same key produce the same result, so it is computed once.
     */
    static String runKey(DatasetSpec ds, VariantSpec v, int seed) {
        ObjectMapper m = ExperimentConfig.mapper();
        ObjectNode vn = m.valueToTree(v);
        vn.remove("name");
        ObjectNode dn = m.valueToTree(ds);
        dn.remove("name");
        if (!ds.isArff()) dn.put("generator", ds.generator == null ? ds.name : ds.generator);
        return vn + "|" + dn + "|" + seed;
    }

    /** Groups block runs by run key, keeping config order. */
    static Map<String, List<WorkItem>> groupByRunKey(List<WorkItem> work) {
        Map<String, List<WorkItem>> byKey = new LinkedHashMap<>();
        for (WorkItem wi : work) {
            byKey.computeIfAbsent(runKey(wi.ds(), wi.v(), wi.seed()), k -> new ArrayList<>()).add(wi);
        }
        return byKey;
    }

    /** The run actually computed for each group: its first block run. */
    static List<WorkItem> representatives(List<List<WorkItem>> groups) {
        List<WorkItem> reps = new ArrayList<>(groups.size());
        for (List<WorkItem> group : groups) reps.add(group.get(0));
        return reps;
    }

    /**
     * Copies each computed run to every block (and variant/dataset name) that uses it.
     * {@code computed.get(i)} is the run of the representative of {@code groups.get(i)}.
     */
    static List<RunArtifacts> fanOut(List<List<WorkItem>> groups, List<RunArtifacts> computed) {
        if (computed.size() != groups.size())
            throw new IllegalStateException(computed.size() + " results for " + groups.size() + " runs");
        List<RunArtifacts> out = new ArrayList<>();
        for (int i = 0; i < groups.size(); i++) {
            List<WorkItem> group = groups.get(i);
            WorkItem rep = group.get(0);
            RunArtifacts ra = computed.get(i);
            for (WorkItem wi : group) {
                out.add(wi == rep ? ra : new RunArtifacts(
                        ra.result().relabel(wi.block().id, wi.ds().name, wi.v().name), ra.recorder()));
            }
        }
        return out;
    }
}
