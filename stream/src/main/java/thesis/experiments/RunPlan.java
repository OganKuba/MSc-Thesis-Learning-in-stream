package thesis.experiments;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import thesis.experiments.config.ExperimentConfig;
import thesis.experiments.config.ExperimentConfig.Block;
import thesis.experiments.config.ExperimentConfig.DatasetSpec;
import thesis.experiments.config.ExperimentConfig.VariantSpec;
import thesis.experiments.output.RunArtifacts;
import thesis.experiments.output.RunResult;

import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * Which runs to compute: expands the config into block runs, groups block runs that are the same
 * run, and copies each computed run back to every block that uses it.
 */
final class RunPlan {

    private RunPlan() {}

    record WorkItem(Block block, DatasetSpec ds, VariantSpec v, int seed) {}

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

    static String runKey(DatasetSpec ds, VariantSpec v, int seed) {
        ObjectMapper m = ExperimentConfig.mapper();
        ObjectNode vn = m.valueToTree(v);
        vn.remove("name");
        ObjectNode dn = m.valueToTree(ds);
        dn.remove("name");
        if (!ds.isArff()) dn.put("generator", ds.generator == null ? ds.name : ds.generator);
        return vn + "|" + dn + "|" + seed;
    }

    static Map<String, List<WorkItem>> groupByRunKey(List<WorkItem> work) {
        Map<String, List<WorkItem>> byKey = new LinkedHashMap<>();
        for (WorkItem wi : work) {
            byKey.computeIfAbsent(runKey(wi.ds(), wi.v(), wi.seed()), k -> new ArrayList<>()).add(wi);
        }
        return byKey;
    }

    /** Copies each computed run to every block (and variant/dataset name) that uses it. */
    static ConcurrentLinkedQueue<RunArtifacts> fanOut(ConcurrentLinkedQueue<RunArtifacts> computed,
                                                      Map<String, List<WorkItem>> byKey) {
        Map<String, RunArtifacts> byRepresentative = new HashMap<>();
        for (RunArtifacts ra : computed) {
            RunResult r = ra.result();
            byRepresentative.put(r.blockId() + "|" + r.dataset() + "|" + r.variant() + "|" + r.seed(), ra);
        }
        ConcurrentLinkedQueue<RunArtifacts> out = new ConcurrentLinkedQueue<>();
        for (List<WorkItem> group : byKey.values()) {
            WorkItem rep = group.get(0);
            RunArtifacts ra = byRepresentative.get(
                    rep.block().id + "|" + rep.ds().name + "|" + rep.v().name + "|" + rep.seed());
            if (ra == null) continue;
            for (WorkItem wi : group) {
                out.add(wi == rep ? ra : new RunArtifacts(
                        ra.result().relabel(wi.block().id, wi.ds().name, wi.v().name), ra.recorder()));
            }
        }
        return out;
    }
}
