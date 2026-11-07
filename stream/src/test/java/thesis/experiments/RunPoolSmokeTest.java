package thesis.experiments;

import thesis.experiments.config.ExperimentConfig;
import thesis.experiments.config.ExperimentConfig.Block;
import thesis.experiments.config.ExperimentConfig.DatasetSpec;
import thesis.experiments.config.ExperimentConfig.VariantSpec;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * A run shared by several blocks is computed once and reported identically in each of them. Runs a
 * tiny two-block matrix (3 000 SEA rows) end to end into a temporary directory.
 */
public class RunPoolSmokeTest {

    private static int passed = 0, failed = 0;

    private static void report(String name, boolean ok) {
        if (ok) passed++; else failed++;
        System.out.println("  [" + (ok ? "PASSED" : "FAILED") + "] " + name);
    }

    private static DatasetSpec sea(String name) {
        DatasetSpec d = new DatasetSpec();
        d.name = name;
        d.generator = "SEA";
        d.n = 3000;
        d.numDrifts = 2;
        return d;
    }

    private static VariantSpec variant(String name, String model, String selector, String detector) {
        VariantSpec v = new VariantSpec();
        v.name = name;
        v.model = model;
        v.selector = selector;
        v.detector = detector;
        return v;
    }

    private static Block block(String id, List<DatasetSpec> ds, List<VariantSpec> vs) {
        Block b = new Block();
        b.id = id;
        b.outputFile = id + ".csv";
        b.datasets = ds;
        b.variants = vs;
        return b;
    }

    public static void main(String[] args) throws Exception {
        Path out = Files.createTempDirectory("runpool");
        ExperimentConfig cfg = new ExperimentConfig();
        cfg.outputDir = out.toString();
        cfg.warmup = 500;
        cfg.windowSize = 500;
        cfg.numThreads = 2;
        cfg.defaultMaxInstances = 3000;
        cfg.seeds = new ArrayList<>(List.of(1, 2));

        // A: HT and HT+S1 on SEA. B: the same HT under another name, HT with another detector,
        // and the same SEA spec under another dataset name.
        cfg.blocks.add(block("A", List.of(sea("SEA")),
                List.of(variant("HT", "HT", "NONE", "ADWIN"), variant("HT+S1", "HT", "S1", "ADWIN"))));
        cfg.blocks.add(block("B", List.of(sea("SEA"), sea("SEA-copy")),
                List.of(variant("HT+ADWIN", "HT", "NONE", "ADWIN"), variant("HT+DDM", "HT", "NONE", "DDM"))));

        List<UnifiedStreamExperimentRunner.WorkItem> work = UnifiedStreamExperimentRunner.expandWork(cfg);
        Map<String, List<UnifiedStreamExperimentRunner.WorkItem>> byKey =
                UnifiedStreamExperimentRunner.groupByRunKey(work);
        // Block runs: A 1x2x2 = 4, B 2x2x2 = 8. Unique: HT/ADWIN (2 seeds), HT+S1 (2), HT/DDM (2) = 6.
        report("12 block runs collapse to 6 unique runs (got " + work.size() + " -> " + byKey.size() + ")",
                work.size() == 12 && byKey.size() == 6);

        VariantSpec other = variant("HT", "HT", "NONE", "ADWIN");
        other.pidB2 = 16;
        report("a changed parameter gives a different run key",
                !UnifiedStreamExperimentRunner.runKey(sea("SEA"), other, 1)
                        .equals(UnifiedStreamExperimentRunner.runKey(sea("SEA"), variant("HT", "HT", "NONE", "ADWIN"), 1)));
        DatasetSpec noGenerator = sea("STAGGER");
        noGenerator.generator = null;
        report("a dataset without generator keys on the generator its name resolves to",
                !UnifiedStreamExperimentRunner.runKey(noGenerator, other, 1)
                        .equals(UnifiedStreamExperimentRunner.runKey(sea("SEA"), other, 1)));

        new UnifiedStreamExperimentRunner().run(cfg);

        Map<String, String> metricsByRun = new HashMap<>();
        for (String block : List.of("A", "B")) {
            List<String> lines = Files.readAllLines(out.resolve("runs_raw.csv"));
            String[] header = lines.get(0).split(",");
            int iBlock = indexOf(header, "block"), iDs = indexOf(header, "dataset"),
                    iVar = indexOf(header, "variant"), iSeed = indexOf(header, "seed"),
                    iKappa = indexOf(header, "kappa"), iAcc = indexOf(header, "accuracy");
            for (String line : lines.subList(1, lines.size())) {
                String[] c = line.split(",");
                if (!c[iBlock].equals(block)) continue;
                metricsByRun.put(c[iBlock] + "|" + c[iDs] + "|" + c[iVar] + "|" + c[iSeed], c[iKappa] + "/" + c[iAcc]);
            }
        }
        report("every block run is reported (got " + metricsByRun.size() + " of 12)", metricsByRun.size() == 12);
        boolean same = true;
        for (int seed : new int[]{1, 2}) {
            String a = metricsByRun.get("A|SEA|HT|" + seed);
            same &= a != null
                    && a.equals(metricsByRun.get("B|SEA|HT+ADWIN|" + seed))
                    && a.equals(metricsByRun.get("B|SEA-copy|HT+ADWIN|" + seed));
        }
        report("shared run has identical kappa/accuracy in both blocks and under both names", same);
        report("windows.csv is written for both blocks",
                Files.exists(out.resolve("A").resolve("windows.csv")) && Files.exists(out.resolve("B").resolve("windows.csv")));

        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        if (failed > 0) System.exit(1);
    }

    private static int indexOf(String[] header, String name) {
        for (int i = 0; i < header.length; i++) if (header[i].equals(name)) return i;
        throw new IllegalStateException("column not found: " + name);
    }
}
