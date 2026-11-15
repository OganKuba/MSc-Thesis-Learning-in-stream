package thesis.evaluation.stats;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/** Writes Friedman/Nemenyi results as CSV files for critical-difference diagrams. */
public class CDDiagramExporter {

    /** One row per method with its average rank; the header comment holds n, alpha and CD. */
    public static void writeRanks(Path file, List<String> methodNames, double[] averageRanks,
                                  double criticalDifference, int numDatasets, double alpha) throws IOException {
        if (file == null) throw new IllegalArgumentException("file == null");
        if (methodNames == null || averageRanks == null) throw new IllegalArgumentException("null inputs");
        if (methodNames.size() != averageRanks.length) {
            throw new IllegalArgumentException("methodNames and averageRanks must match length");
        }
        ensureParent(file);
        try (BufferedWriter bw = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            bw.write(String.format(Locale.ROOT,
                    "# n_datasets=%d alpha=%.4f CD=%.6f", numDatasets, alpha, criticalDifference));
            bw.newLine();
            bw.write("method,avg_rank");
            bw.newLine();
            for (int i = 0; i < methodNames.size(); i++) {
                bw.write(escape(methodNames.get(i)) + "," + fmt(averageRanks[i]));
                bw.newLine();
            }
        }
    }

    /** Ranks per dataset (rows) and method (columns). */
    public static void writeRankMatrix(Path file, List<String> datasetNames, List<String> methodNames,
                                       double[][] ranks) throws IOException {
        if (file == null) throw new IllegalArgumentException("file == null");
        if (ranks == null || ranks.length == 0) throw new IllegalArgumentException("ranks empty");
        if (ranks.length != datasetNames.size()) throw new IllegalArgumentException("rows mismatch");
        if (ranks[0].length != methodNames.size()) throw new IllegalArgumentException("cols mismatch");
        ensureParent(file);
        try (BufferedWriter bw = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            bw.write("dataset");
            for (String m : methodNames) bw.write("," + escape(m));
            bw.newLine();
            for (int i = 0; i < ranks.length; i++) {
                if (ranks[i] == null || ranks[i].length != methodNames.size()) {
                    throw new IllegalArgumentException("ragged ranks at row " + i);
                }
                bw.write(escape(datasetNames.get(i)));
                for (int j = 0; j < ranks[i].length; j++) bw.write("," + fmt(ranks[i][j]));
                bw.newLine();
            }
        }
    }

    /** One row per method pair: rank difference and whether it exceeds the CD. */
    public static void writePairwiseSignificance(Path file, List<String> methodNames,
                                                 boolean[][] significant, double[][] rankDifferences,
                                                 double criticalDifference) throws IOException {
        if (file == null) throw new IllegalArgumentException("file == null");
        if (methodNames == null || significant == null || rankDifferences == null) {
            throw new IllegalArgumentException("null inputs");
        }
        int k = methodNames.size();
        if (significant.length != k || rankDifferences.length != k) {
            throw new IllegalArgumentException("matrix size != methodNames.size");
        }
        ensureParent(file);
        try (BufferedWriter bw = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            bw.write(String.format(Locale.ROOT, "# CD=%.6f", criticalDifference));
            bw.newLine();
            bw.write("method_a,method_b,rank_diff,significant");
            bw.newLine();
            for (int i = 0; i < k; i++) {
                for (int j = i + 1; j < k; j++) {
                    bw.write(escape(methodNames.get(i)) + "," + escape(methodNames.get(j)) + ","
                            + fmt(rankDifferences[i][j]) + "," + significant[i][j]);
                    bw.newLine();
                }
            }
        }
    }

    private static void ensureParent(Path file) throws IOException {
        Path parent = file.toAbsolutePath().getParent();
        if (parent != null) Files.createDirectories(parent);
    }

    private static String fmt(double v) {
        if (!Double.isFinite(v)) return "";
        return String.format(Locale.ROOT, "%.6f", v);
    }

    /** CSV quoting for names containing commas, quotes or newlines. */
    private static String escape(String s) {
        if (s == null) return "";
        if (s.indexOf(',') < 0 && s.indexOf('"') < 0 && s.indexOf('\n') < 0) return s;
        return "\"" + s.replace("\"", "\"\"") + "\"";
    }
}