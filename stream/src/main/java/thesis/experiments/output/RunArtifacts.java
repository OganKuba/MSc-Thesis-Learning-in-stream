package thesis.experiments.output;

/** Run result plus its detailed recorder (null for failed runs). */
public record RunArtifacts(RunResult result, RunDetailedRecorder recorder) {
    public boolean ok() { return "OK".equals(result.status()); }
}
