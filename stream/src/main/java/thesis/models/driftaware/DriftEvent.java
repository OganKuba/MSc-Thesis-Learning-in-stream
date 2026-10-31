package thesis.models.driftaware;

import java.util.Set;

/** DA-SRP external drift reaction at a given instance. */
public record DriftEvent(long instanceIdx, Set<Integer> driftingFeatures, DriftActionSummary summary) {}
