package thesis.models.driftaware;

import java.util.Set;

/** DA-SRP external drift reaction at a given instance (1-based count of trained rows). */
public record DriftEvent(long instanceIdx, Set<Integer> driftingFeatures, DriftActionSummary summary) {}
