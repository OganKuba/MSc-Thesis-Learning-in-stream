package thesis.models;

import moa.MOAObject;
import moa.core.SizeOf;

/**
 * Model memory via MOA's {@code measureByteSize}, which needs the sizeofag Java agent
 * (run_experiments.sh adds it). Without the agent sizes are {@link #UNAVAILABLE}.
 */
public final class ModelSize {

    public static final long UNAVAILABLE = -1L;

    private ModelSize() {}

    /** True if the sizeof agent is loaded. */
    public static boolean agentAvailable() {
        try {
            return SizeOf.sizeOf(new Object()) >= 0L;
        } catch (Throwable t) {
            return false;
        }
    }

    public static long of(MOAObject o) {
        if (o == null) return 0L;
        try {
            long b = o.measureByteSize();
            return b < 0L ? UNAVAILABLE : b;
        } catch (Throwable t) {
            return UNAVAILABLE;
        }
    }

    /** Size of the whole object graph reachable from {@code o} (shared objects counted once). */
    public static long ofGraph(Object o) {
        if (o == null) return 0L;
        try {
            long b = SizeOf.fullSizeOf(o);
            return b < 0L ? UNAVAILABLE : b;
        } catch (Throwable t) {
            return UNAVAILABLE;
        }
    }
}
