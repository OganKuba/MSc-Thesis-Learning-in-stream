package thesis.models;

import moa.MOAObject;
import moa.core.SizeOf;

/**
 * Model memory via MOA's {@code measureByteSize}, which needs the sizeofag Java agent and, on
 * JDK 9+, {@link #REQUIRED_JVM_OPTS} (run_experiments.sh adds both). Without the agent, or when the
 * agent cannot look inside JDK classes, sizes are {@link #UNAVAILABLE}: without the options it
 * silently stops at java.util collections and under-counts trees 20-100x.
 */
public final class ModelSize {

    public static final long UNAVAILABLE = -1L;

    /** JVM options that let sizeof traverse JDK collections (module encapsulation, JDK 9+). */
    public static final String REQUIRED_JVM_OPTS = "--add-opens java.base/java.util=ALL-UNNAMED "
            + "--add-opens java.base/java.lang=ALL-UNNAMED "
            + "--add-opens java.base/java.util.concurrent=ALL-UNNAMED "
            + "--add-opens java.base/java.util.concurrent.atomic=ALL-UNNAMED";

    private static volatile Boolean deep;

    private ModelSize() {}

    /** True if the sizeof agent is loaded. */
    public static boolean agentAvailable() {
        try {
            return SizeOf.sizeOf(new Object()) >= 0L;
        } catch (Throwable t) {
            return false;
        }
    }

    /**
     * True if the agent measures inside JDK collections: a list of 1000 boxed integers must come
     * out well above 10 kB (about 24 bytes without {@link #REQUIRED_JVM_OPTS}). Checked once.
     */
    public static boolean deepMeasurementWorks() {
        Boolean d = deep;
        if (d == null) {
            boolean ok;
            try {
                java.util.ArrayList<Integer> probe = new java.util.ArrayList<>();
                for (int i = 0; i < 1000; i++) probe.add(i * 1000);
                ok = agentAvailable() && SizeOf.fullSizeOf(probe) > 10_000L;
            } catch (Throwable t) {
                ok = false;
            }
            deep = d = ok;
        }
        return d;
    }

    public static long of(MOAObject o) {
        if (o == null) return 0L;
        if (!deepMeasurementWorks()) return UNAVAILABLE;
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
        if (!deepMeasurementWorks()) return UNAVAILABLE;
        try {
            long b = SizeOf.fullSizeOf(o);
            return b < 0L ? UNAVAILABLE : b;
        } catch (Throwable t) {
            return UNAVAILABLE;
        }
    }
}
