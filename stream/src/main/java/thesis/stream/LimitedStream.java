package thesis.stream;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.core.Example;
import moa.core.ObjectRepository;
import moa.options.AbstractOptionHandler;
import moa.options.OptionHandler;
import moa.streams.InstanceStream;
import moa.tasks.TaskMonitor;

/** Ends a stream after {@code limit} instances. */
final class LimitedStream extends AbstractOptionHandler
        implements InstanceStream {

    private final InstanceStream base;
    private final long limit;
    private long emitted;

    LimitedStream(InstanceStream base, long limit) {
        this.base = base;
        this.limit = limit;
        this.emitted = 0;
    }

    @Override public InstancesHeader getHeader()        { return base.getHeader(); }
    @Override public boolean isRestartable()             { return base.isRestartable(); }

    @Override
    public long estimatedRemainingInstances() {
        long rem = limit - emitted;
        long baseRem = base.estimatedRemainingInstances();
        if (baseRem < 0) return rem;
        return Math.min(rem, baseRem);
    }

    @Override
    public boolean hasMoreInstances() {
        return emitted < limit && base.hasMoreInstances();
    }

    @Override
    public Example<Instance> nextInstance() {
        emitted++;
        return base.nextInstance();
    }

    @Override
    public void restart() {
        base.restart();
        emitted = 0;
    }

    @Override public void getDescription(StringBuilder sb, int indent) { sb.append("LimitedStream"); }

    @Override
    protected void prepareForUseImpl(TaskMonitor m, ObjectRepository r) {
        if (base instanceof OptionHandler) {
            ((OptionHandler) base).prepareForUse();
        }
    }
}
