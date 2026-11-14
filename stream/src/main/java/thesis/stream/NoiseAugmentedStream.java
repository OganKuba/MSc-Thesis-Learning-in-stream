package thesis.stream;

import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.DenseInstance;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.core.Example;
import moa.core.InstanceExample;
import moa.core.ObjectRepository;
import moa.options.AbstractOptionHandler;
import moa.options.OptionHandler;
import moa.streams.InstanceStream;
import moa.tasks.TaskMonitor;

import java.util.ArrayList;
import java.util.Random;

/** Adds {@code nNoise} uniform [0,1) noise attributes after the original ones; the class stays last. */
final class NoiseAugmentedStream extends AbstractOptionHandler
        implements InstanceStream {

    private final InstanceStream base;
    private final int nNoise;
    private final int seed;
    private Random rng;
    private InstancesHeader augmentedHeader;
    private int newClassIndex;

    NoiseAugmentedStream(InstanceStream base, int nNoise, int seed) {
        this.base = base;
        this.nNoise = nNoise;
        this.seed = seed;
        this.rng = new Random(seed);
        buildHeader();
    }

    private void buildHeader() {
        InstancesHeader src = base.getHeader();
        ArrayList<Attribute> attrs = new ArrayList<>();
        int origClass = src.classIndex();

        for (int i = 0; i < src.numAttributes(); i++) {
            if (i == origClass) continue;
            attrs.add(src.attribute(i));
        }
        for (int i = 0; i < nNoise; i++) {
            attrs.add(new Attribute("noise_" + i));
        }
        attrs.add(src.classAttribute());
        newClassIndex = attrs.size() - 1;

        Instances ins = new Instances(src.getRelationName() + "_noise" + nNoise,
                attrs, 0);
        ins.setClassIndex(newClassIndex);
        augmentedHeader = new InstancesHeader(ins);
    }

    @Override public InstancesHeader getHeader()         { return augmentedHeader; }
    @Override public long estimatedRemainingInstances()  { return base.estimatedRemainingInstances(); }
    @Override public boolean hasMoreInstances()          { return base.hasMoreInstances(); }
    @Override public boolean isRestartable()             { return base.isRestartable(); }

    @Override
    public void restart() {
        base.restart();
        this.rng = new Random(seed);
    }

    @Override
    public Example<Instance> nextInstance() {
        Instance src = base.nextInstance().getData();
        int origClass = src.classIndex();
        double[] values = new double[augmentedHeader.numAttributes()];
        int idx = 0;
        for (int i = 0; i < src.numAttributes(); i++) {
            if (i == origClass) continue;
            values[idx++] = src.value(i);
        }
        for (int i = 0; i < nNoise; i++) {
            values[idx++] = rng.nextDouble();
        }
        values[newClassIndex] = src.classValue();

        Instance out = new DenseInstance(1.0, values);
        out.setDataset(augmentedHeader);
        return new InstanceExample(out);
    }

    @Override public void getDescription(StringBuilder sb, int indent) { sb.append("NoiseAugmentedStream"); }

    @Override
    protected void prepareForUseImpl(TaskMonitor m, ObjectRepository r) {
        if (base instanceof OptionHandler) {
            ((OptionHandler) base).prepareForUse();
        }
    }
}
