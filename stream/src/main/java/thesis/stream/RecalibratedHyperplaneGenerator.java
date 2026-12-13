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
import moa.streams.InstanceStream;
import moa.tasks.TaskMonitor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.Random;
import java.util.stream.IntStream;

/**
 * One concept of the local feature-drift stream: a stationary hyperplane whose class depends on the
 * true feature values, observed either directly or with a fixed subset of features recalibrated.
 *
 * <p>Features x are uniform on [0, 1]; class 1 when {@code sum w_i x_i >= sum w_i / 2} (as MOA's
 * HyperplaneGenerator), with {@code labelNoise} of the labels flipped. The weights come from
 * {@code modelSeed}, so every concept of a run shares one hyperplane. In the recalibrated concept the
 * {@code numDrift} features with the largest weights are observed as {@code 0.5 x + 0.5}, as after a
 * sensor recalibration: their distribution moves to [0.5, 1] and the learned split points no longer
 * fit, while the other features and the true labelling rule do not change. The mapping is
 * one-to-one, so the information is still there and a model can relearn it.
 */
final class RecalibratedHyperplaneGenerator extends AbstractOptionHandler implements InstanceStream {

    static final double SCALE = 0.5, OFFSET = 0.5;

    private final int numAtts;
    private final int instanceSeed;
    private final double labelNoise;
    private final double[] weights;
    private final double threshold;
    private final boolean[] recalibrated;
    private Random rng;
    private InstancesHeader header;

    RecalibratedHyperplaneGenerator(int modelSeed, int instanceSeed, int numAtts, int numDrift,
                                    boolean recalibratedConcept, double labelNoise) {
        if (numAtts < 1) throw new IllegalArgumentException("numAtts must be >= 1");
        if (numDrift < 1 || numDrift > numAtts) throw new IllegalArgumentException("numDrift must be in [1, numAtts]");
        this.numAtts = numAtts;
        this.instanceSeed = instanceSeed;
        this.labelNoise = labelNoise;
        Random model = new Random(modelSeed);
        weights = new double[numAtts];
        for (int i = 0; i < numAtts; i++) weights[i] = model.nextDouble();
        threshold = Arrays.stream(weights).sum() / 2.0;
        recalibrated = new boolean[numAtts];
        if (recalibratedConcept) {
            for (int f : driftingFeatures(weights, numDrift)) recalibrated[f] = true;
        }
        rng = new Random(instanceSeed);
        buildHeader();
    }

    /** The {@code numDrift} features with the largest weights (ties by index). */
    static int[] driftingFeatures(double[] weights, int numDrift) {
        return IntStream.range(0, weights.length).boxed()
                .sorted(Comparator.comparingDouble((Integer i) -> -weights[i]).thenComparing(i -> i))
                .limit(numDrift).mapToInt(Integer::intValue).sorted().toArray();
    }

    private void buildHeader() {
        ArrayList<Attribute> attrs = new ArrayList<>();
        for (int i = 0; i < numAtts; i++) attrs.add(new Attribute("att" + (i + 1)));
        attrs.add(new Attribute("class", Arrays.asList("class1", "class2")));
        Instances ins = new Instances("RecalibratedHyperplane", attrs, 0);
        ins.setClassIndex(numAtts);
        header = new InstancesHeader(ins);
    }

    @Override public InstancesHeader getHeader()        { return header; }
    @Override public long estimatedRemainingInstances() { return -1; }
    @Override public boolean hasMoreInstances()         { return true; }
    @Override public boolean isRestartable()            { return true; }
    @Override public void restart()                     { rng = new Random(instanceSeed); }

    @Override
    public Example<Instance> nextInstance() {
        double[] values = new double[numAtts + 1];
        double sum = 0.0;
        for (int i = 0; i < numAtts; i++) {
            double x = rng.nextDouble();
            sum += weights[i] * x;
            values[i] = recalibrated[i] ? SCALE * x + OFFSET : x;
        }
        int cls = sum >= threshold ? 0 : 1;
        if (rng.nextDouble() < labelNoise) cls = 1 - cls;
        values[numAtts] = cls;
        Instance out = new DenseInstance(1.0, values);
        out.setDataset(header);
        return new InstanceExample(out);
    }

    @Override public void getDescription(StringBuilder sb, int indent) { sb.append("RecalibratedHyperplaneGenerator"); }

    @Override protected void prepareForUseImpl(TaskMonitor m, ObjectRepository r) { }
}
