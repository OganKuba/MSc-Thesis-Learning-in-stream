package thesis.models.baseline;

import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.DenseInstance;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.streams.generators.SEAGenerator;
import thesis.discretization.PiDDiscretizer;
import thesis.models.FeatureSpace;
import thesis.models.FilteredHeaderBuilder;
import thesis.models.ModelWrapper;
import thesis.selection.AdaptiveCount;
import thesis.selection.FeatureSelector;
import thesis.selection.StaticFeatureSelector;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

public class WrapperSelectionSmokeTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=".repeat(70));
        System.out.println("WRAPPER / FEATURESELECTOR SMOKE TESTS");
        System.out.println("=".repeat(70));

        testHTReducedHeaderArity();
        testARFReducedHeaderArity();
        testSRPReducedHeaderArity();

        testHTSelectionChangesModelInput();
        testARFSelectionChangesModelInput();
        testSRPSelectionChangesModelInput();
        testSameWidthSwapKeepsPositions();
        testRebuildWarmStartsOnRecentRows();

        testHTPredictUsesFilteredAttrs();
        testARFPredictUsesFilteredAttrs();
        testSRPPredictUsesFilteredAttrs();

        testHTKEqualsOneVsFullDiffers();
        testARFKEqualsOneVsFullDiffers();
        testSRPKEqualsOneVsFullDiffers();

        testHTTrainNeverSeesFullVector();
        testARFTrainNeverSeesFullVector();
        testSRPTrainNeverSeesFullVector();

        testWrappersDoNotDriveSelector();

        System.out.println("=".repeat(70));
        System.out.printf("RESULT: %d passed, %d failed%n", passed, failed);
        System.out.println("=".repeat(70));
        if (failed > 0) System.exit(1);
    }

    // helpers

    private static InstancesHeader makeHeader(int F, int numClasses, int classPos) {
        ArrayList<Attribute> attrs = new ArrayList<>(F + 1);
        ArrayList<String> classVals = new ArrayList<>();
        for (int c = 0; c < numClasses; c++) classVals.add("c" + c);
        for (int i = 0; i < F + 1; i++) {
            if (i == classPos) attrs.add(new Attribute("class", classVals));
            else attrs.add(new Attribute("f" + i));
        }
        Instances ins = new Instances("synthetic", attrs, 0);
        ins.setClassIndex(classPos);
        return new InstancesHeader(ins);
    }

    private static Instance makeInstance(InstancesHeader h, double[] v) {
        Instance i = new DenseInstance(1.0, v);
        i.setDataset(h);
        return i;
    }

    private static double[][] sea(int n, int[] outLabels, long seed) {
        SEAGenerator g = new SEAGenerator();
        g.instanceRandomSeedOption.setValue((int) seed);
        g.functionOption.setValue(1);
        g.balanceClassesOption.setValue(false);
        g.noisePercentageOption.setValue(10);
        g.prepareForUse();
        double[][] out = new double[n][3];
        for (int i = 0; i < n; i++) {
            Instance inst = g.nextInstance().getData();
            for (int f = 0; f < 3; f++) out[i][f] = inst.value(f);
            outLabels[i] = (int) inst.classValue();
        }
        return out;
    }

    /** An S1 selector fixed to features 0..K-1 (on the SEA data features 0 and 1 are informative). */
    private static FeatureSelector trainedSelector(int F, int numClasses,
                                                   double[][] win, int[] y, int K) {
        StaticFeatureSelector sel = new StaticFeatureSelector(F, numClasses,
                new PiDDiscretizer(F, numClasses), new AdaptiveCount(0.10, 200, 1));
        int[] first = new int[K];
        for (int i = 0; i < K; i++) first[i] = i;
        sel.initializeWith(first);
        return sel;
    }

    private static Instance fullInstance(InstancesHeader h, double[] feats, int label) {
        double[] vals = new double[h.numAttributes()];
        for (int f = 0; f < feats.length; f++) vals[f] = feats[f];
        vals[h.classIndex()] = label;
        return makeInstance(h, vals);
    }

    private static final class RecordingSelector implements FeatureSelector {
        private int[] selection;
        private final int F, C;
        int updateCalls = 0;
        boolean lastDriftAlarm = false;
        Set<Integer> lastDriftFeats = Set.of();

        RecordingSelector(int F, int C, int[] initialSelection) {
            this.F = F;
            this.C = C;
            this.selection = initialSelection.clone();
        }

        @Override public boolean isInitialized()        { return true; }
        @Override public int[]   getSelectedFeatures()  { return selection.clone(); }
        @Override public int     getNumFeatures()       { return F; }

        @Override public void initialize(double[][] win, int[] y) { /* no-op */ }

        @Override
        public void update(double[] feats, int label,
                           boolean driftAlarm, Set<Integer> driftingFeatures) {
            updateCalls++;
            lastDriftAlarm = driftAlarm;
            lastDriftFeats = driftingFeatures == null ? Set.of() : driftingFeatures;
        }

        void setSelection(int[] s) { this.selection = s.clone(); }
    }

    // 1. Reduced header arity = K+1

    private static void testHTReducedHeaderArity() {
        int F = 5, K = 2;
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector sel = new RecordingSelector(F, 2, new int[]{1, 3});
        HoeffdingTreeWrapper m = new HoeffdingTreeWrapper(sel, h, 200, 0.01, 1);
        Instance probe = fullInstance(h, new double[]{1, 2, 3, 4, 5}, 0);
        Instance filt = FilteredHeaderBuilder.filteredInstance(probe,
                new FeatureSpace(h), m.getCurrentSelection(),
                FilteredHeaderBuilder.build(new FeatureSpace(h), m.getCurrentSelection(), "_p"));
        report("HT reduced view has K+1 attrs (got " + filt.numAttributes() + ")",
                filt.numAttributes() == K + 1);
    }

    private static void testARFReducedHeaderArity() {
        int F = 5, K = 3;
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector sel = new RecordingSelector(F, 2, new int[]{0, 2, 4});
        ARFWrapper m = new ARFWrapper(sel, h, 3, 6.0, true, 1);
        Instance probe = fullInstance(h, new double[]{1, 2, 3, 4, 5}, 0);
        Instance filt = FilteredHeaderBuilder.filteredInstance(probe,
                new FeatureSpace(h), m.getCurrentSelection(),
                FilteredHeaderBuilder.build(new FeatureSpace(h), m.getCurrentSelection(), "_p"));
        report("ARF(hardFilter) reduced view has K+1 attrs (got " + filt.numAttributes() + ")",
                filt.numAttributes() == K + 1);
    }

    private static void testSRPReducedHeaderArity() {
        int F = 5, K = 2;
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector sel = new RecordingSelector(F, 2, new int[]{0, 4});
        SRPWrapper m = new SRPWrapper(sel, h, 3, 6.0, true, 1);
        InstancesHeader red = m.getReducedHeader();
        report("SRP(hardFilter) reducedHeader.numAttrs == K+1 (got "
                        + red.numAttributes() + ")",
                red.numAttributes() == K + 1 && red.classIndex() == K);
    }

    // 2. A selection change changes the model input

    private static void testHTSelectionChangesModelInput() {
        int F = 4;
        InstancesHeader h = makeHeader(F, 2, F);
        RecordingSelector sel = new RecordingSelector(F, 2, new int[]{0});
        HoeffdingTreeWrapper m = new HoeffdingTreeWrapper(sel, h, 200, 0.01, 1);
        int before = m.getCurrentSelection().length;
        sel.setSelection(new int[]{0, 1, 2});
        // force sync
        m.predict(fullInstance(h, new double[]{1, 2, 3, 4}, 0));
        int after = m.getCurrentSelection().length;
        report("HT picks up selection change (" + before + " → " + after + ")",
                before == 1 && after == 3);
    }

    private static void testARFSelectionChangesModelInput() {
        int F = 4;
        InstancesHeader h = makeHeader(F, 2, F);
        RecordingSelector sel = new RecordingSelector(F, 2, new int[]{0});
        ARFWrapper m = new ARFWrapper(sel, h, 3, 6.0, true, 1);
        int before = m.getCurrentSelection().length;
        sel.setSelection(new int[]{1, 2});
        m.predict(fullInstance(h, new double[]{1, 2, 3, 4}, 0));
        int after = m.getCurrentSelection().length;
        report("ARF picks up selection change (" + before + " → " + after + ")",
                before == 1 && after == 2);
    }

    /** A same-width swap keeps the features that stay at their attribute positions. */
    private static void testSameWidthSwapKeepsPositions() {
        boolean unit = Arrays.equals(FilteredModelWrapper.keepPositions(new int[]{1, 2, 3}, new int[]{2, 3, 5}), new int[]{5, 2, 3})
                && Arrays.equals(FilteredModelWrapper.keepPositions(new int[]{0, 1, 2}, new int[]{0, 1, 7}), new int[]{0, 1, 7})
                && Arrays.equals(FilteredModelWrapper.keepPositions(new int[]{1, 4, 6}, new int[]{2, 4, 9}), new int[]{2, 4, 9})
                && Arrays.equals(FilteredModelWrapper.keepPositions(new int[]{5, 2, 3}, new int[]{0, 2, 3}), new int[]{0, 2, 3});
        int F = 6;
        InstancesHeader h = makeHeader(F, 2, F);
        RecordingSelector sel = new RecordingSelector(F, 2, new int[]{1, 2, 3});
        ARFWrapper m = new ARFWrapper(sel, h, 3, 6.0, true, 1);
        sel.setSelection(new int[]{2, 3, 5});
        m.predict(fullInstance(h, new double[]{0, 1, 2, 3, 4, 5}, 0));
        InstancesHeader red = m.getReducedHeader();
        boolean header = red.attribute(0).name().equals(h.attribute(5).name())
                && red.attribute(1).name().equals(h.attribute(2).name())
                && red.attribute(2).name().equals(h.attribute(3).name());
        boolean sorted = Arrays.equals(m.getCurrentSelection(), new int[]{2, 3, 5});
        boolean counted = m.getRebuildCount() == 0;
        sel.setSelection(new int[]{0, 2, 3, 5});   // width change: rebuilt, sorted order again
        m.predict(fullInstance(h, new double[]{0, 1, 2, 3, 4, 5}, 0));
        boolean rebuilt = m.getReducedHeader().attribute(0).name().equals(h.attribute(0).name());
        counted &= m.getRebuildCount() == 1;
        report("same-width swap keeps positions of staying features (unit=" + unit + ", header=" + header
                + ", sorted=" + sorted + ", rebuilt=" + rebuilt + ", counted=" + counted + ")",
                unit && header && sorted && rebuilt && counted);
    }

    /**
     * A width change rebuilds the model and trains it on the last WARM_START_ROWS rows (all of
     * them when fewer were seen); a same-width swap keeps the model, so nothing is replayed.
     */
    private static void testRebuildWarmStartsOnRecentRows() {
        int F = 3, W = FilteredModelWrapper.WARM_START_ROWS;
        int[] y = new int[W + 500];
        double[][] data = sea(W + 500, y, 401);
        InstancesHeader h = makeHeader(F, 2, F);

        RecordingSelector early = new RecordingSelector(F, 2, new int[]{0});
        HoeffdingTreeWrapper few = new HoeffdingTreeWrapper(early, h, 200, 0.01, 1);
        for (int i = 0; i < 300; i++) few.train(fullInstance(h, data[i], y[i]), y[i]);
        early.setSelection(new int[]{0, 1});
        few.predict(fullInstance(h, data[0], y[0]));
        boolean replaysAll = few.trainingWeightSeen() == 300;

        RecordingSelector sel = new RecordingSelector(F, 2, new int[]{0});
        HoeffdingTreeWrapper m = new HoeffdingTreeWrapper(sel, h, 200, 0.01, 1);
        for (int i = 0; i < W + 500; i++) m.train(fullInstance(h, data[i], y[i]), y[i]);
        double before = m.trainingWeightSeen();
        sel.setSelection(new int[]{0, 1});
        m.predict(fullInstance(h, data[0], y[0]));           // width change: rebuild + warm start
        double after = m.trainingWeightSeen();
        boolean rebuilt = m.getRebuildCount() == 1 && m.getReducedHeader().numAttributes() == 3;
        sel.setSelection(new int[]{0, 2});                     // same width: model kept
        m.predict(fullInstance(h, data[0], y[0]));
        boolean kept = m.getRebuildCount() == 1 && m.trainingWeightSeen() == after;
        report("rebuild warm-starts on the last " + W + " rows (before=" + before + ", after=" + after
                        + ", fewer rows replayed all=" + replaysAll + ", rebuilt=" + rebuilt
                        + ", same-width swap replays nothing=" + kept + ")",
                before == W + 500 && after == W && replaysAll && rebuilt && kept);
    }

    private static void testSRPSelectionChangesModelInput() {
        int F = 4;
        InstancesHeader h = makeHeader(F, 2, F);
        RecordingSelector sel = new RecordingSelector(F, 2, new int[]{0});
        SRPWrapper m = new SRPWrapper(sel, h, 3, 6.0, true, 1);
        int beforeAttrs = m.getReducedHeader().numAttributes();
        sel.setSelection(new int[]{1, 2, 3});
        m.predict(fullInstance(h, new double[]{1, 2, 3, 4}, 0));
        int afterAttrs = m.getReducedHeader().numAttributes();
        report("SRP picks up selection change (header " + beforeAttrs
                        + " → " + afterAttrs + ")",
                beforeAttrs == 2 && afterAttrs == 4);
    }


    private static int trainAccOnSelection(ModelWrapper m, InstancesHeader h,
                                           double[][] data, int[] y, int trainN) {
        for (int i = 0; i < trainN; i++) m.train(fullInstance(h, data[i], y[i]), y[i]);
        return trainN;
    }

    private static void assertSelectionInsensitivity(String tag, ModelWrapper m,
                                                     InstancesHeader h, double[][] data, int[] y) {
        trainAccOnSelection(m, h, data, y, 1500);
        int[] sel = m.getCurrentSelection();
        Set<Integer> selSet = new HashSet<>();
        for (int s : sel) selSet.add(s);

        int sameCount = 0, total = 0;
        for (int i = 1500; i < 1800; i++) {
            Instance clean = fullInstance(h, data[i], y[i]);
            double[] noisy = data[i].clone();
            for (int f = 0; f < noisy.length; f++) {
                if (!selSet.contains(f)) noisy[f] = 1e6 + f; // extreme noise
            }
            Instance dirty = fullInstance(h, noisy, y[i]);
            int pClean = m.predict(clean);
            int pDirty = m.predict(dirty);
            if (pClean == pDirty) sameCount++;
            total++;
        }
        double agree = sameCount / (double) total;
        report(tag + " ignores non-selected attributes (agree=" + sameCount + "/" + total + ")",
                agree >= 0.99);
    }

    private static void testHTPredictUsesFilteredAttrs() {
        int F = 3, K = 1;
        int[] y = new int[1800];
        double[][] data = sea(1800, y, 101);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector sel = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        assertSelectionInsensitivity("HT", new HoeffdingTreeWrapper(sel, h, 200, 0.01, 1), h, data, y);
    }

    private static void testARFPredictUsesFilteredAttrs() {
        int F = 3, K = 1;
        int[] y = new int[1800];
        double[][] data = sea(1800, y, 102);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector sel = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        assertSelectionInsensitivity("ARF", new ARFWrapper(sel, h, 3, 6.0, true, 1), h, data, y);
    }

    private static void testSRPPredictUsesFilteredAttrs() {
        int F = 3, K = 1;
        int[] y = new int[1800];
        double[][] data = sea(1800, y, 103);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector sel = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        assertSelectionInsensitivity("SRP", new SRPWrapper(sel, h, 3, 6.0, true, 1), h, data, y);
    }


    private static int countDiff(ModelWrapper a, ModelWrapper b,
                                 InstancesHeader h, double[][] data, int[] y,
                                 int trainN, int testN) {
        for (int i = 0; i < trainN; i++) {
            Instance inst = fullInstance(h, data[i], y[i]);
            a.train(inst, y[i]);
            b.train(inst, y[i]);
        }
        int diff = 0;
        for (int i = trainN; i < trainN + testN; i++) {
            Instance inst = fullInstance(h, data[i], y[i]);
            if (a.predict(inst) != b.predict(inst)) diff++;
        }
        return diff;
    }

    private static void testHTKEqualsOneVsFullDiffers() {
        int F = 3;
        int[] y = new int[2000];
        double[][] data = sea(2000, y, 201);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector selFull = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), F);
        FeatureSelector selOne = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), 1);
        int diff = countDiff(new HoeffdingTreeWrapper(selFull, h, 200, 0.01, 1),
                new HoeffdingTreeWrapper(selOne, h, 200, 0.01, 1), h, data, y, 1500, 500);
        report("HT K=1 vs K=full produce different predictions (diff=" + diff + "/500)",
                diff > 10);
    }

    private static void testARFKEqualsOneVsFullDiffers() {
        int F = 3;
        int[] y = new int[2000];
        double[][] data = sea(2000, y, 202);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector selFull = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), F);
        FeatureSelector selOne = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), 1);
        int diff = countDiff(new ARFWrapper(selFull, h, 3, 6.0, true, 1),
                new ARFWrapper(selOne, h, 3, 6.0, true, 1), h, data, y, 1500, 500);
        report("ARF K=1 vs K=full produce different predictions (diff=" + diff + "/500)",
                diff > 10);
    }

    private static void testSRPKEqualsOneVsFullDiffers() {
        int F = 3;
        int[] y = new int[2000];
        double[][] data = sea(2000, y, 203);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector selFull = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), F);
        FeatureSelector selOne = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), 1);
        int diff = countDiff(new SRPWrapper(selFull, h, 3, 6.0, true, 1),
                new SRPWrapper(selOne, h, 3, 6.0, true, 1), h, data, y, 1500, 500);
        report("SRP K=1 vs K=full produce different predictions (diff=" + diff + "/500)",
                diff > 10);
    }


    private static double accuracy(ModelWrapper m, InstancesHeader h,
                                   double[][] data, int[] y, int from, int to) {
        int ok = 0;
        for (int i = from; i < to; i++) {
            if (m.predict(fullInstance(h, data[i], y[i])) == y[i]) ok++;
        }
        return ok / (double) (to - from);
    }

    private static void assertTrainIgnoresNonSelected(String tag, ModelWrapper clean,
                                                      ModelWrapper noisy, InstancesHeader h,
                                                      double[][] data, int[] y) {
        int[] selC = clean.getCurrentSelection();
        Set<Integer> selSet = new HashSet<>();
        for (int s : selC) selSet.add(s);

        for (int i = 0; i < 1500; i++) {
            Instance c = fullInstance(h, data[i], y[i]);
            double[] noisyVals = data[i].clone();
            for (int f = 0; f < noisyVals.length; f++)
                if (!selSet.contains(f)) noisyVals[f] = 1e6 + f;
            Instance n = fullInstance(h, noisyVals, y[i]);
            clean.train(c, y[i]);
            noisy.train(n, y[i]);
        }
        double a1 = accuracy(clean, h, data, y, 1500, 1800);
        double a2 = accuracy(noisy, h, data, y, 1500, 1800);
        report(tag + " train ignores non-selected attrs (acc clean="
                        + String.format("%.3f", a1) + ", noisy=" + String.format("%.3f", a2) + ")",
                Math.abs(a1 - a2) < 0.05);
    }

    private static void testHTTrainNeverSeesFullVector() {
        int F = 3, K = 1;
        int[] y = new int[1800];
        double[][] data = sea(1800, y, 301);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector s1 = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        FeatureSelector s2 = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        assertTrainIgnoresNonSelected("HT",
                new HoeffdingTreeWrapper(s1, h, 200, 0.01, 1), new HoeffdingTreeWrapper(s2, h, 200, 0.01, 1), h, data, y);
    }

    private static void testARFTrainNeverSeesFullVector() {
        int F = 3, K = 1;
        int[] y = new int[1800];
        double[][] data = sea(1800, y, 302);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector s1 = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        FeatureSelector s2 = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        assertTrainIgnoresNonSelected("ARF",
                new ARFWrapper(s1, h, 3, 6.0, true, 1),
                new ARFWrapper(s2, h, 3, 6.0, true, 1), h, data, y);
    }

    private static void testSRPTrainNeverSeesFullVector() {
        int F = 3, K = 1;
        int[] y = new int[1800];
        double[][] data = sea(1800, y, 303);
        InstancesHeader h = makeHeader(F, 2, F);
        FeatureSelector s1 = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        FeatureSelector s2 = trainedSelector(F, 2,
                Arrays.copyOf(data, 600), Arrays.copyOf(y, 600), K);
        assertTrainIgnoresNonSelected("SRP",
                new SRPWrapper(s1, h, 3, 6.0, true, 1),
                new SRPWrapper(s2, h, 3, 6.0, true, 1), h, data, y);
    }

    // 6. Who updates the selector

    private static void testWrappersDoNotDriveSelector() {
        int F = 3;
        InstancesHeader h = makeHeader(F, 2, F);

        RecordingSelector srpSel = new RecordingSelector(F, 2, new int[]{0, 1});
        SRPWrapper srp = new SRPWrapper(srpSel, h, 3, 6.0, true, 1);
        srp.train(fullInstance(h, new double[]{1, 2, 3}, 0), 0, true, Set.of(2));

        RecordingSelector arfSel = new RecordingSelector(F, 2, new int[]{0, 1});
        ARFWrapper arf = new ARFWrapper(arfSel, h, 3, 6.0, true, 1);
        arf.train(fullInstance(h, new double[]{1, 2, 3}, 0), 0, true, Set.of(2));

        RecordingSelector htSel = new RecordingSelector(F, 2, new int[]{0, 1});
        HoeffdingTreeWrapper ht = new HoeffdingTreeWrapper(htSel, h, 200, 0.01, 1);
        ht.train(fullInstance(h, new double[]{1, 2, 3}, 0), 0, true, Set.of(2));

        report("wrappers do not call selector.update (the runner owns that)",
                srpSel.updateCalls == 0 && arfSel.updateCalls == 0 && htSel.updateCalls == 0);
    }

    // reporting

    private static void report(String name, boolean ok) {
        if (ok) { passed++; System.out.println("  [PASSED] " + name); }
        else    { failed++; System.out.println("  [FAILED] " + name); }
    }
}