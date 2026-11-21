package thesis.models;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import lombok.Getter;

/**
 * Maps feature indices (0..d-1, class attribute skipped) to MOA attribute indices of a header.
 * All selectors and detectors work in feature indices.
 */
@Getter
public final class FeatureSpace {

    private final InstancesHeader header;
    private final int classIdx;
    private final int[] featureToAttr;

    public FeatureSpace(InstancesHeader header) {
        if (header == null) throw new IllegalArgumentException("header must not be null");
        if (header.classIndex() < 0) {
            throw new IllegalArgumentException("header has no class attribute");
        }
        this.header = header;
        this.classIdx = header.classIndex();
        int d = header.numAttributes() - 1;
        this.featureToAttr = new int[d];
        int j = 0;
        for (int i = 0; i < header.numAttributes(); i++) {
            if (i == classIdx) continue;
            featureToAttr[j++] = i;
        }
    }

    public int numFeatures()               { return featureToAttr.length; }
    public int classIndex()                { return classIdx; }
    public int attrIndexOf(int featureIdx) {
        if (featureIdx < 0 || featureIdx >= featureToAttr.length) {
            throw new IndexOutOfBoundsException("featureIdx=" + featureIdx);
        }
        return featureToAttr[featureIdx];
    }

    /**
     * True if two features have the same attribute type (both numeric, or both nominal with the
     * same number of values), so a kept model's splits on one can read the other.
     */
    public boolean sameType(int featureA, int featureB) {
        var a = header.attribute(attrIndexOf(featureA));
        var b = header.attribute(attrIndexOf(featureB));
        return a.isNumeric() == b.isNumeric() && (a.isNumeric() || a.numValues() == b.numValues());
    }

    /** True if every changed position keeps its attribute type (see {@link #sameType}). */
    public boolean sameTypesAt(int[] oldPositions, int[] newPositions) {
        for (int i = 0; i < oldPositions.length; i++) {
            if (oldPositions[i] != newPositions[i] && !sameType(oldPositions[i], newPositions[i])) return false;
        }
        return true;
    }

    /** The instance's feature values in feature-index order, without the class. */
    public double[] extractFeatures(Instance full) {
        double[] out = new double[featureToAttr.length];
        for (int i = 0; i < featureToAttr.length; i++) {
            out[i] = full.value(featureToAttr[i]);
        }
        return out;
    }
}