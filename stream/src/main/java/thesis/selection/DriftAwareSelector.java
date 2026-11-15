package thesis.selection;

import lombok.Getter;
import thesis.discretization.PiDDiscretizer;
import thesis.selection.ranking.InformationGainRanker;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;

/**
 * S4: periodic bounded swaps (as S3) plus an alarm channel that, when a drifting feature is
 * selected, decays its histogram and swaps only drifting features after wPostDrift rows.
 */
public class DriftAwareSelector extends AbstractSwapSelector {

    public enum TriggerType { NONE, PERIODIC, ALARM_WHERE }

    /** Callbacks for the detailed run log. */
    public interface EventListener {
        void onAlarm(long alarmIdx, boolean accepted, Set<Integer> driftingFeatures,
                     Set<Integer> driftingSelected, Set<Integer> stableSelected);
        void onPeriodicTick(long instanceNum, boolean triggered);
        void onSwap(TriggerType trigger, long instanceNum, int[] oldSelection, int[] newSelection,
                    Set<Integer> replacedOut, Set<Integer> replacedIn,
                    double[] scores, long[] tenure, double stabilityRatio);
    }

    public static final double DEFAULT_DRIFT_DECAY = 0.05;

    @Getter private final int wPostDrift;
    @Getter private final double driftDecay;

    @Getter private boolean collecting;
    @Getter private int collected;
    /** Rows since the accepted alarm, ranked under the current bins when the collection ends. */
    private RowWindow postDriftRows;
    private Set<Integer> pendingDriftingFeatures;

    @Getter private long periodicSwapEvents;
    @Getter private long alarmSwapEvents;
    @Getter private long swappedByAlarm;
    @Getter private long swappedByPeriodic;
    @Getter private long alarmsObserved;
    @Getter private long alarmsAccepted;
    @Getter private long alarmsIgnoredWhileBusy;
    @Getter private long alarmsIgnoredNoTargets;
    @Getter private long alarmsIgnoredAllStable;

    private EventListener listener;

    public DriftAwareSelector(int numFeatures, int numClasses) {
        this(numFeatures, numClasses, StaticFeatureSelector.defaultK(numFeatures), 1000, 500, 500,
                new PiDDiscretizer(numFeatures, numClasses), InformationGainRanker::new,
                DEFAULT_TIE_EPSILON, DEFAULT_DRIFT_DECAY, DEFAULT_MAX_SWAP_FRACTION);
    }

    public DriftAwareSelector(int numFeatures, int numClasses, int k,
                              int periodN, int minTenure, int wPostDrift,
                              PiDDiscretizer discretizer, RankerFactory rankerFactory) {
        this(numFeatures, numClasses, k, periodN, minTenure, wPostDrift, discretizer, rankerFactory,
                DEFAULT_TIE_EPSILON, DEFAULT_DRIFT_DECAY, DEFAULT_MAX_SWAP_FRACTION);
    }

    public DriftAwareSelector(int numFeatures, int numClasses, int k,
                              int periodN, int minTenure, int wPostDrift,
                              PiDDiscretizer discretizer, RankerFactory rankerFactory,
                              double tieEpsilon, double driftDecay, double maxSwapFraction) {
        this(numFeatures, numClasses, k, periodN, minTenure, wPostDrift, discretizer, rankerFactory,
                tieEpsilon, driftDecay, maxSwapFraction, null);
    }

    public DriftAwareSelector(int numFeatures, int numClasses,
                              int periodN, int minTenure, int wPostDrift,
                              PiDDiscretizer discretizer, RankerFactory rankerFactory,
                              double tieEpsilon, double driftDecay, AdaptiveCount count) {
        this(numFeatures, numClasses, 0, periodN, minTenure, wPostDrift, discretizer, rankerFactory,
                tieEpsilon, driftDecay, DEFAULT_MAX_SWAP_FRACTION, count);
    }

    private DriftAwareSelector(int numFeatures, int numClasses, int k,
                               int periodN, int minTenure, int wPostDrift,
                               PiDDiscretizer discretizer, RankerFactory rankerFactory,
                               double tieEpsilon, double driftDecay, double maxSwapFraction,
                               AdaptiveCount count) {
        super(numFeatures, numClasses, k, periodN, minTenure, discretizer, rankerFactory,
                tieEpsilon, maxSwapFraction, count);
        if (wPostDrift < 50) throw new IllegalArgumentException("wPostDrift must be >= 50");
        if (!(driftDecay > 0.0 && driftDecay <= 1.0))
            throw new IllegalArgumentException("driftDecay must be in (0,1]");
        this.wPostDrift = wPostDrift;
        this.driftDecay = driftDecay;
    }

    public void setEventListener(EventListener listener) { this.listener = listener; }

    @Override
    public void initialize(double[][] initialWindow, int[] labels) {
        initializeSelection(initialWindow, labels);
    }

    @Override
    public void update(double[] instance, int classLabel, boolean driftAlarm, Set<Integer> driftingFeatures) {
        if (!initialized) {
            updatesBeforeInit++;
            return;
        }
        checkInstance(instance, classLabel);
        // 1. Alarm channel: maybe start a post-drift collection.
        if (driftAlarm) handleAlarm(driftingFeatures);

        if (!observe(instance, classLabel)) return;

        // 2. During collection, keep the post-drift rows; swap when wPostDrift rows are in.
        if (collecting) {
            postDriftRows.push(instance, classLabel);
            if (++collected >= wPostDrift) {
                alarmSwap();
                collecting = false;
                collected = 0;
                postDriftRows = null;
                pendingDriftingFeatures = null;
            }
        }

        // 3. Periodic channel: runs independently of the alarm channel.
        boolean trigger = updates % periodN == 0;
        if (listener != null) listener.onPeriodicTick(updates, trigger);
        if (trigger) periodicReselect();
    }

    /**
     * Accepts an alarm only if a selected feature drifts; then decays the histograms of all
     * drifting features and starts post-drift collection. Ignored while a collection is running.
     */
    private void handleAlarm(Set<Integer> driftingFeatures) {
        alarmsObserved++;
        if (collecting) {
            alarmsIgnoredWhileBusy++;
            emitAlarm(false, driftingFeatures, Collections.emptySet(), Collections.emptySet());
            return;
        }
        Set<Integer> drifting = new LinkedHashSet<>();
        if (driftingFeatures != null) {
            for (Integer idx : driftingFeatures) {
                if (idx != null && idx >= 0 && idx < numFeatures) drifting.add(idx);
            }
        }
        Set<Integer> selSet = selectionAsSet();
        if (drifting.isEmpty()) {
            alarmsIgnoredNoTargets++;
            emitAlarm(false, driftingFeatures, Collections.emptySet(), selSet);
            return;
        }
        Set<Integer> driftingSelected = new LinkedHashSet<>();
        for (int idx : drifting) if (selSet.contains(idx)) driftingSelected.add(idx);
        Set<Integer> stableSelected = new LinkedHashSet<>();
        for (int idx : selection) if (!drifting.contains(idx)) stableSelected.add(idx);
        if (driftingSelected.isEmpty()) {
            alarmsIgnoredAllStable++;
            emitAlarm(false, driftingFeatures, driftingSelected, stableSelected);
            return;
        }
        for (int idx : drifting) discretizer.softResetFeature(idx, driftDecay);
        postDriftRows = new RowWindow(wPostDrift);
        collecting = true;
        collected = 0;
        pendingDriftingFeatures = drifting;
        alarmsAccepted++;
        emitAlarm(true, driftingFeatures, driftingSelected, stableSelected);
    }

    private Set<Integer> selectionAsSet() {
        Set<Integer> s = new LinkedHashSet<>();
        for (int i : selection) s.add(i);
        return s;
    }

    private void emitAlarm(boolean accepted, Set<Integer> raw,
                           Set<Integer> driftingSelected, Set<Integer> stableSelected) {
        if (listener != null) {
            listener.onAlarm(alarmsObserved, accepted, raw == null ? Collections.emptySet() : raw,
                    driftingSelected, stableSelected);
        }
    }

    /**
     * Swaps drifting selected features for non-drifting ones, ranked on post-drift data; at most
     * as many swaps as drifting features. Adaptive mode takes the whole significance set instead.
     */
    private void alarmSwap() {
        Set<Integer> targets = pendingDriftingFeatures;
        if (targets == null || targets.isEmpty()) return;
        if (adaptive()) {
            commitSignificant(TriggerType.ALARM_WHERE);
            return;
        }
        int[] outCandidates = eligibleOut(targets);
        if (outCandidates.length == 0) return;
        int[] inCandidates = eligibleIn(targets);
        if (inCandidates.length == 0) return;

        double[] scores = postDriftRows.rankInto(discretizer, newRanker()).getFeatureScores();
        sortByScore(outCandidates, scores, true);
        sortByScore(inCandidates, scores, false);
        int[] oldSel = selection;
        SwapResult r = boundedSwap(outCandidates, inCandidates, scores,
                Math.min(maxSwapsPerCycle, targets.size()));
        if (r.swaps() > 0) {
            commit(r.newSet(), "drift_alarm");
            alarmSwapEvents++;
            swappedByAlarm += r.swaps();
        }
        emitSwap(TriggerType.ALARM_WHERE, oldSel, r.replacedOut(), r.replacedIn(), scores);
    }

    /** As S3: bounded swaps on the ring buffer ranking. */
    private void periodicReselect() {
        if (adaptive()) {
            commitSignificant(TriggerType.PERIODIC);
            return;
        }
        double[] scores = rankRing().getFeatureScores();
        int[] outCandidates = eligibleOut(null);
        if (outCandidates.length == 0) {
            if (listener != null) {
                listener.onSwap(TriggerType.PERIODIC, updates, selection, selection.clone(),
                        Collections.emptySet(), Collections.emptySet(), scores.clone(), tenure.clone(), 1.0);
            }
            return;
        }
        int[] inCandidates = eligibleIn(null);
        sortByScore(outCandidates, scores, true);
        sortByScore(inCandidates, scores, false);
        int[] oldSel = selection;
        SwapResult r = boundedSwap(outCandidates, inCandidates, scores, maxSwapsPerCycle);
        if (r.swaps() > 0) {
            commit(r.newSet(), "periodic");
            periodicSwapEvents++;
            swappedByPeriodic += r.swaps();
        }
        emitSwap(TriggerType.PERIODIC, oldSel, r.replacedOut(), r.replacedIn(), scores);
    }

    /** Adaptive mode: both channels replace the selection with the current significance set. */
    private void commitSignificant(TriggerType trigger) {
        boolean periodic = trigger == TriggerType.PERIODIC;
        Reselection r = reselectSignificant(periodic ? "periodic" : "drift_alarm");
        if (r.changed()) {
            if (periodic) {
                periodicSwapEvents++;
                swappedByPeriodic += r.addedIn().size();
            } else {
                alarmSwapEvents++;
                swappedByAlarm += r.addedIn().size();
            }
        }
        if (listener != null) {
            emitSwap(trigger, r.oldSelection(), r.removedOut(), r.addedIn(), rankRing().getFeatureScores());
        }
    }

    private void emitSwap(TriggerType trigger, int[] oldSel, Set<Integer> out, Set<Integer> in, double[] scores) {
        if (listener == null) return;
        listener.onSwap(trigger, updates, oldSel, selection.clone(), out, in,
                scores.clone(), tenure.clone(), stabilityRatio(oldSel, selection));
    }

    @Override
    public String name() {
        return "DriftAwareSelector(K=" + k + ", N=" + periodN + ", N_min=" + minTenure
                + ", W_pd=" + wPostDrift + ", maxSwap=" + maxSwapsPerCycle
                + ", tieEps=" + tieEpsilon + ", decay=" + driftDecay + ")";
    }
}
