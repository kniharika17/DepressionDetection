import pandas as pd
import re
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import warnings

warnings.filterwarnings("ignore")

# =============================================================
# THRESHOLDS (tunable)
# =============================================================
POS_THRESHOLD = 0.5        # sentiment above this is "positive"
NEG_THRESHOLD = -0.5       # sentiment below this is "negative"
CONFIDENCE_THRESHOLD = 0.6 # rows below this confidence get relabel review

# Mental-health signal keywords
# Strong MH keywords — explicit clinical/distress terms
MH_KEYWORDS = {
    'depress', 'anxiety', 'anxious', 'panic', 'mental', 'therapy', 'therapist',
    'suicide', 'suicidal', 'kill myself', 'end it all', 'self harm', 'selfharm',
    'cutting', 'cut myself', 'cuts on',  # self-harm terms
    'lonely', 'loneliness', 'hopeless', 'worthless', 'helpless',
    'insomnia', 'cant sleep', "can't sleep", 'crying', 'cry', 'cried',
    'sad', 'sadness', 'numb', 'empty', 'void', 'exhausted', 'tired of life',
    'no point', 'give up', 'giving up', 'breakdown', 'break down',
    'overwhelm', 'stressed', 'stress', 'ptsd', 'trauma', 'suffer', 'suffering',
    'miserable', 'hate myself', 'hate my life', 'dark place', 'struggle',
    'medication', 'antidepressant', 'diagnosis', 'diagnosed', 'disorder',
    'bipolar', 'ocd', 'trigger', 'triggered', 'relapse', 'isolation',
    'worried', 'fear', 'dread', 'agony', 'anguish', 'despair', 'grief',
    'hurt', 'pain', 'not okay', 'not ok', 'not fine', 'falling apart',
    'burned out', 'burnout', 'burn out', 'cant cope', "can't cope",
    'idiot', 'stupid', 'useless', 'pathetic', 'loser',  # self-deprecation
    'no reason to live', 'better off without me', 'better off dead',
    'wanna die', 'want to die', 'kill me',
}

# Soft depression patterns — indirect expressions of distress
# These catch tweets like "I don't feel like myself" that have no explicit MH keyword
SOFT_PATTERNS = [
    "don't feel like", "dont feel like", "don't feel", "dont feel",
    "no energy", "no motivation", "can't deal", "cant deal",
    "tired of everything", "tired of this", "tired of it",
    "what's the point", "whats the point",
    "i can't anymore", "i cant anymore",
    "don't care anymore", "dont care anymore",
    "nothing matters", "nobody cares", "no one cares",
    "want to disappear", "want it to stop", "make it stop",
    "i feel nothing", "feel so alone", "all alone",
    "can't breathe", "cant breathe", "drowning",
    "broken", "shattered", "falling apart",
    "why bother", "why try", "why am i",
    "hate waking up", "don't want to", "dont want to",
    "wish i could just", "wish it would",
    "so done", "over it", "fed up",
    "not myself", "lost myself", "losing myself",
    "such an idiot", "i m an idiot", "i am an idiot",
    "such a failure", "i m a failure", "i am a failure",
    "makes me feel better",  # self-harm context ("cutting makes me feel better")
    "no reason to", "can t go on", "cant go on",
    "smallest thing", "i can t even", "i cant even",
]


# =============================================================
# HELPER FUNCTIONS
# =============================================================
def has_mh_signal(text):
    """Check if tweet contains mental-health-related keywords OR soft patterns.
    Uses punctuation-stripped text to avoid misses like 'Cutting...' not matching 'cutting'.
    """
    if not isinstance(text, str):
        return 0
    text_lower = text.lower()
    # Strip punctuation so 'Cutting...' matches 'cutting', 'can't' becomes 'can t', etc.
    text_clean = re.sub(r'[^\w\s]', ' ', text_lower)
    text_clean = ' '.join(text_clean.split())  # normalize whitespace
    # Check strong keywords against cleaned text
    if any(kw in text_clean for kw in MH_KEYWORDS):
        return 1
    # Check soft patterns against cleaned text
    if any(pat in text_clean for pat in SOFT_PATTERNS):
        return 1
    # Also check original (for emoji-based patterns or apostrophes already in keywords)
    if any(kw in text_lower for kw in MH_KEYWORDS):
        return 1
    return 0


def is_retweet(text):
    """Check if tweet is a retweet (starts with RT @)."""
    if not isinstance(text, str):
        return 0
    return int(text.strip().startswith("RT @"))


# =============================================================
# CONFIDENCE SCORING SYSTEM
# =============================================================
def compute_confidence(row):
    """
    Multi-signal confidence score (0.0 - 1.0).
    High confidence = label is probably correct.
    Low confidence = label is probably noise.

    Signals:
      1. Sentiment alignment — does the sentiment match the label?
      2. MH keyword presence — depressed tweets should mention MH topics
      3. Retweet check — RTs from depressed users are not self-expression
      4. Sentiment intensity — stronger sentiment = more confident signal
    """
    score = 0
    total = 4  # fixed number of signals

    # SIGNAL 1: Sentiment-label alignment
    if row['label'] == 1:
        # Depressed tweets should be negative or at least not positive
        if row['sentiment'] < 0:
            score += 1
        elif row['sentiment'] < POS_THRESHOLD:
            score += 0.5  # mild/neutral — ambiguous but not contradictory
        # else: positive sentiment + depressed label → 0 points (suspicious)
    else:
        # Non-depressed tweets should be non-negative
        if row['sentiment'] >= 0:
            score += 1
        elif row['sentiment'] > NEG_THRESHOLD:
            score += 0.5
        # else: strongly negative + non-depressed label → 0 points

    # SIGNAL 2: MH keyword presence
    if row['label'] == 1 and row['has_mh'] == 1:
        score += 1  # depressed + mentions MH → strong signal
    elif row['label'] == 0 and row['has_mh'] == 0:
        score += 1  # not depressed + no MH keywords → expected
    elif row['label'] == 0 and row['has_mh'] == 1:
        score += 0.5  # non-depressed but mentions MH → could be awareness post
    # else: depressed + no MH keywords → 0 points (suspicious)

    # SIGNAL 3: Retweet check
    if row['is_rt'] == 1 and row['label'] == 1 and row['has_mh'] == 0:
        score += 0  # RT + depressed + no MH = almost certainly noise
    else:
        score += 1  # not an RT, or RT with MH content = fine

    # SIGNAL 4: Sentiment intensity (how "sure" is VADER?)
    abs_sent = abs(row['sentiment'])
    if abs_sent > 0.5:
        score += 1  # strong emotional signal → VADER is confident
    elif abs_sent > 0.2:
        score += 0.5  # moderate signal
    # else: flat/neutral → 0 points (ambiguous)

    return score / total


# =============================================================
# RELABEL LOGIC
# =============================================================
def relabel(row):
    """
    Conservative relabeling based on confidence score.
    Only relabels when MULTIPLE signals agree the label is wrong.
    
    CRITICAL RULE: If a tweet has ANY mental health signal (has_mh=1),
    we NEVER flip it from depressed to non-depressed, regardless of
    sentiment. "Cutting makes me feel better" has positive VADER but
    is clearly a self-harm signal.
    """
    # HIGH CONFIDENCE → keep original label
    if row['confidence'] >= CONFIDENCE_THRESHOLD:
        return row['label']

    # -------------------------------------------------------
    # HARD OVERRIDE: MH signal present → NEVER flip 1→0
    # This prevents flipping "Cutting makes me feel better" etc.
    # -------------------------------------------------------
    if row['label'] == 1 and row['has_mh'] == 1:
        return row['label']  # KEEP — MH signal overrides everything

    # -------------------------------------------------------
    # LOW CONFIDENCE + no MH signal → check if we should flip
    # We require at least one STRONG reason + supporting evidence.
    # -------------------------------------------------------

    if row['label'] == 1:
        # Currently labeled depressed — should we flip to 0?
        strong_reasons = 0  # must have at least 1
        weak_reasons = 0

        # STRONG Reason 1: Clearly positive sentiment
        if row['sentiment'] > 0.3:
            strong_reasons += 1

        # STRONG Reason 2: It's a retweet (not self-expression)
        if row['is_rt'] == 1:
            strong_reasons += 1

        # WEAK Reason 3: No mental health keywords (already guaranteed here)
        # (has_mh==0 is guaranteed by the override above)
        weak_reasons += 0.5

        # WEAK Reason 4: Completely neutral/flat sentiment
        if -0.15 <= row['sentiment'] <= 0.15:
            weak_reasons += 0.5

        # Need at least 1 STRONG + some weak, OR 2 STRONG
        total = strong_reasons + weak_reasons
        if strong_reasons >= 1 and total >= 1.5:
            return 0

    elif row['label'] == 0:
        # Currently labeled non-depressed — should we flip to 1?
        reasons_to_flip = 0

        # Reason 1: Very negative sentiment
        if row['sentiment'] < -0.5:
            reasons_to_flip += 1

        # Reason 2: Contains MH keywords
        if row['has_mh'] == 1:
            reasons_to_flip += 1

        # Need at least 2 reasons
        if reasons_to_flip >= 2:
            return 1

    # Default: keep original label (safety-first)
    return row['label']


# =============================================================
# MAIN EXECUTION
# =============================================================
def main():
    print("📥 Loading Dataset...")
    try:
        df = pd.read_csv("Mental-Health-Twitter.csv")
    except FileNotFoundError:
        print("❌ Error: Mental-Health-Twitter.csv not found in the current directory.")
        return

    # Clean up unnecessary columns
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)

    initial_size = len(df)
    dep_before = (df['label'] == 1).sum()
    nondep_before = (df['label'] == 0).sum()
    print(f"📊 Initial Dataset: {initial_size} rows")
    print(f"   Label=1 (Depressed): {dep_before} | Label=0 (Not Depressed): {nondep_before}")

    # Preserve original labels for audit
    df['original_label'] = df['label']

    # Compute features
    print("🧠 Computing VADER Sentiment Scores...")
    analyzer = SentimentIntensityAnalyzer()
    df['sentiment'] = df['post_text'].apply(
        lambda t: analyzer.polarity_scores(t)['compound'] if isinstance(t, str) else 0.0
    )

    print("🔍 Detecting MH Keywords & Retweets...")
    df['has_mh'] = df['post_text'].apply(has_mh_signal)
    df['is_rt'] = df['post_text'].apply(is_retweet)

    print("📐 Computing Confidence Scores...")
    df['confidence'] = df.apply(compute_confidence, axis=1)

    print("🔄 Relabeling Noisy Data...")
    df['cleaned_label'] = df.apply(relabel, axis=1)

    # =============================================================
    # REPORT
    # =============================================================
    changed_mask = df['original_label'] != df['cleaned_label']
    flipped_1_to_0 = ((df['original_label'] == 1) & (df['cleaned_label'] == 0)).sum()
    flipped_0_to_1 = ((df['original_label'] == 0) & (df['cleaned_label'] == 1)).sum()

    change_pct = changed_mask.sum() / initial_size * 100

    print(f"\n{'='*55}")
    print(f"🧹 CLEANING REPORT")
    print(f"{'='*55}")
    print(f"  Total samples:        {initial_size}")
    print(f"  Labels changed:       {changed_mask.sum()} ({change_pct:.1f}%)")
    print(f"  Relabeled 1→0:        {flipped_1_to_0}")
    print(f"  Relabeled 0→1:        {flipped_0_to_1}")

    # Safety cap warning
    if change_pct > 25:
        print(f"\n  ⚠️  WARNING: {change_pct:.1f}% of labels changed — exceeds 25% safety threshold.")
        print(f"  ⚠️  Strongly recommend manual audit of flipped samples before using this dataset.")

    dep_after = (df['cleaned_label'] == 1).sum()
    nondep_after = (df['cleaned_label'] == 0).sum()
    print(f"\n  Label=1 (Depressed):     {dep_before} → {dep_after}  ({dep_after - dep_before:+d})")
    print(f"  Label=0 (Not Depressed): {nondep_before} → {nondep_after}  ({nondep_after - nondep_before:+d})")

    print(f"\n📊 Confidence Distribution:")
    print(f"  Mean:   {df['confidence'].mean():.3f}")
    print(f"  Median: {df['confidence'].median():.3f}")
    print(f"  Min:    {df['confidence'].min():.3f}")

    # Show samples of what got relabeled
    changed_df = df[changed_mask]
    if len(changed_df) > 0:
        print(f"\n📝 Sample relabeled rows (1→0):")
        sample_1to0 = changed_df[changed_df['original_label'] == 1].head(5)
        for _, row in sample_1to0.iterrows():
            print(f"  [sent:{row['sentiment']:+.2f} conf:{row['confidence']:.2f} mh:{row['has_mh']} rt:{row['is_rt']}] {str(row['post_text'])[:90]}")

        print(f"\n📝 Sample relabeled rows (0→1):")
        sample_0to1 = changed_df[changed_df['original_label'] == 0].head(5)
        for _, row in sample_0to1.iterrows():
            print(f"  [sent:{row['sentiment']:+.2f} conf:{row['confidence']:.2f} mh:{row['has_mh']} rt:{row['is_rt']}] {str(row['post_text'])[:90]}")

    # =============================================================
    # MANUAL AUDIT EXPORT — 100 random flipped samples
    # =============================================================
    if len(changed_df) > 0:
        audit_size = min(100, len(changed_df))
        audit_df = changed_df.sample(audit_size, random_state=42)[[
            'post_text', 'original_label', 'cleaned_label', 'sentiment', 'has_mh', 'is_rt', 'confidence'
        ]]
        audit_df.to_csv("audit_relabeled_samples.csv", index=False)
        print(f"\n🔍 MANUAL AUDIT: Exported {audit_size} random flipped samples → audit_relabeled_samples.csv")
        print(f"   Review this file to verify ≥80% of flips are correct before using the cleaned dataset.")

    # =============================================================
    # SAVE
    # =============================================================
    df['label'] = df['cleaned_label']

    # Keep only the original columns (drop helper columns)
    output_df = df.drop(columns=['original_label', 'sentiment', 'has_mh', 'is_rt', 'confidence', 'cleaned_label'])

    print(f"\n💾 Saving to Mental-Health-Twitter-Cleaned.csv...")
    output_df.to_csv("Mental-Health-Twitter-Cleaned.csv", index=False)
    print("🎉 Done!")


if __name__ == '__main__':
    main()
