import os
import re
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from ddgs import DDGS
from datasets import load_dataset

# ── paths ──────────────────────────────────────────────────────────────────────
DATA_DIR       = "data"
MODELS_DIR     = "models"
CLAIMS_CSV     = os.path.join(DATA_DIR, "claims.csv")
FAISS_INDEX    = os.path.join(MODELS_DIR, "faiss_index.bin")
EVIDENCE_TEXTS = os.path.join(MODELS_DIR, "evidence_texts.npy")
TWITTER15_DIR  = os.path.join("rumdetect2017", "rumor_detection_acl2017", "twitter15")

os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Groq client ────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# ── globals (loaded once) ──────────────────────────────────────────────────────
_embed_model    = None
_index          = None
_texts          = None
_tree_index     = None   # tweet_id → propagation stats (built once from twitter15)


# ══════════════════════════════════════════════════════════════════════════════
#  EMBEDDING MODEL
# ══════════════════════════════════════════════════════════════════════════════

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        print("Loading embedding model (all-MiniLM-L6-v2)...")
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


# ══════════════════════════════════════════════════════════════════════════════
#  FAISS INDEX  (FakeNewsNet + LIAR-2)
# ══════════════════════════════════════════════════════════════════════════════

def load_fakenewsnet() -> list:
    print("  Loading FakeNewsNet CSVs...")
    pf_fake = pd.read_csv(os.path.join(DATA_DIR, "politifact_fake.csv"))
    pf_real = pd.read_csv(os.path.join(DATA_DIR, "politifact_real.csv"))
    gc_fake = pd.read_csv(os.path.join(DATA_DIR, "gossipcop_fake.csv"))
    gc_real = pd.read_csv(os.path.join(DATA_DIR, "gossipcop_real.csv"))
    texts = (
        pd.concat([pf_fake, pf_real, gc_fake, gc_real])[["title"]]
        .dropna()["title"].tolist()
    )
    print(f"  FakeNewsNet: {len(texts)} articles.")
    return texts


def load_liar2() -> list:
    print("  Loading LIAR-2 from HuggingFace (first run ~50MB)...")
    try:
        ds    = load_dataset("chengxuphd/liar2", trust_remote_code=True)
        texts = []
        for split in ["train", "validation", "test"]:
            if split in ds:
                for row in ds[split]:
                    stmt    = row.get("statement", "")
                    subject = row.get("subject", "")
                    if stmt:
                        texts.append(f"{stmt} [{subject}]" if subject else stmt)
        print(f"  LIAR-2: {len(texts)} statements.")
        return texts
    except Exception as e:
        print(f"  LIAR-2 load failed: {e} — skipping.")
        return []


def build_evidence_index():
    print("Building FAISS index (FakeNewsNet + LIAR-2) — one-time setup...")
    fn_texts   = load_fakenewsnet()
    l2_texts   = load_liar2()
    tagged     = (
        [f"[FakeNewsNet] {t}" for t in fn_texts] +
        [f"[LIAR-2] {t}"      for t in l2_texts]
    )
    print(f"  Total: {len(tagged)} docs. Generating embeddings...")
    model      = get_embed_model()
    embeddings = model.encode(tagged, show_progress_bar=True, batch_size=64)
    index      = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    faiss.write_index(index, FAISS_INDEX)
    np.save(EVIDENCE_TEXTS, np.array(tagged, dtype=object))
    print(f"Index saved — {index.ntotal} docs.")
    return index, tagged


def load_index():
    global _index, _texts
    if _index is not None and _texts is not None:
        return _index, _texts
    if os.path.exists(FAISS_INDEX) and os.path.exists(EVIDENCE_TEXTS):
        print("Loading saved FAISS index...")
        _index = faiss.read_index(FAISS_INDEX)
        _texts = np.load(EVIDENCE_TEXTS, allow_pickle=True).tolist()
        print(f"Index loaded — {_index.ntotal} docs.")
    else:
        _index, _texts = build_evidence_index()
    return _index, _texts


# ══════════════════════════════════════════════════════════════════════════════
#  CLAIMS CSV  (Twitter15/16)
# ══════════════════════════════════════════════════════════════════════════════

def build_claims_csv():
    print("Building claims.csv from Twitter15 dataset...")
    tw_root = TWITTER15_DIR
    tweets  = pd.read_csv(
        os.path.join(tw_root, "source_tweets.txt"),
        sep="\t", header=None, names=["tweet_id", "claim"]
    )
    labels  = pd.read_csv(
        os.path.join(tw_root, "label.txt"),
        sep=":", header=None, names=["label", "tweet_id"]
    )
    data = pd.merge(tweets, labels, on="tweet_id")
    data = data[data["label"] != "unverified"]
    data["label"] = data["label"].replace({
        "false": "fake", "true": "real", "non-rumor": "real"
    })
    data.to_csv(CLAIMS_CSV, index=False)
    print(f"Saved claims.csv — {len(data)} rows.")
    return data


def load_claims() -> pd.DataFrame:
    if not os.path.exists(CLAIMS_CSV):
        return build_claims_csv()
    return pd.read_csv(CLAIMS_CSV)


# ══════════════════════════════════════════════════════════════════════════════
#  PROPAGATION ANALYSIS  (Option 1 — Twitter15 known claims only)
# ══════════════════════════════════════════════════════════════════════════════

def _parse_tree_file(path: str) -> dict:
    """
    Parse a Twitter15 tree file.

    Line format:
      ['user_A', 'tweet_A', 'time_A']->['user_B', 'tweet_B', 'time_B']

    Returns:
        {
          "total_responses":   int,   # all edges in tree
          "direct_replies":    int,   # replies directly to root tweet
          "retweets":          int,   # tweet_B == root_id (re-shares)
          "unique_users":      int,
          "max_depth":         int,   # longest chain from root
          "spread_hours":      float, # time of last response in hours
          "depth_buckets":     dict,  # response counts per hour bucket
        }
    """
    root_id = os.path.splitext(os.path.basename(path))[0]

    edges          = []
    children_map   = {}   # parent_tweet → list of (child_tweet, time)
    users          = set()
    times          = []

    pattern = re.compile(
        r"\['(\w+)',\s*'(\w+)',\s*'([\d.]+)'\]->\['(\w+)',\s*'(\w+)',\s*'([\d.]+)'\]"
    )

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                m = pattern.match(line.strip())
                if not m:
                    continue
                parent_user, parent_tweet, _pt, child_user, child_tweet, child_time = m.groups()
                ct = float(child_time)
                # filter outlier timestamps beyond 30 days (43200 minutes)
                if ct > 43200:
                    continue
                edges.append((parent_tweet, child_tweet, ct))
                users.add(child_user)
                times.append(ct)
                children_map.setdefault(parent_tweet, []).append((child_tweet, ct))
    except Exception:
        return None

    if not edges:
        return None

    direct_replies = sum(1 for p, _, _ in edges if p == root_id)
    retweets       = sum(1 for _, c, _ in edges if c == root_id)
    spread_hours   = max(times) / 60.0 if times else 0

    # BFS depth
    def bfs_depth(start):
        visited = {start}
        queue   = [(start, 0)]
        max_d   = 0
        while queue:
            node, d = queue.pop(0)
            max_d   = max(max_d, d)
            for child, _ in children_map.get(node, []):
                if child not in visited:
                    visited.add(child)
                    queue.append((child, d + 1))
        return max_d

    depth = bfs_depth(root_id)

    # responses per hour bucket (0-6, 6-12, 12-24, 24+)
    buckets = {"0-6h": 0, "6-12h": 0, "12-24h": 0, "24h+": 0}
    for t in times:
        h = t / 60.0
        if   h <=  6: buckets["0-6h"]   += 1
        elif h <= 12: buckets["6-12h"]  += 1
        elif h <= 24: buckets["12-24h"] += 1
        else:         buckets["24h+"]   += 1

    return {
        "total_responses": len(edges),
        "direct_replies":  direct_replies,
        "retweets":        retweets,
        "unique_users":    len(users),
        "max_depth":       depth,
        "spread_hours":    round(spread_hours, 1),
        "depth_buckets":   buckets,
    }


def _build_tree_index() -> dict:
    """
    Builds an in-memory index:  tweet_id (str) → propagation stats dict
    Scans all .txt files in twitter15/tree/.
    """
    global _tree_index
    if _tree_index is not None:
        return _tree_index

    tree_dir = os.path.join(TWITTER15_DIR, "tree")
    if not os.path.isdir(tree_dir):
        _tree_index = {}
        return _tree_index

    index = {}
    for fname in os.listdir(tree_dir):
        if fname.endswith(".txt"):
            tid   = fname[:-4]
            stats = _parse_tree_file(os.path.join(tree_dir, fname))
            if stats:
                index[tid] = stats

    _tree_index = index
    return _tree_index


def get_propagation(tweet_id: str) -> dict | None:
    """
    Returns propagation stats for a known tweet_id, or None if not found.
    tweet_id can be a string or int.
    """
    idx = _build_tree_index()
    return idx.get(str(tweet_id), None)


def get_propagation_by_claim(claim_text: str) -> dict | None:
    """
    Looks up propagation data by matching claim text to claims.csv.
    Tries (in order): exact → substring → word-overlap fuzzy.
    Returns (tweet_id, propagation_stats) or (None, None).
    """
    try:
        df = load_claims()
        needle = claim_text.strip().lower()

        # 1. Exact match
        match = df[df["claim"].str.strip().str.lower() == needle]

        # 2. Substring match — claim typed by user is contained in stored claim or vice-versa
        if match.empty:
            match = df[
                df["claim"].str.strip().str.lower().str.contains(re.escape(needle[:60]), regex=True, na=False)
                | pd.Series([needle in c.lower() for c in df["claim"].fillna("")], index=df.index)
            ]

        # 3. Word-overlap fuzzy (lowered threshold to 0.55)
        if match.empty:
            claim_words = set(needle.split())
            def overlap(c):
                return len(set(c.lower().split()) & claim_words) / max(len(claim_words), 1)
            df["_ov"] = df["claim"].apply(overlap)
            match = df[df["_ov"] > 0.55].sort_values("_ov", ascending=False)

        if match.empty:
            return None, None

        row      = match.iloc[0]
        tweet_id = str(row["tweet_id"])
        stats    = get_propagation(tweet_id)
        return tweet_id, stats
    except Exception:
        return None, None


def generate_psychological_explanation(claim: str, verdict: str, propagation: dict | None) -> str:
    """
    Calls Groq to generate a psychological explanation of why people
    believe / spread this claim, optionally informed by propagation stats.
    """
    prop_context = ""
    if propagation:
        prop_context = f"""
The claim spread on Twitter with these real statistics:
- {propagation['total_responses']} total responses, {propagation['retweets']} re-shares
- {propagation['unique_users']} unique users engaged
- Spread over {propagation['spread_hours']} hours
- Deepest reply chain: {propagation['max_depth']} levels
Use these numbers concretely in your explanation."""

    prompt = f"""You are a cognitive psychologist and misinformation researcher.

Claim: "{claim}"
Verdict: {verdict}
{prop_context}

In 3-4 sentences, explain the psychological reasons why people believe and share this claim.
Reference specific cognitive biases (e.g., confirmation bias, authority bias, fear appeal,
the illusory truth effect, social proof). Be specific to THIS claim, not generic.
Do NOT restate the verdict. Focus entirely on the psychology of belief and sharing."""

    try:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.4,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"Psychological analysis unavailable: {e}"


# ══════════════════════════════════════════════════════════════════════════════
#  RETRIEVAL  (FAISS + DuckDuckGo hybrid)
# ══════════════════════════════════════════════════════════════════════════════

def retrieve_from_faiss(claim: str, k: int = 3) -> list:
    index, texts = load_index()
    model        = get_embed_model()
    embedding    = model.encode([claim])
    _, I         = index.search(np.array(embedding), k=k)
    return [texts[i] for i in I[0]]


def retrieve_from_web(claim: str, k: int = 3) -> list:
    print(f"  Web search: '{claim[:60]}'")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(claim + " fact check", max_results=k))
        if not results:
            return []
        return [r["title"] + " — " + r.get("body", "") for r in results]
    except Exception as e:
        print(f"  Web search failed: {e}")
        return []


def get_evidence_text(claim: str, faiss_k: int = 3, web_k: int = 3):
    faiss_results = retrieve_from_faiss(claim, k=faiss_k)
    web_results   = retrieve_from_web(claim, k=web_k)

    evidence_str = ""
    if faiss_results:
        evidence_str += "From fact-checking database (FakeNewsNet + LIAR-2):\n"
        evidence_str += "\n".join(f"  - {t}" for t in faiss_results) + "\n\n"
    if web_results:
        evidence_str += "From live web search (DuckDuckGo):\n"
        evidence_str += "\n".join(f"  - {t}" for t in web_results)

    return faiss_results, web_results, evidence_str.strip()


# ══════════════════════════════════════════════════════════════════════════════
#  LLM — VERDICT + EXPLANATION
# ══════════════════════════════════════════════════════════════════════════════

def build_prompt(claim: str, evidence: str) -> str:
    return f"""You are an expert fact-checking assistant using a Retrieval-Augmented Generation (RAG) system.

You have been given a claim along with two sets of evidence:
1. Articles from a curated fact-checking database (FakeNewsNet 2016-2018 + LIAR-2 2020+)
2. Live web search results from DuckDuckGo

CLAIM: "{claim}"

RETRIEVED EVIDENCE:
{evidence}

INSTRUCTIONS:
- Carefully read all retrieved evidence.
- Decide if the claim is FAKE or REAL.
- Write 4-5 sentences:
  * State your verdict clearly in the first sentence.
  * Reference specific evidence by name (mention FakeNewsNet/LIAR-2 or web source names).
  * Explain what the evidence says and why it supports or contradicts the claim.
  * End with a concluding sentence on the overall credibility.
- Prioritize fact-checking database sources over general web results.

Respond in exactly this format:
Verdict: FAKE or REAL
Explanation: your reasoning here referencing the evidence
"""


def get_llm_response(prompt: str) -> str:
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def parse_response(raw: str):
    verdict     = "UNKNOWN"
    explanation = raw.strip()

    for line in raw.splitlines():
        ll = line.lower()
        if ll.startswith("verdict:"):
            v = line.split(":", 1)[1].strip().upper()
            if "FAKE" in v:   verdict = "FAKE"
            elif "REAL" in v: verdict = "REAL"
        elif ll.startswith("explanation:"):
            explanation = line.split(":", 1)[1].strip()

    if verdict == "UNKNOWN":
        upper = raw.upper()
        if "FAKE" in upper:   verdict = "FAKE"
        elif "REAL" in upper: verdict = "REAL"

    return verdict, explanation


# ══════════════════════════════════════════════════════════════════════════════
#  CONVERSATIONAL FOLLOW-UP  (Option 2)
# ══════════════════════════════════════════════════════════════════════════════

def chat_followup(messages: list, context: dict) -> str:
    """
    Multi-turn conversation about a previously verified claim.

    messages : full conversation history as [{"role": ..., "content": ...}]
    context  : the result dict from verify_claim() — injected as system context

    Returns the assistant's reply string.
    """
    system_prompt = f"""You are RumorExplain, an expert AI fact-checker.

A claim has already been verified. Here is the full context:

CLAIM: "{context.get('claim', '')}"
VERDICT: {context.get('verdict', 'UNKNOWN')}
EXPLANATION: {context.get('explanation', '')}

DATABASE EVIDENCE (FakeNewsNet + LIAR-2):
{chr(10).join('- ' + e for e in context.get('faiss_evidence', []))}

WEB EVIDENCE (DuckDuckGo):
{chr(10).join('- ' + e for e in context.get('web_evidence', []))}

PROPAGATION DATA (Twitter15, if available):
{_format_prop_for_context(context.get('propagation'))}

PSYCHOLOGICAL ANALYSIS:
{context.get('psych_explanation', 'Not available.')}

Answer follow-up questions about this claim using ALL of the above context.
Be specific, concise, and always ground your answers in the evidence provided.
If asked something not covered by the context, say so honestly and reason from general knowledge."""

    groq_messages = [{"role": "system", "content": system_prompt}] + messages

    try:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=groq_messages,
            max_tokens=400,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"Error generating response: {e}"


def _format_prop_for_context(prop: dict | None) -> str:
    if not prop:
        return "Not available (claim not found in Twitter15 dataset)."
    return (
        f"{prop['total_responses']} total responses, "
        f"{prop['retweets']} re-shares, "
        f"{prop['unique_users']} unique users, "
        f"spread over {prop['spread_hours']} hours, "
        f"max reply depth {prop['max_depth']}."
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def verify_claim(claim: str, tweet_id: str | None = None) -> dict:
    """
    Full hybrid RAG pipeline + propagation + psychology.

    Returns:
    {
        "claim":           str,
        "verdict":         "FAKE" | "REAL" | "UNKNOWN",
        "explanation":     str,
        "faiss_evidence":  list[str],
        "web_evidence":    list[str],
        "propagation":     dict | None,    # Option 1
        "psych_explanation": str,          # Option 1
        "tweet_id":        str | None,
        "has_propagation": bool,
    }
    """
    # 1. Retrieve evidence
    faiss_ev, web_ev, evidence_str = get_evidence_text(claim, faiss_k=3, web_k=3)

    # 2. Generate verdict + explanation
    prompt       = build_prompt(claim, evidence_str)
    raw_response = get_llm_response(prompt)
    verdict, explanation = parse_response(raw_response)

    # 3. Propagation (Option 1) — only for known Twitter15 claims
    if tweet_id:
        prop = get_propagation(tweet_id)
    else:
        tid, prop = get_propagation_by_claim(claim)
        tweet_id = tid

    # 4. Psychological explanation (always generated)
    psych = generate_psychological_explanation(claim, verdict, prop)

    return {
        "claim":            claim,
        "verdict":          verdict,
        "explanation":      explanation,
        "faiss_evidence":   faiss_ev,
        "web_evidence":     web_ev,
        "propagation":      prop,
        "psych_explanation": psych,
        "tweet_id":         tweet_id,
        "has_propagation":  prop is not None,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(n_samples: int = 50):
    df      = load_claims().sample(n=n_samples, random_state=42)
    correct = 0
    for _, row in df.iterrows():
        claim      = row["claim"]
        true_label = row["label"]
        try:
            result    = verify_claim(claim, tweet_id=str(row["tweet_id"]))
            predicted = result["verdict"].lower()
            if predicted == true_label:
                correct += 1
            print(f"[{'✓' if predicted == true_label else '✗'}] True: {true_label} | Pred: {predicted} | {claim[:60]}")
        except Exception as e:
            print(f"[ERR] {claim[:60]} — {e}")
    accuracy = correct / n_samples * 100
    print(f"\nAccuracy: {correct}/{n_samples} = {accuracy:.1f}%")
    return accuracy


# ══════════════════════════════════════════════════════════════════════════════
#  QUICK TEST
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Test with a known Twitter15 claim
    df         = load_claims()
    sample_row = df.iloc[0]
    claim      = sample_row["claim"]
    tid        = str(sample_row["tweet_id"])

    print(f"\nTesting with known claim (tweet_id={tid}):\n  '{claim}'\n")
    result = verify_claim(claim, tweet_id=tid)

    print("Verdict        :", result["verdict"])
    print("Explanation    :", result["explanation"])
    print("Has propagation:", result["has_propagation"])
    if result["propagation"]:
        p = result["propagation"]
        print(f"Propagation    : {p['total_responses']} responses, "
              f"{p['retweets']} retweets, "
              f"{p['unique_users']} users, "
              f"{p['spread_hours']}h spread")
    print("\nPsychology     :", result["psych_explanation"])
    print("\nDatabase evidence:")
    for e in result["faiss_evidence"]:
        print("  -", e)
    print("\nWeb evidence:")
    for e in result["web_evidence"]:
        print("  -", e)