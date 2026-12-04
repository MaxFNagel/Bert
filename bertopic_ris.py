#!/usr/bin/env python3
"""Run BERTopic on a collection of .ris bibliography files.

Follows the BERTopic "Best Practices" guide:
https://maartengr.github.io/BERTopic/getting_started/best_practices/best_practices.html

  1. Clean the records (missing abstracts, front matter, 3-step de-duplication)
     and log the counts for a PRISMA flow diagram
  2. Pre-calculate embeddings once (cached to disk, reused everywhere)
  3. Fix all random seeds (UMAP random_state)
  4. Compare clustering settings on the stored embeddings and pick one where
     no single topic dominates (HDBSCAN eom/leaf, KMeans as a fallback)
  5. Improve topic labels (stop words incl. search terms, n-grams, c-TF-IDF,
     KeyBERTInspired + MaximalMarginalRelevance)
  6. Report outliers (no automatic reassignment unless --reduce-outliers)
  7. Visualise topics, documents, hierarchy, similarity and topics over time
  8. Export CSVs and save the model with safetensors

Usage:
    python bertopic_ris.py search2.ris -o output_search2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import rispy

SCRIPT_DIR = Path(__file__).resolve().parent

UMAP_PARAMS = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")

# Thresholds for the automatic choice of clustering settings (step 4)
MAX_TOPIC_SHARE = 0.40     # no topic may hold more than 40% of the documents
MAX_OUTLIER_SHARE = 0.35   # at most 35% of documents unassigned (topic -1)
MIN_TOPICS, MAX_TOPICS = 5, 40


# --------------------------------------------------------------------------- #
# 1. Load and clean RIS records
# --------------------------------------------------------------------------- #
def find_ris_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in {".ris", ".txt"}))
        elif p.is_file():
            files.append(p)
        else:
            print(f"warning: {p} not found, skipping", file=sys.stderr)
    return files


def _first(value):
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _year(entry: dict) -> int | None:
    for key in ("year", "publication_year", "date"):
        m = re.search(r"(1[89]\d\d|20\d\d)", str(entry.get(key) or ""))
        if m:
            return int(m.group(1))
    return None


def load_ris(files: list[Path]) -> pd.DataFrame:
    rows = []
    for f in files:
        text = f.read_text(encoding="utf-8-sig", errors="replace")
        try:
            entries = rispy.loads(text, skip_unknown_tags=True)
        except Exception as e:  # malformed file: report and continue
            print(f"warning: could not parse {f}: {e}", file=sys.stderr)
            continue
        for e in entries:
            # TI -> title, T1 -> primary_title; AB -> abstract, N2 -> notes_abstract
            title = _first(e.get("title") or e.get("primary_title") or e.get("translated_title")) or ""
            abstract = _first(e.get("abstract") or e.get("notes_abstract")) or ""
            doi = str(_first(e.get("doi")) or "").strip().lower()
            doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", doi)
            rows.append(
                {
                    "source_file": f.name,
                    "title": re.sub(r"\s+", " ", str(title)).strip(),
                    "abstract": re.sub(r"\s+", " ", str(abstract)).strip(),
                    "keywords": "; ".join(map(str, e.get("keywords") or [])),
                    "year": _year(e),
                    "journal": _first(e.get("secondary_title") or e.get("journal_name")
                                      or e.get("alternate_title3")) or "",
                    "authors": "; ".join(e.get("authors") or e.get("first_authors") or []),
                    "doi": doi,
                    # DB = name of database, DP = database provider
                    "database": _first(e.get("name_of_database") or e.get("database_provider")) or "",
                }
            )
    return pd.DataFrame(rows)


# Whole-title matches for front matter / non-papers
FRONT_MATTER_RE = re.compile(
    r"^\s*(editorial|guest editorial|editor'?s? note|closing|closing remarks|manifesto|afterword|"
    r"foreword|preface|prologue|epilogue|list of contributors|contributors|notes on contributors|"
    r"index|subject index|author index|table of contents|contents|front matter|back matter|"
    r"title page|copyright page|acknowledge?ments?|about the (authors?|editors?)|"
    r"(conference |workshop )?committees?)\s*\.?\s*$",
    re.I,
)
# Proceedings / conference volume entries, e.g. "9th Future Technologies Conference, FTC 2024"
PROCEEDINGS_RE = re.compile(
    r"(^\s*proceedings\b)"
    r"|(^\s*\d+(st|nd|rd|th)\b.*\b(conference|symposium|workshop|congress)\b)"
    r"|(\b(conference|symposium|workshop|congress)\s*,?\s*[A-Z][A-Za-z\-]{1,15}\s*'?\d{2,4}\s*$)"
    r"|(^\s*(an )?overview of the\b.*\b(conference|symposium|workshop|congress|meeting)\b)"
    r"|(^\s*(a )?report on\b.*(\b(conference|symposium|workshop|congress|meeting)s?\b|\b(19|20)\d\d\s*$))"
    r"|(^\s*(international|annual)\s+(conference|congress|symposium|workshop) on\b)",
    re.I,
)


def _norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


def clean_records(df: pd.DataFrame, min_abstract_chars: int, out: Path) -> pd.DataFrame:
    counts: list[tuple[str, int]] = []
    removed: list[pd.DataFrame] = []

    def step(label: str, keep: pd.Series | None = None, reason: str | None = None):
        nonlocal df
        if keep is not None:
            removed.append(df[~keep].assign(reason=reason))
            df = df[keep]
        counts.append((label, len(df)))
        print(f"  {label:<55} {len(df):>6}")

    print("\nRecord counts (for the PRISMA flow diagram):")
    step("Records loaded")

    # Strip copyright boilerplate before measuring abstract length
    df = df.assign(abstract=df["abstract"].str.replace(
        r"\s*(©|\(c\)\s*\d{4}|copyright\b).*$", "", regex=True, flags=re.I).str.strip())
    keep = (df["title"].str.len() > 0) & (df["abstract"].str.len() >= min_abstract_chars)
    step(f"After removing missing/short abstracts (<{min_abstract_chars} chars)", keep,
         "missing or short abstract")

    fm = df["title"].str.match(FRONT_MATTER_RE) | df["title"].str.contains(PROCEEDINGS_RE)
    step("After removing front matter / proceedings volumes", ~fm, "front matter / proceedings")

    # (a) DOI (empty DOIs are never treated as duplicates)
    dup = (df["doi"] != "") & df["doi"].duplicated()
    step("After de-duplication by DOI", ~dup, "duplicate DOI")

    # (b) normalised title + year (not title alone: different papers can share a title)
    key = _norm(df["title"]) + "|" + df["year"].fillna(-1).astype(int).astype(str)
    step("After de-duplication by title + year", ~key.duplicated(), "duplicate title + year")

    # (c) identical abstract (e.g. book chapters that share one abstract)
    step("After de-duplication by identical abstract", ~_norm(df["abstract"]).duplicated(),
         "identical abstract")

    pd.DataFrame(counts, columns=["step", "records"]).to_csv(out / "prisma_counts.csv", index=False)
    removed_df = pd.concat(removed) if removed else pd.DataFrame()
    if len(removed_df):
        removed_df[["reason", "title", "year", "doi", "database", "source_file"]].to_csv(
            out / "removed_records.csv", index=False)

    # Show what the content-based filters removed so it can be checked by hand
    for reason in ("front matter / proceedings", "identical abstract"):
        titles = removed_df.loc[removed_df.get("reason", pd.Series(dtype=str)) == reason, "title"] \
            if len(removed_df) else []
        if len(titles):
            print(f"\nRemoved as {reason} ({len(titles)}) - please check:")
            for t in titles:
                print(f"  - {t}")
    print(f"\n(all removed records with reasons: {out / 'removed_records.csv'})")

    df = df.reset_index(drop=True)
    df["text"] = df["title"] + ". " + df["abstract"]
    return df


# Words that appear in almost every abstract and make poor topic labels.
ACADEMIC_STOPWORDS = """
abstract background objective objectives aim aims purpose method methods methodology results result
conclusion conclusions discussion introduction study studies paper article research findings finding
analysis analyses analyzed analysed approach based using use used data evidence effect effects affect
affects associated association significant significantly showed shows show suggest suggests indicate
indicates implications discussed propose proposed present presented examine examines examined
investigate investigated investigates report reported review relation related relationship elsevier
ltd rights reserved copyright published wiley springer taylor francis author authors licence license
""".split()


def load_stopwords(args) -> list[str]:
    words = list(args.stopwords)
    path = Path(args.stopwords_file) if args.stopwords_file else None
    if path is None:  # default: stopwords.txt in the working folder or next to the script
        path = next((p for p in (Path("stopwords.txt"), SCRIPT_DIR / "stopwords.txt") if p.exists()), None)
    if path is not None:
        lines = [l.split("#")[0] for l in path.read_text(encoding="utf-8").splitlines()]
        words += [w.strip().lower() for l in lines for w in l.replace(",", " ").split() if w.strip()]
        print(f"Extra stop words from {path}: {', '.join(words)}")
    return words


# --------------------------------------------------------------------------- #
# 2. Embeddings (computed once, cached, reused everywhere)
# --------------------------------------------------------------------------- #
def get_embeddings(docs: list[str], model_name: str, cache_dir: Path):
    from sentence_transformers import SentenceTransformer

    embedding_model = SentenceTransformer(model_name)
    key = hashlib.sha1((model_name + "\x00" + "\x00".join(docs)).encode()).hexdigest()[:16]
    cache = cache_dir / f"embeddings_{key}.npy"
    if cache.exists():
        print(f"Using cached embeddings: {cache}")
        embeddings = np.load(cache)
    else:
        embeddings = embedding_model.encode(docs, show_progress_bar=True)
        np.save(cache, embeddings)
    return embedding_model, embeddings


# --------------------------------------------------------------------------- #
# 3. Clustering models and parameter comparison
# --------------------------------------------------------------------------- #
def make_cluster_model(method: str, min_cluster_size: int, min_samples: int, k: int, seed: int):
    if method == "kmeans":
        from sklearn.cluster import KMeans
        return KMeans(n_clusters=k, random_state=seed, n_init=10)
    from hdbscan import HDBSCAN
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, metric="euclidean",
                   cluster_selection_method=method, prediction_data=True)


def describe(labels: np.ndarray) -> dict:
    labels = np.asarray(labels)
    sizes = pd.Series(labels[labels != -1]).value_counts()
    n = len(labels)
    return {
        "n_topics": int(len(sizes)),
        "n_outliers": int((labels == -1).sum()),
        "outlier_share": round(float((labels == -1).mean()), 3),
        "largest_topic": int(sizes.iloc[0]) if len(sizes) else 0,
        "largest_share": round(float(sizes.iloc[0] / n), 3) if len(sizes) else 0.0,
    }


def compare_settings(embeddings, args, out: Path) -> tuple[pd.DataFrame, dict]:
    """Cluster the stored embeddings with several settings and pick one."""
    from umap import UMAP

    # Same UMAP settings and seed as the final model, so the results carry over.
    reducer = UMAP(**UMAP_PARAMS, random_state=args.seed).fit(embeddings)
    reduced = reducer.transform(embeddings)

    rows = []
    for mcs in (5, 8, 10, 15):
        for method in ("eom", "leaf"):
            labels = make_cluster_model(method, mcs, args.min_samples, 0, args.seed).fit(reduced).labels_
            rows.append({"method": method, "min_cluster_size": mcs, "min_samples": args.min_samples,
                         "k": None} | describe(labels))
    for k in (8, 10, 12):
        labels = make_cluster_model("kmeans", 0, 0, k, args.seed).fit(reduced).labels_
        rows.append({"method": "kmeans", "min_cluster_size": None, "min_samples": None, "k": k}
                    | describe(labels))
    table = pd.DataFrame(rows)
    table.to_csv(out / "parameter_comparison.csv", index=False)

    print("\nParameter comparison (same embeddings, same UMAP, seed "
          f"{args.seed}; min_samples={args.min_samples}):")
    print(table.to_string(index=False))

    ok = table[(table["method"] != "kmeans")
               & (table["largest_share"] <= MAX_TOPIC_SHARE)
               & (table["outlier_share"] <= MAX_OUTLIER_SHARE)
               & table["n_topics"].between(MIN_TOPICS, MAX_TOPICS)]
    if len(ok):
        # fewest outliers; on ties prefer larger clusters (more stable, easier to interpret)
        best = ok.sort_values(["n_outliers", "min_cluster_size"], ascending=[True, False]).iloc[0]
        choice = {"method": best["method"], "min_cluster_size": int(best["min_cluster_size"]), "k": None}
        reason = (f"HDBSCAN ({choice['method']}, min_cluster_size={choice['min_cluster_size']}) is the "
                  f"setting with the fewest outliers among those where no topic holds more than "
                  f"{MAX_TOPIC_SHARE:.0%} of documents, at most {MAX_OUTLIER_SHARE:.0%} are outliers, "
                  f"and there are {MIN_TOPICS}-{MAX_TOPICS} topics.")
    else:
        choice = {"method": "kmeans", "min_cluster_size": None, "k": 10}
        reason = ("No HDBSCAN setting met the criteria (a dominant topic, too many outliers, or too "
                  "few/many topics), so KMeans with k=10 is used. KMeans assigns every document "
                  "to a topic (no outliers); compare k=8/10/12 with --cluster kmeans --k N.")
    print(f"\nRecommended: {reason}")
    return table, choice | {"reason": reason}


# --------------------------------------------------------------------------- #
# 4. Build the topic model
# --------------------------------------------------------------------------- #
def build_topic_model(args, embedding_model, cluster_model, stopwords: list[str], n_docs: int):
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
    from bertopic.vectorizers import ClassTfidfTransformer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    from umap import UMAP

    umap_model = UMAP(**UMAP_PARAMS, random_state=args.seed)

    # Topic labels only (does not affect clustering)
    stop_words = sorted(set(ENGLISH_STOP_WORDS) | set(ACADEMIC_STOPWORDS) | set(stopwords))
    vectorizer_model = CountVectorizer(stop_words=stop_words, min_df=2 if n_docs >= 50 else 1,
                                       ngram_range=(1, 2),
                                       token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b")
    ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)

    representation_model = {
        "KeyBERT": KeyBERTInspired(),
        "MMR": MaximalMarginalRelevance(diversity=0.3),
    }
    if args.pos:
        from bertopic.representation import PartOfSpeech
        representation_model["POS"] = PartOfSpeech("en_core_web_sm")

    return BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=cluster_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        representation_model=representation_model,
        top_n_words=10,
        calculate_probabilities=False,
        verbose=True,
    )


# --------------------------------------------------------------------------- #
# 5. Visualisations
# --------------------------------------------------------------------------- #
def save_visualisations(topic_model, docs, embeddings, df, out: Path, seed: int):
    from umap import UMAP

    n_topics = len(set(topic_model.topics_) - {-1})
    figs = {}

    def attempt(name, fn):
        try:
            figs[name] = fn()
        except Exception as e:
            print(f"  skipped {name}: {e}")

    def barchart():
        fig = topic_model.visualize_barchart(top_n_topics=min(n_topics, 40), n_words=8,
                                             custom_labels=True, width=380, height=340)
        # Wrap long subplot titles so they don't run into each other
        for ann in fig.layout.annotations:
            ann.text = "<br>".join(textwrap.wrap(ann.text, 30)[:2])
            ann.font.size = 13
        fig.update_layout(font=dict(size=13), margin=dict(t=110))
        return fig
    attempt("barchart", barchart)

    if n_topics >= 3:
        attempt("intertopic_distance", lambda: topic_model.visualize_topics(custom_labels=True))
        attempt("hierarchy", lambda: topic_model.visualize_hierarchy(custom_labels=True))
        attempt("heatmap", lambda: topic_model.visualize_heatmap(custom_labels=True))
    else:
        print(f"  skipped intertopic_distance, hierarchy, heatmap: only {n_topics} topic(s)")

    # Documents: 2D UMAP of the stored embeddings, full titles as hover text
    reduced = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric="cosine",
                   random_state=seed).fit_transform(embeddings)
    np.save(out / "reduced_embeddings_2d.npy", reduced)
    titles = df["title"].tolist()
    attempt("documents", lambda: topic_model.visualize_documents(
        titles, reduced_embeddings=reduced, custom_labels=True, hide_annotations=False))

    # Topics over time using the publication year
    years = df["year"]
    if years.notna().sum() > 0.5 * len(df) and years.nunique() > 1:
        mask = years.notna().to_numpy()
        tdocs = [d for d, m in zip(docs, mask) if m]
        stamps = years[mask].astype(int).tolist()
        # One point per publication year. (Binning labels each bin by its left edge,
        # which shifted every year by one; only bin when there are many years.)
        nr_bins = 20 if len(set(stamps)) > 20 else None

        def _tot():
            tot = topic_model.topics_over_time(tdocs, stamps, nr_bins=nr_bins)
            tot.to_csv(out / "topics_over_time.csv", index=False)
            return topic_model.visualize_topics_over_time(tot, top_n_topics=min(n_topics, 10),
                                                          custom_labels=True)
        saved = topic_model.topics_
        topic_model.topics_ = [t for t, m in zip(saved, mask) if m]  # align with tdocs
        attempt("topics_over_time", _tot)
        topic_model.topics_ = saved
        print(f"  note: topics over time uses publication year; the latest year ({max(stamps)}) "
              f"may be incomplete if the search was run during that year.")
    else:
        print("  skipped topics_over_time: too few records with a publication year")

    viz = out / "visualizations"
    viz.mkdir(exist_ok=True)
    for name, fig in figs.items():
        fig.write_html(viz / f"{name}.html")
    print(f"Wrote {len(figs)} visualisations to {viz}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help=".ris files and/or folders containing them")
    ap.add_argument("-o", "--output", default="output", help="output folder (default: output)")
    ap.add_argument("--embedding-model", default="all-MiniLM-L6-v2",
                    help="sentence-transformers model (default: all-MiniLM-L6-v2)")
    ap.add_argument("--cluster", choices=["auto", "eom", "leaf", "kmeans"], default="auto",
                    help="clustering: 'auto' picks from the parameter comparison (default); "
                         "eom/leaf = HDBSCAN cluster_selection_method; kmeans = fixed number of topics")
    ap.add_argument("--min-cluster-size", type=int, default=8,
                    help="HDBSCAN min_cluster_size for --cluster eom/leaf (default: 8)")
    ap.add_argument("--min-samples", type=int, default=3, help="HDBSCAN min_samples (default: 3)")
    ap.add_argument("--k", type=int, default=10, help="number of topics for --cluster kmeans (default: 10)")
    ap.add_argument("--min-abstract-chars", type=int, default=50,
                    help="drop records whose abstract is shorter than this (default: 50)")
    ap.add_argument("--nr-topics", default=None,
                    help="optionally merge topics down to this number after fitting (int or 'auto')")
    ap.add_argument("--reduce-outliers", action="store_true",
                    help="reassign outlier documents (topic -1) to the most similar topic")
    ap.add_argument("--stopwords", nargs="*", default=[], help="extra stop words for topic labels")
    ap.add_argument("--stopwords-file", default=None,
                    help="file with extra stop words (default: stopwords.txt if present)")
    ap.add_argument("--pos", action="store_true",
                    help="add a PartOfSpeech representation (needs: python -m spacy download en_core_web_sm)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import bertopic
    import sentence_transformers
    print(f"BERTopic {bertopic.__version__} | sentence-transformers {sentence_transformers.__version__} "
          f"| embedding model: {args.embedding_model} | seed: {args.seed}")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # ----- 1. Data -----
    files = find_ris_files(args.inputs)
    if not files:
        sys.exit("No .ris files found.")
    print(f"Found {len(files)} RIS file(s): {', '.join(f.name for f in files)}")
    df = clean_records(load_ris(files), args.min_abstract_chars, out)
    if len(df) < 20:
        sys.exit(f"Only {len(df)} usable documents; BERTopic needs more (ideally hundreds+).")
    docs = df["text"].tolist()
    stopwords = load_stopwords(args)

    # ----- 2. Embeddings -----
    embedding_model, embeddings = get_embeddings(docs, args.embedding_model, out)

    # ----- 3. Clustering choice -----
    comparison, rec = compare_settings(embeddings, args, out)
    if args.cluster == "auto":
        method, mcs, k = rec["method"], rec["min_cluster_size"] or args.min_cluster_size, rec["k"] or args.k
        choice_note = f"auto: {rec['reason']}"
    else:
        method, mcs, k = args.cluster, args.min_cluster_size, args.k
        choice_note = "set manually with --cluster"
    setting = f"KMeans k={k}" if method == "kmeans" else \
        f"HDBSCAN {method}, min_cluster_size={mcs}, min_samples={args.min_samples}"
    print(f"\nFinal clustering: {setting} ({'auto' if args.cluster == 'auto' else 'manual'})")
    cluster_model = make_cluster_model(method, mcs, args.min_samples, k, args.seed)

    # ----- 4. Fit -----
    topic_model = build_topic_model(args, embedding_model, cluster_model, stopwords, len(docs))
    topics, probs = topic_model.fit_transform(docs, embeddings)

    if args.nr_topics:
        nr = args.nr_topics if args.nr_topics == "auto" else int(args.nr_topics)
        topic_model.reduce_topics(docs, nr_topics=nr)
        topics, probs = topic_model.topics_, None

    # ----- 5. Outliers: report; reassign only on request -----
    topics = list(topics)
    n_out = topics.count(-1)
    print(f"\nOutliers (topic -1): {n_out} of {len(docs)} documents ({n_out / len(docs):.0%})")
    if n_out and (args.reduce_outliers or n_out / len(docs) > 0.30):
        new_topics = topic_model.reduce_outliers(docs, topics, strategy="embeddings", embeddings=embeddings)
        preview = pd.DataFrame({"before": pd.Series(topics).value_counts(),
                                "after_reassignment": pd.Series(new_topics).value_counts()}) \
            .fillna(0).astype(int).rename_axis("topic").reset_index()
        preview.to_csv(out / "outlier_reassignment_preview.csv", index=False)
        if args.reduce_outliers:
            topic_model.update_topics(docs, topics=new_topics,
                                      vectorizer_model=topic_model.vectorizer_model,
                                      ctfidf_model=topic_model.ctfidf_model,
                                      representation_model=topic_model.representation_model)
            topics, probs = list(topic_model.topics_), None
            print("Outliers reassigned by embedding similarity (--reduce-outliers).")
        else:
            print("More than 30% are outliers. Reassigning them by embedding similarity would give "
                  "(not applied; rerun with --reduce-outliers to apply):")
            print(preview.to_string(index=False))

    # Human-readable labels from the KeyBERT representation
    keybert = topic_model.topic_aspects_.get("KeyBERT", {})
    labels = {t: f"{t}: " + ", ".join(w for w, _ in words[:3] if w) for t, words in keybert.items()}
    if labels:
        topic_model.set_topic_labels(labels)

    # ----- 6. Exports -----
    info = topic_model.get_topic_info()
    info.to_csv(out / "topic_info.csv", index=False)

    label_map = dict(zip(info["Topic"], info.get("CustomName", info["Name"])))
    df["topic"] = topics
    df["topic_name"] = df["topic"].map(label_map)
    if probs is not None and np.ndim(probs) == 1 and len(probs) == len(df):
        df["topic_probability"] = np.round(probs, 4)
    doc_info = topic_model.get_document_info(docs)
    df["representative_doc"] = doc_info["Representative_document"].to_numpy()
    front = ["title", "doi", "year", "database", "topic", "topic_name"] + \
        (["topic_probability"] if "topic_probability" in df else [])
    rest = [c for c in df.columns if c not in front + ["text"]]
    df[front + rest].to_csv(out / "document_topics.csv", index=False)

    print("\nVisualisations:")
    save_visualisations(topic_model, docs, embeddings, df, out, args.seed)

    topic_model.save(out / "model", serialization="safetensors", save_ctfidf=True,
                     save_embedding_model=args.embedding_model)
    (out / "run_config.json").write_text(json.dumps(
        vars(args) | {"n_docs": len(docs), "final_clustering": setting, "clustering_choice": choice_note,
                      "bertopic_version": bertopic.__version__}, indent=2))

    # ----- 7. Summary -----
    real = info[info["Topic"] != -1]
    n_out = int((df["topic"] == -1).sum())
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    print(f"Documents analysed : {len(docs)}")
    print(f"Embedding model    : {args.embedding_model}")
    print(f"Clustering         : {setting}")
    print(f"                     ({choice_note})")
    print(f"Topics             : {len(real)}")
    print(f"Outliers (-1)      : {n_out} ({n_out / len(docs):.0%})")
    largest = real.iloc[0]["Count"] / len(docs) if len(real) else 0
    print(f"Largest topic      : {largest:.0%} of documents")
    print("\nThree largest topics:")
    for _, r in real.head(3).iterrows():
        print(f"  {r.get('CustomName', r['Name'])}  ({r['Count']} docs)")
        print(f"      top words: {', '.join(w for w in r['Representation'][:8] if w)}")
    print("\nCheck manually:")
    print(f"  - removed_records.csv: front matter and identical-abstract removals "
          f"(first record of each duplicate group was kept)")
    print(f"  - prisma_counts.csv: record counts per cleaning step")
    print(f"  - parameter_comparison.csv: all clustering settings that were compared")
    print(f"\nAll results in {out.resolve()}")


if __name__ == "__main__":
    main()
