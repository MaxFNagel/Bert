#!/usr/bin/env python3
"""Run BERTopic on a collection of .ris bibliography files.

Follows the BERTopic "Best Practices" guide:
https://maartengr.github.io/BERTopic/getting_started/best_practices/best_practices.html

  1. Pre-calculate embeddings (cached to disk, reused between runs)
  2. Prevent stochastic behaviour (UMAP random_state)
  3. Control the number of topics (HDBSCAN min_cluster_size)
  4. Improve the default representation (CountVectorizer: stop words, n-grams, min_df)
  5. Additional representations (KeyBERTInspired, MaximalMarginalRelevance,
     optional PartOfSpeech)
  6. Train, (optionally) reduce outliers, and update the topic representations
  7. Visualise topics, documents (with 2D-reduced embeddings), hierarchy,
     and topics over time (using publication year from the RIS records)
  8. Serialise the model with safetensors

Usage:
    python bertopic_ris.py path/to/ris_folder [more files or folders ...] -o output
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
            title = _first(e.get("primary_title") or e.get("title") or e.get("translated_title")) or ""
            abstract = _first(e.get("abstract") or e.get("notes_abstract")) or ""
            keywords = e.get("keywords") or []
            rows.append(
                {
                    "source_file": f.name,
                    "title": str(title).strip(),
                    "abstract": str(abstract).strip(),
                    "keywords": "; ".join(map(str, keywords)),
                    "year": _year(e),
                    "journal": _first(e.get("secondary_title") or e.get("journal_name") or e.get("alternate_title3")) or "",
                    "authors": "; ".join(e.get("authors") or e.get("first_authors") or []),
                    "doi": str(_first(e.get("doi")) or "").strip().lower(),
                }
            )
    return pd.DataFrame(rows)


def clean_records(df: pd.DataFrame, require_abstract: bool) -> pd.DataFrame:
    n0 = len(df)
    df = df[df["title"].str.len() > 0].copy()

    # De-duplicate: same DOI, or same normalised title (common when merging
    # exports from several databases).
    df["_title_key"] = df["title"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    has_doi = df["doi"] != ""
    df = pd.concat([df[has_doi].drop_duplicates("doi"), df[~has_doi]])
    df = df.drop_duplicates("_title_key").drop(columns="_title_key")

    if require_abstract:
        df = df[df["abstract"].str.len() > 0]

    # Document text = title + abstract (strip common copyright boilerplate).
    abstract = df["abstract"].str.replace(r"(©|\(c\)|copyright).*$", "", regex=True, flags=re.I)
    df["text"] = (df["title"] + ". " + abstract).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.reset_index(drop=True)
    print(f"Loaded {n0} records -> {len(df)} documents after cleaning/de-duplication")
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


# --------------------------------------------------------------------------- #
# 2. Embeddings (pre-calculated and cached)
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
# 3. Build and fit the model
# --------------------------------------------------------------------------- #
def build_topic_model(args, embedding_model, n_docs: int):
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
    from bertopic.vectorizers import ClassTfidfTransformer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    # Prevent stochastic behaviour
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                      random_state=args.seed)

    # Control the number of topics. The guide's 150 is for ~50k docs; literature
    # exports are usually far smaller, so scale with corpus size by default.
    min_cluster_size = args.min_cluster_size or max(5, min(150, n_docs // 100))
    print(f"HDBSCAN min_cluster_size = {min_cluster_size}")
    hdbscan_model = HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean",
                            cluster_selection_method="eom", prediction_data=True)

    # Improve default representation
    min_df = 2 if n_docs >= 50 else 1
    stop_words = sorted(set(ENGLISH_STOP_WORDS) | set(ACADEMIC_STOPWORDS) | set(args.stopwords))
    vectorizer_model = CountVectorizer(stop_words=stop_words, min_df=min_df, ngram_range=(1, 2),
                                       token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b")
    # Down-weight words that are frequent across all topics
    ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)

    # Additional representations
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
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        representation_model=representation_model,
        top_n_words=10,
        calculate_probabilities=False,
        verbose=True,
    )


# --------------------------------------------------------------------------- #
# 4. Visualisations
# --------------------------------------------------------------------------- #
def save_visualisations(topic_model, docs, embeddings, df, out: Path, seed: int):
    from umap import UMAP

    n_topics = len(topic_model.get_topic_info()) - (1 if -1 in topic_model.topics_ else 0)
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

    # Documents: reduce embeddings to 2D once, as the guide recommends.
    reduced = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric="cosine",
                   random_state=seed).fit_transform(embeddings)
    np.save(out / "reduced_embeddings_2d.npy", reduced)
    titles = df["title"].str.slice(0, 120).tolist()
    attempt("documents", lambda: topic_model.visualize_documents(
        titles, reduced_embeddings=reduced, custom_labels=True, hide_annotations=False))

    # Topics over time using RIS publication year
    years = df["year"]
    if years.notna().sum() > 0.5 * len(df) and years.nunique() > 1:
        mask = years.notna().to_numpy()
        tdocs = [d for d, m in zip(docs, mask) if m]
        stamps = years[mask].astype(int).tolist()
        nr_bins = min(20, len(set(stamps)))
        def _tot():
            tot = topic_model.topics_over_time(tdocs, stamps, nr_bins=nr_bins)
            tot.to_csv(out / "topics_over_time.csv", index=False)
            return topic_model.visualize_topics_over_time(tot, top_n_topics=min(n_topics, 10),
                                                          custom_labels=True)
        # topics_over_time needs topics aligned with the docs it gets
        if mask.all():
            attempt("topics_over_time", _tot)
        else:
            saved = topic_model.topics_
            topic_model.topics_ = [t for t, m in zip(saved, mask) if m]
            attempt("topics_over_time", _tot)
            topic_model.topics_ = saved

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
                    help="sentence-transformers model (e.g. all-mpnet-base-v2, allenai-specter, "
                         "BAAI/bge-small-en-v1.5)")
    ap.add_argument("--min-cluster-size", type=int, default=None,
                    help="HDBSCAN min_cluster_size; larger = fewer topics (default: ~1%% of docs, 5..150)")
    ap.add_argument("--nr-topics", default=None,
                    help="optionally merge topics down to this number after fitting (int or 'auto')")
    ap.add_argument("--reduce-outliers", action="store_true",
                    help="reassign outlier documents (topic -1) to their nearest topic")
    ap.add_argument("--include-no-abstract", action="store_true",
                    help="keep records without an abstract (title only)")
    ap.add_argument("--pos", action="store_true",
                    help="add a PartOfSpeech representation (needs: python -m spacy download en_core_web_sm)")
    ap.add_argument("--stopwords", nargs="*", default=[],
                    help="extra stop words, e.g. your search terms that occur in every record")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    files = find_ris_files(args.inputs)
    if not files:
        sys.exit("No .ris files found.")
    print(f"Found {len(files)} RIS file(s)")
    df = clean_records(load_ris(files), require_abstract=not args.include_no_abstract)
    if len(df) < 20:
        sys.exit(f"Only {len(df)} usable documents; BERTopic needs more (ideally hundreds+). "
                 "Try --include-no-abstract or add more files.")
    docs = df["text"].tolist()

    embedding_model, embeddings = get_embeddings(docs, args.embedding_model, out)
    topic_model = build_topic_model(args, embedding_model, len(docs))
    topics, _ = topic_model.fit_transform(docs, embeddings)

    if args.nr_topics:
        nr = args.nr_topics if args.nr_topics == "auto" else int(args.nr_topics)
        topic_model.reduce_topics(docs, nr_topics=nr)
        topics = topic_model.topics_

    if args.reduce_outliers and -1 in topics:
        new_topics = topic_model.reduce_outliers(docs, topics, strategy="embeddings", embeddings=embeddings)
        topic_model.update_topics(docs, topics=new_topics,
                                  vectorizer_model=topic_model.vectorizer_model,
                                  ctfidf_model=topic_model.ctfidf_model,
                                  representation_model=topic_model.representation_model)
        topics = topic_model.topics_

    # Human-readable labels from the KeyBERT representation
    keybert = topic_model.topic_aspects_.get("KeyBERT", {})
    labels = {t: f"{t}: " + ", ".join(w for w, _ in words[:3] if w)
              for t, words in keybert.items()}
    if labels:
        topic_model.set_topic_labels(labels)

    # ----- Save results -----
    info = topic_model.get_topic_info()
    info.to_csv(out / "topic_info.csv", index=False)

    df["topic"] = topics
    label_map = dict(zip(info["Topic"], info.get("CustomName", info["Name"])))
    df["topic_label"] = df["topic"].map(label_map)
    doc_info = topic_model.get_document_info(docs)
    df["representative_doc"] = doc_info["Representative_document"].to_numpy()
    df.drop(columns="text").to_csv(out / "document_topics.csv", index=False)

    save_visualisations(topic_model, docs, embeddings, df, out, args.seed)

    topic_model.save(out / "model", serialization="safetensors", save_ctfidf=True,
                     save_embedding_model=args.embedding_model)
    (out / "run_config.json").write_text(json.dumps(vars(args) | {"n_docs": len(docs)}, indent=2))

    n_outliers = int((df["topic"] == -1).sum())
    print(f"\nDone: {info['Topic'].ne(-1).sum()} topics, {n_outliers} outlier docs "
          f"({n_outliers / len(df):.0%}).")
    print(info[["Topic", "Count"] + (["CustomName"] if "CustomName" in info else ["Name"])]
          .head(25).to_string(index=False))
    print(f"\nResults in {out.resolve()}")


if __name__ == "__main__":
    main()
