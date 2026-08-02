import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "report" / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

POSTS_PATH = ROOT / "data" / "processed" / "posts_processed.csv"
COMMENTS_PATH = ROOT / "data" / "processed" / "comments_processed.csv"
TOPICS_PATH = ROOT / "data" / "processed" / "comments_with_topics.csv"
SENTIMENT_PATH = (
    ROOT / "outputs" / "Sentiment_Analysis" / "comments_with_topics_sentiment.csv"
)

posts = pd.read_csv(POSTS_PATH, parse_dates=["created_datetime"])
comments = pd.read_csv(COMMENTS_PATH, parse_dates=["created_datetime"])
topics = pd.read_csv(TOPICS_PATH)
sentiment = pd.read_csv(SENTIMENT_PATH, parse_dates=["created_datetime"])


def classify_post_type(row):
    if row.get("is_gallery") is True:
        return "Gallery"
    if row.get("is_video") is True:
        return "Video"
    if row.get("is_self") is True:
        return "Text post"
    if pd.notna(row.get("url")) and str(row.get("url")).strip():
        return "Link post"
    return "Other"


posts["post_type"] = posts.apply(classify_post_type, axis=1)
post_types = posts["post_type"].value_counts()
post_subreddit = posts["subreddit"].value_counts()
comment_subreddit = comments["subreddit"].value_counts()

selftext = posts["selftext_raw"].fillna("").astype(str).str.strip()
usable_selftext = int((~selftext.isin(["", "[removed]", "[deleted]"])).sum())

topic_counts = topics["topic_label"].value_counts()
topic_percent = topic_counts / topic_counts.sum() * 100

sentiment_order = ["Negative", "Neutral", "Positive"]
sentiment_counts = sentiment["sentiment_label"].value_counts().reindex(
    sentiment_order, fill_value=0
)
sentiment_percent = sentiment_counts / sentiment_counts.sum() * 100

topic_sentiment = pd.crosstab(
    topics["topic_label"],
    sentiment.loc[topics.index, "sentiment_label"],
    normalize="index",
).reindex(columns=sentiment_order, fill_value=0)

# Topic assignments are keyed by comment id, so align sentiment explicitly.
topic_sentiment_source = topics[["id", "topic_label"]].merge(
    sentiment[["id", "sentiment_label", "sentiment_compound"]],
    on="id",
    how="inner",
    validate="one_to_one",
)
topic_sentiment = pd.crosstab(
    topic_sentiment_source["topic_label"],
    topic_sentiment_source["sentiment_label"],
    normalize="index",
).reindex(columns=sentiment_order, fill_value=0)

topic_sentiment_summary = topic_sentiment_source.groupby("topic_label").agg(
    comment_count=("id", "size"),
    mean_sentiment=("sentiment_compound", "mean"),
).join(topic_sentiment)

subreddit_sentiment = pd.crosstab(
    sentiment["subreddit"],
    sentiment["sentiment_label"],
    normalize="index",
).reindex(columns=sentiment_order, fill_value=0)

post_sentiment = sentiment.groupby("post_id").agg(
    analysed_comments=("id", "size"),
    mean_audience_sentiment=("sentiment_compound", "mean"),
).reset_index()

post_topic_counts = (
    topics.groupby(["post_id", "topic_label"]).size().reset_index(name="topic_comments")
)
dominant_topics = post_topic_counts.loc[
    post_topic_counts.groupby("post_id")["topic_comments"].idxmax()
].rename(columns={"topic_label": "dominant_topic"})

post_analysis = (
    posts[["id", "title_raw", "subreddit", "score", "num_comments"]]
    .rename(columns={"id": "post_id", "score": "post_score"})
    .merge(post_sentiment, on="post_id", how="left")
    .merge(
        dominant_topics[["post_id", "dominant_topic", "topic_comments"]],
        on="post_id",
        how="left",
    )
)

post_topic_summary = post_analysis.dropna(subset=["dominant_topic"]).groupby(
    "dominant_topic"
).agg(
    post_count=("post_id", "size"),
    median_post_score=("post_score", "median"),
    median_post_comments=("num_comments", "median"),
    mean_audience_sentiment=("mean_audience_sentiment", "mean"),
)

metrics = {
    "posts": int(len(posts)),
    "raw_root_comments": 6089,
    "flattened_comments": 19018,
    "processed_comments": int(len(comments)),
    "topic_documents": int(len(topics)),
    "filtered_comments": int(19018 - len(comments)),
    "usable_post_selftext": usable_selftext,
    "post_date_min": posts["created_datetime"].min().isoformat(),
    "post_date_max": posts["created_datetime"].max().isoformat(),
    "comment_date_min": comments["created_datetime"].min().isoformat(),
    "comment_date_max": comments["created_datetime"].max().isoformat(),
    "post_subreddit": {k: int(v) for k, v in post_subreddit.items()},
    "comment_subreddit": {k: int(v) for k, v in comment_subreddit.items()},
    "post_types": {k: int(v) for k, v in post_types.items()},
    "mean_post_score": float(posts["score"].mean()),
    "median_post_score": float(posts["score"].median()),
    "mean_post_comments": float(posts["num_comments"].mean()),
    "median_post_comments": float(posts["num_comments"].median()),
    "mean_sentiment": float(sentiment["sentiment_compound"].mean()),
    "sentiment_counts": {k: int(v) for k, v in sentiment_counts.items()},
    "sentiment_percent": {k: float(v) for k, v in sentiment_percent.items()},
    "topic_counts": {k: int(v) for k, v in topic_counts.items()},
    "topic_percent": {k: float(v) for k, v in topic_percent.items()},
}

with (ASSET_DIR / "metrics.json").open("w", encoding="utf-8") as handle:
    json.dump(metrics, handle, indent=2, ensure_ascii=True)

topic_sentiment_summary.to_csv(ASSET_DIR / "topic_sentiment_summary.csv")
subreddit_sentiment.to_csv(ASSET_DIR / "subreddit_sentiment.csv")
post_topic_summary.to_csv(ASSET_DIR / "post_topic_summary.csv")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAF8",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save_figure(name):
    plt.tight_layout()
    plt.savefig(ASSET_DIR / name, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close()


# Figure 1: subreddit composition at both levels.
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
post_subreddit.reindex(["anime", "Frieren"]).plot(
    kind="bar", ax=axes[0], color=["#3C78A8", "#61A56C"]
)
axes[0].set_title("Posts")
axes[0].set_ylabel("Records")
axes[0].tick_params(axis="x", rotation=0)
comment_subreddit.reindex(["anime", "Frieren"]).plot(
    kind="bar", ax=axes[1], color=["#3C78A8", "#61A56C"]
)
axes[1].set_title("Processed comments")
axes[1].set_ylabel("Records")
axes[1].tick_params(axis="x", rotation=0)
fig.suptitle("Corpus Composition by Subreddit", fontsize=14)
save_figure("figure_1_subreddit_composition.png")

# Figure 2: post format explains why comments are the primary text corpus.
post_types.sort_values().plot(
    kind="barh", figsize=(8.2, 4.2), color="#4C7A93"
)
plt.title("Post Type Distribution")
plt.xlabel("Posts")
plt.ylabel("")
for index, value in enumerate(post_types.sort_values()):
    plt.text(value + 1, index, str(value), va="center")
save_figure("figure_2_post_types.png")

# Figure 3: topic prevalence.
topic_percent.sort_values().plot(
    kind="barh", figsize=(9.2, 5.2), color="#5E7F62"
)
plt.title("Topic Prevalence in the Analysable Comment Corpus")
plt.xlabel("Topic-assigned comments (%)")
plt.ylabel("")
for index, value in enumerate(topic_percent.sort_values()):
    plt.text(value + 0.4, index, f"{value:.1f}%", va="center", fontsize=9)
plt.xlim(0, topic_percent.max() + 7)
save_figure("figure_3_topic_prevalence.png")

# Figure 4: overall sentiment.
sentiment_percent.plot(
    kind="bar", figsize=(7.2, 4.4), color=["#B65C5C", "#999999", "#4B9365"]
)
plt.title("Overall Audience Sentiment")
plt.xlabel("")
plt.ylabel("Processed comments (%)")
plt.xticks(rotation=0)
for index, value in enumerate(sentiment_percent):
    plt.text(index, value + 1, f"{value:.1f}%", ha="center", fontsize=10)
plt.ylim(0, sentiment_percent.max() + 8)
save_figure("figure_4_overall_sentiment.png")

# Figure 5: topic-sentiment interaction.
topic_sentiment.sort_values("Positive").plot(
    kind="barh",
    stacked=True,
    figsize=(9.5, 5.6),
    color=["#B65C5C", "#999999", "#4B9365"],
)
plt.title("Sentiment Distribution by Topic")
plt.xlabel("Share of topic comments")
plt.ylabel("")
plt.legend(title="Sentiment", bbox_to_anchor=(1.01, 1), loc="upper left")
save_figure("figure_5_sentiment_by_topic.png")

# Figure 6: community-level comparison.
subreddit_sentiment.plot(
    kind="bar",
    stacked=True,
    figsize=(7.5, 4.5),
    color=["#B65C5C", "#999999", "#4B9365"],
)
plt.title("Sentiment Composition by Subreddit")
plt.xlabel("")
plt.ylabel("Share of comments")
plt.xticks(rotation=0)
plt.legend(title="Sentiment", bbox_to_anchor=(1.01, 1), loc="upper left")
save_figure("figure_6_subreddit_sentiment.png")

# Figure 7: require several posts and use a robust statistic for skewed scores.
engagement_plot = post_topic_summary.loc[
    post_topic_summary["post_count"] >= 5, ["post_count", "median_post_score"]
].sort_values("median_post_score")
engagement_plot["median_post_score"].plot(
    kind="barh", figsize=(9.2, 5.2), color="#8A6E3E"
)
plt.title("Median Post Score by Dominant Comment Topic (At Least 5 Posts)")
plt.xlabel("Median Reddit post score")
plt.ylabel("")
for index, (_, row) in enumerate(engagement_plot.iterrows()):
    plt.text(
        row["median_post_score"] + 2,
        index,
        f"n={int(row['post_count'])}",
        va="center",
        fontsize=9,
    )
save_figure("figure_7_post_engagement.png")

print(f"Generated report assets in {ASSET_DIR}")
