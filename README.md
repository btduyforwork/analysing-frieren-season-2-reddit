# Frieren Season 2 Reddit Analysis

This project analyses Reddit discussions about *Frieren: Beyond Journey's End* Season 2. Posts and comments from `r/Frieren` and `r/anime` are used to identify the main discussion topics, measure audience sentiment, and compare reactions across topics and communities.

## Research Questions

1. What topics dominate Reddit discussions about Frieren Season 2?
2. What sentiment is expressed overall and within each topic?
3. How do sentiment patterns differ between `r/Frieren` and `r/anime`?

## Methods

- **Data source:** Reddit posts and comments collected through Arctic Shift.
- **Topic modelling:** TF-IDF vectorisation followed by Non-negative Matrix Factorisation (NMF).
- **Model selection:** Candidate models were compared using reconstruction error, topic diversity, and manual interpretation of representative comments.
- **Sentiment analysis:** VADER classified comments as positive, neutral, or negative using the standard compound-score thresholds.
- **Combined analysis:** Topic and sentiment results were combined to compare sentiment by topic, subreddit, and post engagement.

## Project Structure

```text
.
|-- data/                         # Raw and processed data (not committed)
|-- notebooks/
|   |-- 01_EDA.ipynb
|   |-- 02_Preprocessing.ipynb
|   |-- 03_Topic_Analysis.ipynb
|   |-- 04_Sentiment_Analysis.ipynb
|   `-- 05_Combined_Analysis.ipynb
|-- outputs/                      # Generated tables and analysis figures
|-- report/                       # Final report and report assets
|-- src/data/                     # Reddit data-collection scripts
|-- environment.yml              # Conda environment definition
`-- README.md
```

## Running the Project

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate social_env
```

Open Jupyter and run the notebooks in numerical order:

```bash
jupyter notebook
```

The notebooks form a sequential pipeline. Each notebook uses files produced by the previous stage, so they should be run from `01_EDA.ipynb` through `05_Combined_Analysis.ipynb`.

## Main Results

- The final topic corpus contained 16,939 comments.
- Seven topics were selected for the NMF model.
- *Demons, Magic, and Combat* was the largest topic, representing 45.3% of topic-assigned comments.
- Overall sentiment was mainly positive: 53.7% positive, 24.3% negative, and 22.0% neutral.
- Sentiment distributions in `r/Frieren` and `r/anime` were broadly similar.

## Data Availability

The raw and processed Reddit datasets are not included in this repository because of file size and data-sharing considerations. The collection scripts are available in `src/data/`, and the notebooks document the processing and analysis workflow.

To use the project with local data, place the required files in the corresponding `data/raw/` and `data/processed/` directories before running the notebooks.

## Limitations

- VADER may misinterpret sarcasm, fandom language, and negative story vocabulary as negative audience opinion.
- NMF assigns each comment to its highest-weight topic, although some comments may discuss multiple themes.
- Differences between subreddits are descriptive and were not tested for statistical significance.
- The collected dataset represents the selected communities and observation period rather than all Frieren viewers.

## Report

The final Word report is available at `report/Frieren_Reddit_Analysis_Report.docx`.
