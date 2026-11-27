"""Ranked, per-exchange visual report (Plotly HTML) + CSV/JSON."""
import json
import pandas as pd
from plotly.subplots import make_subplots

COLORS = {"Bullish": "#2e9e5b", "Bearish": "#d64545", "Neutral": "#8a8f98"}


def generate(results: list, out_dir: str, title: str, banner: str = ""):
    df = pd.DataFrame(results)
    df.drop(columns=["notes"], errors="ignore").to_csv(f"{out_dir}/results.csv", index=False)
    with open(f"{out_dir}/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)

    parts = [f"<h1>{title}</h1>", f"<p style='color:#a33'>{banner}</p>" if banner else ""]
    for i, (ex, g) in enumerate(df.groupby("exchange", sort=False)):
        g = g.copy()
        g["sentiment_score"] = g.sentiment_score.fillna(0)
        g["total_mentions"] = g.mentions_posts + g.mentions_news
        g = g.sort_values(["total_mentions", "sentiment_score"], ascending=False)
        fig = make_subplots(rows=1, cols=3, subplot_titles=("Mentions (posts + news)", "Weighted sentiment", "Model P(up) t+1"))
        names = g.asset_name
        fig.add_bar(x=g.total_mentions, y=names, orientation="h", row=1, col=1, marker_color="#4a6fa5")
        fig.add_bar(x=g.sentiment_score, y=names, orientation="h", row=1, col=2,
                    marker_color=[COLORS[d] for d in g.direction])
        fig.add_bar(x=g.pred_prob_up, y=names, orientation="h", row=1, col=3, marker_color="#7a5ea8")
        fig.add_vline(x=0.5, line_dash="dot", row=1, col=3)
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
        cols = ["ticker", "asset_name", "current_price", "mentions_posts", "posts_scored", "mentions_news", "posts_span_days", "scoring_method", "sentiment_score", "direction", "position",
                "pred_price_t1", "support", "resistance", "dir_acc_oos", "baseline_acc", "model_reliable", "rationale"]
        parts.append(f"<h2>{ex}</h2>" + fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
                     + g[cols].to_html(index=False, border=0, classes="t", float_format=lambda v: f"{v:.3f}"))
    html = ("<html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            "<style>body{font-family:system-ui;margin:20px;max-width:1200px}.t{border-collapse:collapse;font-size:12px;"
            "display:block;overflow-x:auto}.t td,.t th{padding:4px 8px;border-bottom:1px solid #ddd;text-align:left}</style>"
            "</head><body>" + "".join(parts) + "</body></html>")
    with open(f"{out_dir}/report.html", "w", encoding="utf-8") as f:
        f.write(html)
