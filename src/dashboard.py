from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.predict import generate_predictions


PROBABILITY_COLUMNS = ["p_team_a_win", "p_draw", "p_team_b_win"]
WC_COLORS = ["#007a3d", "#c8102e", "#0057b8", "#f7c600", "#111111"]


def run_dashboard() -> None:
    st.set_page_config(page_title="World Cup 2026 Predictor", page_icon="WC", layout="wide")
    _inject_styles()

    predictions = _load_or_generate_predictions()
    prediction_features = _load_csv_if_exists(config.PROCESSED_DATA_DIR / "prediction_features.csv")
    teams = _load_csv_if_exists(config.TEAMS_2026_PATH)
    context = _load_csv_if_exists(config.MATCH_CONTEXT_2026_PATH)
    players = _load_csv_if_exists(config.PLAYERS_2026_PATH)
    lineups = _load_csv_if_exists(config.LINEUPS_2026_PATH)
    opponent_history = _load_csv_if_exists(config.OPPONENT_HISTORY_2026_PATH)
    knockout = _load_csv_if_exists(config.KNOCKOUT_SCHEDULE_2026_PATH)
    metrics = _load_metrics()

    country_view = build_country_view(predictions, teams)
    filtered = _sidebar_filters(predictions)

    _render_header(filtered, country_view)

    tabs = st.tabs(["Overview", "Matches", "Countries", "Players", "Bracket", "Model", "Data"])
    with tabs[0]:
        _render_overview(filtered, country_view)
    with tabs[1]:
        _render_match_explorer(filtered, prediction_features, context, lineups, opponent_history)
    with tabs[2]:
        _render_country_view(country_view, teams)
    with tabs[3]:
        _render_players(players, lineups)
    with tabs[4]:
        _render_bracket(knockout)
    with tabs[5]:
        _render_metrics(metrics)
    with tabs[6]:
        _render_data_tables(predictions, country_view, players, lineups, context)


def build_country_view(predictions: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    base_columns = ["match_id", "date", "team_a", "team_b", "p_team_a_win", "p_draw", "p_team_b_win"]
    optional_columns = [column for column in ["group", "round", "stadium", "city", "country"] if column in predictions]

    team_a = predictions[base_columns + optional_columns].copy()
    team_a = team_a.rename(
        columns={
            "team_a": "country_name",
            "team_b": "opponent",
            "p_team_a_win": "p_win",
            "p_team_b_win": "p_loss",
        }
    )
    team_a["side"] = "team_a"

    team_b = predictions[base_columns + optional_columns].copy()
    team_b = team_b.rename(
        columns={
            "team_b": "country_name",
            "team_a": "opponent",
            "p_team_b_win": "p_win",
            "p_team_a_win": "p_loss",
        }
    )
    team_b["side"] = "team_b"

    view = pd.concat([team_a, team_b], ignore_index=True)
    view["date"] = pd.to_datetime(view["date"])
    view["expected_points"] = (3 * view["p_win"]) + view["p_draw"]
    view["p_not_lose"] = view["p_win"] + view["p_draw"]

    if not teams.empty and {"team", "confederation", "is_host", "primary_color"}.issubset(teams.columns):
        view = view.merge(
            teams.rename(columns={"team": "country_name"}),
            on="country_name",
            how="left",
            suffixes=("", "_team"),
        )
        if "group_team" in view.columns and "group" in view.columns:
            view["group"] = view["group"].fillna(view["group_team"])
    return view.sort_values(["country_name", "date", "match_id"])


def _load_or_generate_predictions() -> pd.DataFrame:
    if not config.PREDICTIONS_PATH.exists():
        generate_predictions()
    predictions = pd.read_csv(config.PREDICTIONS_PATH)
    predictions["date"] = pd.to_datetime(predictions["date"])
    return predictions.sort_values(["date", "match_id"])


def _load_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _load_metrics() -> dict[str, object]:
    if not config.MODEL_METRICS_PATH.exists():
        return {}
    with config.MODEL_METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _sidebar_filters(predictions: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.markdown("### Controls")
        if st.button("Regenerate predictions", width="stretch"):
            with st.spinner("Training model and generating predictions..."):
                generate_predictions()
            st.success("Predictions updated.")

        countries = sorted(set(predictions["team_a"]).union(predictions["team_b"]))
        selected_countries = st.multiselect("Countries", countries)
        group_options = sorted(predictions["group"].dropna().unique()) if "group" in predictions else []
        selected_groups = st.multiselect("Groups", group_options)
        min_confidence = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.01)
        result_filter = st.multiselect(
            "Predicted result",
            ["team_a_win", "draw", "team_b_win"],
            default=["team_a_win", "draw", "team_b_win"],
        )
        date_range = st.date_input(
            "Date range",
            value=(predictions["date"].min().date(), predictions["date"].max().date()),
            min_value=predictions["date"].min().date(),
            max_value=predictions["date"].max().date(),
        )

    filtered = predictions.copy()
    if selected_countries:
        filtered = filtered[
            filtered["team_a"].isin(selected_countries) | filtered["team_b"].isin(selected_countries)
        ]
    if selected_groups and "group" in filtered:
        filtered = filtered[filtered["group"].isin(selected_groups)]
    filtered = filtered[filtered["confidence"] >= min_confidence]
    filtered = filtered[filtered["predicted_result"].isin(result_filter)]

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        filtered = filtered[(filtered["date"] >= start) & (filtered["date"] <= end)]
    return filtered


def _render_header(predictions: pd.DataFrame, country_view: pd.DataFrame) -> None:
    top_favorite = "n/a"
    if not predictions.empty:
        strongest = predictions.loc[predictions["confidence"].idxmax()]
        top_favorite = f"{_favorite_name(strongest)} ({strongest['confidence']:.0%})"

    st.markdown(
        """
        <div class="hero-band">
          <div>
            <p class="eyebrow">Canada - Mexico - United States 2026</p>
            <h1>World Cup Predictor</h1>
          </div>
          <div class="live-pill">Model board</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Visible matches", f"{len(predictions):,}")
    col2.metric("Countries", f"{country_view['country_name'].nunique():,}")
    col3.metric(
        "Avg confidence",
        f"{predictions['confidence'].mean():.1%}" if not predictions.empty else "0.0%",
    )
    col4.metric("Strongest pick", top_favorite)


def _render_overview(predictions: pd.DataFrame, country_view: pd.DataFrame) -> None:
    left, right = st.columns([1.1, 0.9])
    with left:
        st.subheader("Match Calendar")
        daily = (
            predictions.assign(date_label=predictions["date"].dt.strftime("%b %d"))
            .groupby("date_label", as_index=False)
            .agg(matches=("match_id", "count"), avg_confidence=("confidence", "mean"))
        )
        fig = px.bar(
            daily,
            x="date_label",
            y="matches",
            color="avg_confidence",
            color_continuous_scale=["#0057b8", "#f7c600", "#c8102e"],
        )
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=25, b=10), xaxis_title="", yaxis_title="Matches")
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Outcome Mix")
        mix = pd.DataFrame(
            {
                "Outcome": ["Team A win", "Draw", "Team B win"],
                "Probability": [
                    predictions["p_team_a_win"].mean() if not predictions.empty else 0,
                    predictions["p_draw"].mean() if not predictions.empty else 0,
                    predictions["p_team_b_win"].mean() if not predictions.empty else 0,
                ],
            }
        )
        fig = px.pie(mix, names="Outcome", values="Probability", hole=0.52, color_discrete_sequence=WC_COLORS)
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=25, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Projected Group Tables")
    group_tables = _projected_group_tables(country_view)
    if group_tables.empty:
        st.warning("No group data found.")
    else:
        st.dataframe(_format_percent_columns(group_tables, ["avg_win_probability"]), width="stretch", hide_index=True)


def _render_match_explorer(
    predictions: pd.DataFrame,
    prediction_features: pd.DataFrame,
    context: pd.DataFrame,
    lineups: pd.DataFrame,
    opponent_history: pd.DataFrame,
) -> None:
    if predictions.empty:
        st.warning("No matches match the current filters.")
        return

    match_labels = [
        f"{row.match_id} | {row.date.date()} | {row.team_a} vs {row.team_b}"
        for row in predictions.itertuples(index=False)
    ]
    selected_label = st.selectbox("Select a match", match_labels)
    match = predictions.iloc[match_labels.index(selected_label)]
    match_id = int(match["match_id"])

    st.markdown('<div class="match-card">', unsafe_allow_html=True)
    left, right = st.columns([1.0, 1.05])
    with left:
        st.subheader(f"{match['team_a']} vs {match['team_b']}")
        meta = _match_meta(match)
        st.caption(meta)
        p1, p2, p3 = st.columns(3)
        p1.metric(match["team_a"], f"{match['p_team_a_win']:.1%}")
        p2.metric("Draw", f"{match['p_draw']:.1%}")
        p3.metric(match["team_b"], f"{match['p_team_b_win']:.1%}")
        st.progress(float(match["confidence"]), text=f"{_favorite_name(match)} confidence")

    with right:
        chart_data = pd.DataFrame(
            {
                "Outcome": [match["team_a"], "Draw", match["team_b"]],
                "Probability": [match["p_team_a_win"], match["p_draw"], match["p_team_b_win"]],
            }
        )
        fig = px.bar(
            chart_data,
            x="Probability",
            y="Outcome",
            orientation="h",
            range_x=(0, 1),
            color="Outcome",
            color_discrete_sequence=WC_COLORS,
            text=chart_data["Probability"].map(lambda value: f"{value:.1%}"),
        )
        fig.update_layout(showlegend=False, height=310, margin=dict(l=10, r=10, t=25, b=10))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    details_left, details_right = st.columns(2)
    with details_left:
        _render_form_snapshot(match_id, prediction_features)
        _render_conditions(match_id, context)
    with details_right:
        _render_lineups(match_id, lineups)
        _render_opponent_history(match, opponent_history)

    st.subheader("Match Board")
    st.dataframe(_display_predictions(predictions), width="stretch", hide_index=True)


def _render_form_snapshot(match_id: int, prediction_features: pd.DataFrame) -> None:
    st.markdown("#### Recent Form Snapshot")
    if prediction_features.empty or "match_id" not in prediction_features:
        st.info("No engineered form data available.")
        return
    rows = prediction_features[prediction_features["match_id"].astype(float).astype(int) == match_id]
    if rows.empty:
        st.info("No engineered form data available for this match.")
        return
    row = rows.iloc[0]
    form = pd.DataFrame(
        {
            "Metric": ["Elo", "Form last 5", "Form last 10", "Goals last 10", "Conceded last 10"],
            str(row["team_a"]): [
                row["elo_team_a"],
                row["recent_form_5_team_a"],
                row["recent_form_10_team_a"],
                row["goals_scored_last_10_team_a"],
                row["goals_conceded_last_10_team_a"],
            ],
            str(row["team_b"]): [
                row["elo_team_b"],
                row["recent_form_5_team_b"],
                row["recent_form_10_team_b"],
                row["goals_scored_last_10_team_b"],
                row["goals_conceded_last_10_team_b"],
            ],
        }
    )
    st.dataframe(form, width="stretch", hide_index=True)


def _render_conditions(match_id: int, context: pd.DataFrame) -> None:
    st.markdown("#### Conditions")
    if context.empty:
        st.info("No match-condition data loaded.")
        return
    rows = context[context["match_id"] == match_id]
    if rows.empty:
        st.info("No match-condition row for this match.")
        return
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_lineups(match_id: int, lineups: pd.DataFrame) -> None:
    st.markdown("#### Lineups")
    if lineups.empty:
        st.info("No lineup data loaded yet.")
        return
    rows = lineups[lineups["match_id"] == match_id]
    if rows.empty:
        st.info("Lineups not announced for this match yet.")
        return
    st.dataframe(rows.sort_values(["team", "is_starter", "position"], ascending=[True, False, True]), width="stretch", hide_index=True)


def _render_opponent_history(match: pd.Series, opponent_history: pd.DataFrame) -> None:
    st.markdown("#### Head To Head")
    if opponent_history.empty:
        st.info("No opponent-history data loaded.")
        return
    pair = {match["team_a"], match["team_b"]}
    rows = opponent_history[
        opponent_history.apply(lambda row: {row["team_a"], row["team_b"]} == pair, axis=1)
    ]
    if rows.empty:
        st.info("No verified head-to-head row for this pair.")
        return
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_country_view(country_view: pd.DataFrame, teams: pd.DataFrame) -> None:
    summary = _country_summary(country_view)
    left, right = st.columns([0.92, 1.08])
    with left:
        st.subheader("Country Outlook")
        st.dataframe(
            _format_percent_columns(
                summary,
                ["avg_win_probability", "avg_not_lose_probability", "best_single_match_win_probability"],
            ),
            width="stretch",
            hide_index=True,
        )

    with right:
        st.subheader("Expected Points Leaders")
        fig = px.bar(
            summary.head(24),
            x="expected_points",
            y="country_name",
            orientation="h",
            color="avg_win_probability",
            color_continuous_scale=["#0057b8", "#f7c600", "#c8102e"],
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=620,
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis_title="Expected group points",
            yaxis_title="",
            coloraxis_colorbar_title="Avg win",
        )
        st.plotly_chart(fig, width="stretch")

    selected_country = st.selectbox("Country detail", sorted(country_view["country_name"].unique()))
    detail = country_view[country_view["country_name"] == selected_country].copy()
    _render_country_detail(detail, teams)


def _render_country_detail(detail: pd.DataFrame, teams: pd.DataFrame) -> None:
    team_name = detail["country_name"].iloc[0]
    if not teams.empty and "team" in teams.columns:
        team_row = teams[teams["team"] == team_name]
        if not team_row.empty:
            row = team_row.iloc[0]
            st.markdown(
                f"""
                <div class="team-strip" style="border-color:{row.get('primary_color', '#007a3d')}">
                  <strong>{team_name}</strong>
                  <span>Group {row.get('group', '')} - {row.get('confederation', '')}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=detail["date"], y=detail["p_win"], mode="lines+markers", name="Win"))
    fig.add_trace(go.Scatter(x=detail["date"], y=detail["p_draw"], mode="lines+markers", name="Draw"))
    fig.add_trace(go.Scatter(x=detail["date"], y=detail["p_loss"], mode="lines+markers", name="Loss"))
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

    columns = ["date", "opponent", "p_win", "p_draw", "p_loss", "expected_points", "stadium", "city"]
    st.dataframe(
        _format_percent_columns(detail[[column for column in columns if column in detail]], ["p_win", "p_draw", "p_loss"]),
        width="stretch",
        hide_index=True,
    )


def _render_players(players: pd.DataFrame, lineups: pd.DataFrame) -> None:
    left, right = st.columns(2)
    with left:
        st.subheader("Player Pool")
        if players.empty:
            st.info("No player data loaded yet. Fill data/raw/players_2026.csv with verified squad/player rows.")
        else:
            team = st.selectbox("Player team", sorted(players["team"].dropna().unique()))
            st.dataframe(players[players["team"] == team], width="stretch", hide_index=True)
    with right:
        st.subheader("Announced Lineups")
        if lineups.empty:
            st.info("No lineup data loaded yet. Fill data/raw/lineups_2026.csv when official lineups are announced.")
        else:
            st.dataframe(lineups, width="stretch", hide_index=True)


def _render_bracket(knockout: pd.DataFrame) -> None:
    st.subheader("Knockout Schedule")
    if knockout.empty:
        st.info("No knockout schedule loaded.")
        return
    st.dataframe(knockout, width="stretch", hide_index=True)


def _render_metrics(metrics: dict[str, object]) -> None:
    if not metrics:
        st.warning("No metrics file found yet. Regenerate predictions to train the model.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Log loss", f"{metrics.get('log_loss', 0):.3f}")
    col2.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
    col3.metric("Brier score", f"{metrics.get('multiclass_brier_score', 0):.3f}")

    calibration = pd.DataFrame(metrics.get("calibration", []))
    if not calibration.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=calibration["mean_confidence"], y=calibration["empirical_accuracy"], name="Observed"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect"))
        fig.update_xaxes(title="Mean confidence", tickformat=".0%", range=[0, 1])
        fig.update_yaxes(title="Empirical accuracy", tickformat=".0%", range=[0, 1])
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=25, b=10))
        st.plotly_chart(fig, width="stretch")

    with st.expander("Raw metrics JSON"):
        st.json(metrics)


def _render_data_tables(
    predictions: pd.DataFrame,
    country_view: pd.DataFrame,
    players: pd.DataFrame,
    lineups: pd.DataFrame,
    context: pd.DataFrame,
) -> None:
    st.subheader("Prediction CSV")
    st.code(str(config.PREDICTIONS_PATH), language="text")
    st.dataframe(_display_predictions(predictions), width="stretch", hide_index=True)

    st.subheader("Country-level rows")
    st.dataframe(_format_percent_columns(country_view, ["p_win", "p_draw", "p_loss", "p_not_lose"]), width="stretch", hide_index=True)

    st.subheader("Live data inputs")
    col1, col2, col3 = st.columns(3)
    col1.metric("Player rows", len(players))
    col2.metric("Lineup rows", len(lineups))
    col3.metric("Condition rows", len(context))


def _country_summary(country_view: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["group"] if "group" in country_view.columns else []
    summary = (
        country_view.groupby(["country_name"] + group_columns, as_index=False)
        .agg(
            matches=("match_id", "count"),
            expected_points=("expected_points", "sum"),
            avg_win_probability=("p_win", "mean"),
            avg_not_lose_probability=("p_not_lose", "mean"),
            best_single_match_win_probability=("p_win", "max"),
        )
        .sort_values(["expected_points", "avg_win_probability"], ascending=False)
    )
    return summary


def _projected_group_tables(country_view: pd.DataFrame) -> pd.DataFrame:
    if "group" not in country_view.columns:
        return pd.DataFrame()
    summary = _country_summary(country_view)
    summary["projected_group_rank"] = summary.groupby("group")["expected_points"].rank(method="first", ascending=False).astype(int)
    return summary.sort_values(["group", "projected_group_rank"])


def _display_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    display = predictions.copy()
    display["date"] = pd.to_datetime(display["date"]).dt.date.astype(str)
    return _format_percent_columns(display, PROBABILITY_COLUMNS + ["confidence"])


def _format_percent_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    display = frame.copy()
    for column in columns:
        if column in display.columns:
            display[column] = display[column].map(lambda value: f"{value:.1%}" if pd.notna(value) else "")
    if "expected_points" in display.columns:
        display["expected_points"] = display["expected_points"].map(lambda value: f"{value:.2f}" if pd.notna(value) else "")
    return display


def _favorite_name(match: pd.Series) -> str:
    if match["predicted_result"] == "team_a_win":
        return str(match["team_a"])
    if match["predicted_result"] == "team_b_win":
        return str(match["team_b"])
    return "Draw"


def _match_meta(match: pd.Series) -> str:
    parts = [f"Match {int(match['match_id'])}", str(match["date"].date())]
    for column in ["group", "stadium", "city", "country", "kickoff_local"]:
        if column in match and pd.notna(match[column]) and str(match[column]).strip():
            label = "kickoff" if column == "kickoff_local" else column
            parts.append(f"{label}: {match[column]}")
    return " | ".join(parts)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --wc-green: #007a3d;
          --wc-red: #c8102e;
          --wc-blue: #0057b8;
          --wc-yellow: #f7c600;
          --wc-ink: #101820;
          --wc-paper: #fbfbf7;
        }
        .stApp {
          background:
            linear-gradient(135deg, rgba(0,122,61,.08), transparent 28%),
            linear-gradient(315deg, rgba(0,87,184,.09), transparent 32%),
            var(--wc-paper);
        }
        .block-container {
          padding-top: 1.6rem;
          padding-bottom: 2rem;
          max-width: 1480px;
        }
        .hero-band {
          position: relative;
          overflow: hidden;
          display: flex;
          align-items: center;
          justify-content: space-between;
          min-height: 150px;
          border-radius: 8px;
          padding: 28px 32px;
          margin-bottom: 18px;
          color: white;
          background:
            linear-gradient(90deg, rgba(16,24,32,.94), rgba(16,24,32,.72)),
            repeating-linear-gradient(120deg, var(--wc-green) 0 34px, var(--wc-red) 34px 68px, var(--wc-blue) 68px 102px, var(--wc-yellow) 102px 136px);
          box-shadow: 0 18px 50px rgba(16,24,32,.20);
        }
        .hero-band:after {
          content: "";
          position: absolute;
          inset: auto -20% 0 -20%;
          height: 5px;
          background: repeating-linear-gradient(90deg, var(--wc-green) 0 70px, var(--wc-red) 70px 140px, var(--wc-yellow) 140px 210px, var(--wc-blue) 210px 280px);
          animation: slidebar 8s linear infinite;
        }
        @keyframes slidebar {
          from { transform: translateX(0); }
          to { transform: translateX(280px); }
        }
        .hero-band h1 {
          margin: 0;
          font-size: 3rem;
          line-height: 1;
          letter-spacing: 0;
        }
        .eyebrow {
          margin: 0 0 8px 0;
          font-weight: 700;
          text-transform: uppercase;
          color: #ffe97a;
        }
        .live-pill {
          border: 1px solid rgba(255,255,255,.48);
          border-radius: 999px;
          padding: 10px 16px;
          background: rgba(255,255,255,.12);
          animation: pulse 2.6s ease-in-out infinite;
        }
        @keyframes pulse {
          0%, 100% { box-shadow: 0 0 0 rgba(247,198,0,0); }
          50% { box-shadow: 0 0 24px rgba(247,198,0,.34); }
        }
        div[data-testid="stMetric"] {
          background: rgba(255,255,255,.84);
          border: 1px solid rgba(16,24,32,.12);
          border-radius: 8px;
          padding: 14px 16px;
          box-shadow: 0 10px 26px rgba(16,24,32,.08);
        }
        .match-card {
          border: 1px solid rgba(16,24,32,.10);
          border-radius: 8px;
          padding: 18px;
          background: rgba(255,255,255,.86);
          box-shadow: 0 14px 34px rgba(16,24,32,.10);
        }
        .team-strip {
          display: flex;
          justify-content: space-between;
          align-items: center;
          border-left: 8px solid var(--wc-green);
          border-radius: 8px;
          padding: 12px 16px;
          margin: 12px 0;
          background: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    run_dashboard()
