from __future__ import annotations

import sys
from pathlib import Path

import json
from datetime import datetime

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from streamlit_option_menu import option_menu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.auth_db import init_db, register_user, login_user as auth_login

from utils.predictor import (
    predict_segment,
    get_segment_name,
    get_segment_advice,
    get_dashboard_metrics,
)

APP_TITLE = "🎯 SegmentPro AI"
APP_SUBTITLE = "Intelligent Customer Segmentation System"

SEGMENT_COLORS = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6"]
SEGMENT_EMOJIS = ["👑", "⚠️", "📉", "📦", "🌟"]


def initialize_state():
    init_db()
    defaults = {
        "logged_in": False,
        "user": None,
        "page": "landing",
        "history": [],
        "theme_mode": "light",
        "selected_nav": "predict",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def apply_premium_theme():
    theme = st.session_state.theme_mode
    if theme == "dark":
        bg = "#0f0f1e"; bg2 = "#1a1a2e"; card = "rgba(26,26,46,0.95)"
        tp = "#ffffff"; ts = "#a0a0c0"; ac = "#8b5cf6"; ac2 = "#f97316"
        su = "#10b981"; wa = "#f59e0b"; er = "#ef4444"; bo = "rgba(139,92,246,0.2)"
    else:
        bg = "#f8fafc"; bg2 = "#ffffff"; card = "rgba(255,255,255,0.95)"
        tp = "#0f172a"; ts = "#475569"; ac = "#8b5cf6"; ac2 = "#f97316"
        su = "#10b981"; wa = "#f59e0b"; er = "#ef4444"; bo = "rgba(139,92,246,0.1)"

    st.markdown(f"""
    <style>
    .stApp {{ background: {bg}; color: {tp}; }}
    .glass-card {{ background: {card}; backdrop-filter: blur(10px); border: 1px solid {bo}; border-radius: 20px; padding: 1.5rem; margin-bottom: 1.5rem; transition: all 0.3s ease; }}
    .glass-card:hover {{ transform: translateY(-5px); box-shadow: 0 10px 30px rgba(139,92,246,0.15); border-color: {ac}; }}
    .hero-section {{ background: linear-gradient(135deg, {ac}20 0%, {ac2}20 100%); border: 1px solid {bo}; border-radius: 25px; padding: 2rem; margin-bottom: 2rem; position: relative; overflow: hidden; }}
    .hero-section::before {{ content: ''; position: absolute; top: -50%; left: -50%; width: 200%; height: 200%; background: radial-gradient(circle, {ac}10 0%, transparent 70%); animation: rotate 20s linear infinite; }}
    @keyframes rotate {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
    .hero-title {{ font-size: 3rem; font-weight: 800; background: linear-gradient(135deg, {ac} 0%, {ac2} 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem; position: relative; z-index: 1; }}
    .hero-subtitle {{ font-size: 1.1rem; color: {ts}; position: relative; z-index: 1; }}
    .metric-card {{ background: {card}; border: 1px solid {bo}; border-radius: 15px; padding: 1.25rem; text-align: center; transition: all 0.3s ease; }}
    .metric-card:hover {{ transform: scale(1.05); border-color: {ac}; box-shadow: 0 5px 20px rgba(139,92,246,0.2); }}
    .metric-value {{ font-size: 2rem; font-weight: 700; background: linear-gradient(135deg, {ac} 0%, {ac2} 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
    .metric-label {{ font-size: 0.85rem; color: {ts}; margin-top: 0.5rem; }}
    .section-title {{ font-size: 1.5rem; font-weight: 700; margin-bottom: 1rem; background: linear-gradient(135deg, {ac} 0%, {ac2} 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
    .result-card {{ background: linear-gradient(135deg, {ac}15 0%, {ac2}15 100%); border: 1px solid {ac}40; border-radius: 20px; padding: 2rem; text-align: center; animation: slideIn 0.5s ease-out; }}
    @keyframes slideIn {{ from {{ opacity: 0; transform: translateY(20px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    .fade-in-up {{ animation: fadeInUp 0.6s ease-out; }}
    @keyframes fadeInUp {{ from {{ opacity: 0; transform: translateY(20px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
    ::-webkit-scrollbar-track {{ background: {bg2}; border-radius: 10px; }}
    ::-webkit-scrollbar-thumb {{ background: {ac}; border-radius: 10px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: {ac2}; }}
    .auth-container {{ max-width: 420px; margin: 4rem auto; padding: 2rem; background: {card}; backdrop-filter: blur(20px); border: 1px solid {bo}; border-radius: 24px; box-shadow: 0 25px 50px -12px rgba(0,0,0,0.5); }}
    .auth-title {{ font-size: 2rem; font-weight: 800; text-align: center; background: linear-gradient(135deg, {ac} 0%, {ac2} 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem; }}
    .auth-subtitle {{ text-align: center; color: {ts}; margin-bottom: 2rem; }}
    .auth-divider {{ border: none; height: 1px; background: linear-gradient(90deg, transparent, {ac}, transparent); margin: 2rem 0; }}
    .landing-section {{ text-align: center; padding: 3rem 1rem; }}
    .landing-title {{ font-size: 3.5rem; font-weight: 900; background: linear-gradient(135deg, {ac} 0%, {ac2} 50%, {su} 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 1rem; }}
    .landing-subtitle {{ font-size: 1.3rem; color: {ts}; max-width: 600px; margin: 0 auto 2.5rem; }}
    .landing-card {{ background: {card}; border: 1px solid {bo}; border-radius: 20px; padding: 2rem; transition: all 0.3s; height: 100%; }}
    .landing-card:hover {{ transform: translateY(-8px); border-color: {ac}; box-shadow: 0 20px 40px rgba(139,92,246,0.15); }}
    .home-header {{ display: flex; justify-content: space-between; align-items: center; padding: 0.5rem 0; margin-bottom: 2rem; border-bottom: 1px solid {bo}; }}
    .home-welcome {{ font-size: 2.2rem; font-weight: 800; }}
    .home-welcome span {{ background: linear-gradient(135deg, {ac} 0%, {ac2} 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
    </style>
    """, unsafe_allow_html=True)


def render_logout_sidebar():
    with st.sidebar:
        user = st.session_state.user
        st.markdown(f'<div style="text-align:center;padding:0.75rem;background:rgba(139,92,246,0.1);border:1px solid rgba(139,92,246,0.2);border-radius:12px;margin-bottom:1rem"><span style="font-size:1.1rem;">👤 {user["username"]}</span></div>', unsafe_allow_html=True)
        if st.button("🚪 Logout", use_container_width=True):
            for k in ["logged_in", "user", "page", "history"]:
                if k in st.session_state:
                    del st.session_state[k]
            st.rerun()


def render_sidebar():
    with st.sidebar:
        st.markdown("### 🎯 SegmentPro AI")
        st.markdown("---")
        selected = option_menu(
            menu_title=None,
            options=["🏠 Home", "🎯 Predict", "📊 Clusters", "📜 History", "ℹ️ About"],
            icons=["house", "cursor", "graph-up", "clock-history", "info-circle"],
            menu_icon="cast", default_index=0,
            styles={
                "container": {"padding": "0!important", "background": "transparent"},
                "icon": {"color": "#8b5cf6", "font-size": "1.2rem"},
                "nav-link": {"font-size": "1rem", "text-align": "left", "margin": "0.5rem 0", "border-radius": "10px", "transition": "all 0.3s ease"},
                "nav-link-hover": {"background": "rgba(139,92,246,0.1)", "transform": "translateX(5px)"},
                "nav-link-selected": {"background": "linear-gradient(135deg, #8b5cf6 0%, #f97316 100%)"},
            },
        )
        st.markdown("---")
        theme_mode = st.toggle("🌙 Dark Mode", value=st.session_state.theme_mode == "dark")
        st.session_state.theme_mode = "dark" if theme_mode else "light"
        st.markdown("---")
        render_logout_sidebar()
        st.markdown("### 📈 Quick Stats")
        metrics = get_dashboard_metrics()
        st.metric("Clusters Found", metrics.get("n_clusters", 0))
        st.metric("Total Customers", f"{metrics.get('total_customers', 0):,}")
        st.metric("Silhouette Score", f"{metrics.get('silhouette_score', 0):.3f}")
        st.metric("Predictions Made", len(st.session_state.history))
        return selected


def render_hero():
    st.markdown(
        f"""
        <div class="hero-section fade-in-up">
            <h1 class="hero-title">🎯 SegmentPro AI</h1>
            <p class="hero-subtitle">Intelligent Customer Segmentation System</p>
        </div>
        """, unsafe_allow_html=True,
    )


def render_dashboard():
    metrics = get_dashboard_metrics()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">K-Means</div><div class="metric-label">🤖 Algorithm</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{metrics.get("n_clusters", 0)}</div><div class="metric-label">📊 Segments</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{metrics.get("total_customers", 0):,}</div><div class="metric-label">👥 Customers</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{metrics.get("silhouette_score", 0):.3f}</div><div class="metric-label">📈 Silhouette</div></div>', unsafe_allow_html=True)

    profiles = metrics.get("segment_profiles", {})
    if profiles:
        st.markdown("### 📋 Segment Profiles")
        cols = st.columns(len(profiles))
        for i, (seg, p) in enumerate(profiles.items()):
            with cols[i]:
                emoji = SEGMENT_EMOJIS[i] if i < len(SEGMENT_EMOJIS) else "🎯"
                st.markdown(
                    f"""
                    <div style="background: {SEGMENT_COLORS[i % len(SEGMENT_COLORS)]}15; border: 1px solid {SEGMENT_COLORS[i % len(SEGMENT_COLORS)]}40; border-radius: 15px; padding: 1rem; text-align: center;">
                        <div style="font-size: 2rem;">{emoji}</div>
                        <div style="font-weight: 700; font-size: 0.9rem;">{get_segment_name(i)}</div>
                        <div style="font-size: 1.3rem; font-weight: 700; color: {SEGMENT_COLORS[i % len(SEGMENT_COLORS)]};">{p['size']:,}</div>
                        <div style="font-size: 0.75rem; color: {st.session_state.theme_mode == 'dark' and '#a0a0c0' or '#475569'};">customers</div>
                        <hr style="margin: 0.5rem 0;">
                        <div style="font-size: 0.75rem;">💰 ${p['monetary_mean']:,.0f}</div>
                        <div style="font-size: 0.75rem;">📅 {p['recency_mean']:.0f} days</div>
                        <div style="font-size: 0.75rem;">🛒 {p['frequency_mean']:.1f} orders</div>
                    </div>
                    """, unsafe_allow_html=True,
                )


def render_form():
    st.markdown('<div class="section-title">👤 Customer Profile</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        recency = st.number_input("📅 Recency (days since last purchase)", min_value=0, max_value=730, value=30)
        frequency = st.number_input("🛒 Frequency (total orders)", min_value=1, max_value=500, value=5)
        monetary = st.number_input("💰 Monetary (total spend $)", min_value=1.0, max_value=500000.0, value=1000.0)
    with col2:
        avg_order_value = st.number_input("📊 Avg Order Value ($)", min_value=1.0, max_value=50000.0, value=200.0)
        total_quantity = st.number_input("📦 Total Quantity", min_value=1, max_value=100000, value=50)
        unique_products = st.number_input("🏷️ Unique Products Bought", min_value=1, max_value=10000, value=15)

    st.markdown('</div>', unsafe_allow_html=True)

    return {
        "recency": recency,
        "frequency": frequency,
        "monetary": monetary,
        "avg_order_value": avg_order_value,
        "total_quantity": total_quantity,
        "unique_products": unique_products,
    }


def render_prediction(data):
    if st.button("🎯 Predict Segment", use_container_width=True, type="primary"):
        with st.spinner("Analyzing customer profile..."):
            result = predict_segment(
                recency=data["recency"],
                frequency=data["frequency"],
                monetary=data["monetary"],
                avg_order_value=data["avg_order_value"],
                total_quantity=data["total_quantity"],
                unique_products=data["unique_products"],
            )

            segment = result["segment"]
            seg_name = get_segment_name(segment)
            seg_color = SEGMENT_COLORS[segment % len(SEGMENT_COLORS)]
            seg_emoji = SEGMENT_EMOJIS[segment % len(SEGMENT_EMOJIS)]
            advice = get_segment_advice(segment)

            st.session_state.history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "segment": seg_name,
                "segment_id": segment,
                "recency": data["recency"],
                "frequency": data["frequency"],
                "monetary": data["monetary"],
            })

            # st.markdown('<div class="result-card fade-in-up">', unsafe_allow_html=True)
            st.markdown(f"<div style='font-size: 4rem;'>{seg_emoji}</div>", unsafe_allow_html=True)
            st.markdown(f"### Segment {segment}: {seg_name}")
            st.markdown(f'<div style="background: {seg_color}20; border: 1px solid {seg_color}; border-radius: 10px; padding: 1rem; margin: 1rem 0; color: {seg_color}; font-weight: 600;">{advice}</div>', unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Recency", f"{data['recency']} days")
            with col2:
                st.metric("Frequency", f"{data['frequency']} orders")
            with col3:
                st.metric("Monetary", f"${data['monetary']:,.0f}")

            st.markdown("### 📊 Feature Comparison")
            profiles = get_dashboard_metrics().get("segment_profiles", {})
            if profiles:
                compare_data = []
                for i, (seg, p) in enumerate(profiles.items()):
                    compare_data.append({
                        "Segment": f"{i}: {get_segment_name(i)}",
                        "Recency": f'{p["recency_mean"]:.0f}d',
                        "Frequency": f'{p["frequency_mean"]:.1f}',
                        "Monetary": f'${p["monetary_mean"]:,.0f}',
                    })
                compare_data.append({
                    "Segment": f"→ You: {seg_name}",
                    "Recency": f'{data["recency"]}d',
                    "Frequency": f'{data["frequency"]}',
                    "Monetary": f'${data["monetary"]:,.0f}',
                })
                st.table(pd.DataFrame(compare_data))

            st.markdown('</div>', unsafe_allow_html=True)


def render_clusters():
    st.markdown('<div class="section-title">📊 Cluster Visualization</div>', unsafe_allow_html=True)

    pca_path = Path("models/pca_segments.csv")
    if pca_path.exists():
        pca_df = pd.read_csv(pca_path)
        fig = px.scatter(
            pca_df, x="PC1", y="PC2", color="Segment",
            color_discrete_sequence=SEGMENT_COLORS,
            hover_data={"CustomerID": True, "Segment": True},
            title="Customer Segments (PCA Projection)",
            labels={"PC1": "PC1", "PC2": "PC2", "Segment": "Segment"},
        )
        fig.update_traces(marker=dict(size=5, opacity=0.7))
        fig.update_layout(
            height=550, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 📈 Segment Statistics")
        seg_stats = pca_df.groupby("Segment").agg(
            Count=("CustomerID", "count"),
        ).reset_index()
        seg_stats["Segment Name"] = seg_stats["Segment"].apply(get_segment_name)
        seg_stats["%"] = (seg_stats["Count"] / seg_stats["Count"].sum() * 100).round(1).astype(str) + "%"

        fig_pie = px.pie(
            seg_stats, values="Count", names="Segment Name",
            title="Segment Distribution",
            color_discrete_sequence=SEGMENT_COLORS,
        )
        fig_pie.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_pie, use_container_width=True)

        st.dataframe(seg_stats[["Segment", "Segment Name", "Count", "%"]], use_container_width=True, hide_index=True)
    else:
        st.info("Run training first to generate cluster visualization data.")
    st.markdown('</div>', unsafe_allow_html=True)


def render_history():
    st.markdown('<div class="section-title">📜 Prediction History</div>', unsafe_allow_html=True)

    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True, hide_index=True, column_config={
            "timestamp": "⏰ Time",
            "segment": "🎯 Segment",
            "recency": st.column_config.NumberColumn("📅 Recency", format="%d days"),
            "frequency": st.column_config.NumberColumn("🛒 Orders", format="%d"),
            "monetary": st.column_config.NumberColumn("💰 Spend", format="$%.0f"),
        })

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Predictions", len(df))
        with col2:
            seg_counts = df['segment'].value_counts()
            top_seg = seg_counts.index[0] if len(seg_counts) > 0 else "N/A"
            st.metric("Most Common", top_seg)
        with col3:
            st.metric("Active Customers", df['segment_id'].nunique())

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download CSV", data=csv, file_name="segment_predictions.csv", mime="text/csv", use_container_width=True)
    else:
        st.info("No predictions made yet. Start by profiling a customer!")
    st.markdown('</div>', unsafe_allow_html=True)


def render_about():
    st.markdown('<div class="section-title">ℹ️ About SegmentPro AI</div>', unsafe_allow_html=True)
    st.markdown("""
    ### 🤖 Intelligent Customer Segmentation System

    SegmentPro AI uses **K-Means clustering** with **RFM (Recency, Frequency, Monetary)** analysis to automatically group customers into meaningful segments.

    #### 🔍 How It Works
    1. **Clean transaction data** — removes returns, nulls, and invalid entries
    2. **Build RFM features** — Recency, Frequency, Monetary, Avg Order Value, Total Quantity, Unique Products
    3. **Scale & reduce** — StandardScaler + PCA for dimensionality reduction
    4. **Cluster** — K-Means finds natural customer segments
    5. **Predict** — New customer profiles are assigned to the closest segment

    #### 📊 Features Used
    - Recency (days since last purchase)
    - Frequency (total orders)
    - Monetary (total spend)
    - Avg Order Value
    - Total Quantity Purchased
    - Unique Products Bought

    #### 🎯 Typical Segments
    | Segment | Description |
    |---------|-------------|
    | 👑 High-Value Loyal | Recently purchased, high frequency, high spend |
    | ⚠️ At Risk | Was valuable but hasn't purchased recently |
    | 📉 Low Engagement | Low frequency and low spend |
    | 📦 Bulk Buyers | High quantity, moderate frequency |
    | 🌟 New/Recent | Recent customers with growing engagement |

    #### 📊 Model Performance
    - **Algorithm:** K-Means with PCA
    - **Metric:** Silhouette Score (higher = better separated clusters)
    - **Data Source:** UCI Online Retail Dataset (541K transactions, 4,372 customers)

    ---
    **Developed with** ❤️ **using Streamlit & Scikit-learn**
    """)
    st.markdown('</div>', unsafe_allow_html=True)


def render_landing():
    ts_color = "#a0a0c0" if st.session_state.theme_mode == "dark" else "#475569"
    st.markdown('<div class="landing-section">', unsafe_allow_html=True)
    st.markdown('<div class="landing-title">🎯 SegmentPro AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="landing-subtitle">Intelligent Customer Segmentation powered by RFM Analysis and K-Means Clustering. Uncover hidden patterns in your customer base.</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="landing-card"><div style="font-size:3rem;">📊</div><h3>RFM Analysis</h3><p style="color:' + ts_color + ';">Recency, Frequency & Monetary value analysis to understand customer behavior.</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="landing-card"><div style="font-size:3rem;">🎯</div><h3>K-Means Clustering</h3><p style="color:' + ts_color + ';">Automatic customer segmentation using unsupervised machine learning.</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="landing-card"><div style="font-size:3rem;">📈</div><h3>Visual Analytics</h3><p style="color:' + ts_color + ';">Interactive dashboards and PCA projections for deep insights.</p></div>', unsafe_allow_html=True)
    st.markdown('<hr class="auth-divider">', unsafe_allow_html=True)
    col_a, col_b, _ = st.columns([1, 1, 2])
    with col_a:
        if st.button("🔐 Login", use_container_width=True, type="primary"):
            st.session_state.page = "login"
            st.rerun()
    with col_b:
        if st.button("📝 Register", use_container_width=True):
            st.session_state.page = "register"
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def render_login():
    st.markdown(f'<div class="auth-container">', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center;font-size:3rem;">🎯</div>', unsafe_allow_html=True)
    st.markdown('<div class="auth-title">Welcome Back</div>', unsafe_allow_html=True)
    st.markdown('<div class="auth-subtitle">Sign in to SegmentPro AI</div>', unsafe_allow_html=True)
    with st.form("login_form"):
        username = st.text_input("Username", placeholder="Enter your username")
        password = st.text_input("Password", type="password", placeholder="Enter your password")
        submitted = st.form_submit_button("🔐 Login", use_container_width=True, type="primary")
        if submitted:
            if not username or not password:
                st.error("Please fill in all fields.")
            else:
                ok, result = auth_login(username, password)
                if ok:
                    st.session_state.logged_in = True
                    st.session_state.user = result
                    st.session_state.page = "home"
                    st.rerun()
                else:
                    st.error(result)
    st.markdown('<hr class="auth-divider">', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;">Don\'t have an account?</p>', unsafe_allow_html=True)
    if st.button("📝 Register Instead", use_container_width=True):
        st.session_state.page = "register"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def render_register():
    st.markdown(f'<div class="auth-container">', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center;font-size:3rem;">🎯</div>', unsafe_allow_html=True)
    st.markdown('<div class="auth-title">Create Account</div>', unsafe_allow_html=True)
    st.markdown('<div class="auth-subtitle">Join SegmentPro AI today</div>', unsafe_allow_html=True)
    with st.form("register_form"):
        username = st.text_input("Username", placeholder="Choose a username")
        email = st.text_input("Email", placeholder="your@email.com")
        password = st.text_input("Password", type="password", placeholder="Create a password")
        confirm = st.text_input("Confirm Password", type="password", placeholder="Confirm your password")
        submitted = st.form_submit_button("📝 Create Account", use_container_width=True, type="primary")
        if submitted:
            if not username or not email or not password or not confirm:
                st.error("Please fill in all fields.")
            elif password != confirm:
                st.error("Passwords do not match.")
            elif len(password) < 6:
                st.error("Password must be at least 6 characters.")
            else:
                ok, msg = register_user(username, email, password)
                if ok:
                    st.success(msg)
                    st.session_state.page = "login"
                    st.rerun()
                else:
                    st.error(msg)
    st.markdown('<hr class="auth-divider">', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;">Already have an account?</p>', unsafe_allow_html=True)
    if st.button("🔐 Login Instead", use_container_width=True):
        st.session_state.page = "login"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def render_home():
    user = st.session_state.user
    st.markdown(f'<div class="home-header"><div class="home-welcome">👋 Welcome, <span>{user["username"]}</span></div></div>', unsafe_allow_html=True)
    metrics = get_dashboard_metrics()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{metrics.get("algorithm", "K-Means")}</div><div class="metric-label">🤖 Algorithm</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{metrics.get("n_clusters", 5)}</div><div class="metric-label">📊 Segments</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{metrics.get("silhouette_score", 0):.3f}</div><div class="metric-label">📈 Silhouette</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(st.session_state.history)}</div><div class="metric-label">📜 Analyses</div></div>', unsafe_allow_html=True)
    st.markdown('<hr class="auth-divider">', unsafe_allow_html=True)
    st.markdown("### ⚡ Quick Actions")
    col_a, col_b, _ = st.columns([1, 1, 3])
    with col_a:
        if st.button("🎯 Go to Predict", use_container_width=True, type="primary"):
            st.session_state.selected_nav = "predict"
            st.rerun()
    with col_b:
        if st.button("📊 Go to Clusters", use_container_width=True):
            st.session_state.selected_nav = "clusters"
            st.rerun()
    st.markdown('<hr class="auth-divider">', unsafe_allow_html=True)
    st.markdown(f'<p style="text-align:center;color:{ts_color};">💡 SegmentPro AI — Intelligent Customer Segmentation System</p>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🎯", layout="wide", initial_sidebar_state="expanded")
    initialize_state()
    apply_premium_theme()

    if not st.session_state.logged_in:
        page = st.session_state.get("page", "landing")
        if page == "landing":
            render_landing()
        elif page == "login":
            render_login()
        elif page == "register":
            render_register()
        return

    selected_page = render_sidebar()
    if selected_page == "🏠 Home":
        render_home()
        return
    if selected_page != "ℹ️ About":
        render_hero()
    if selected_page == "🎯 Predict":
        render_dashboard()
        st.divider()
        customer_data = render_form()
        render_prediction(customer_data)
    elif selected_page == "📊 Clusters":
        render_clusters()
    elif selected_page == "📜 History":
        render_history()
    elif selected_page == "ℹ️ About":
        render_about()


if __name__ == "__main__":
    main()
