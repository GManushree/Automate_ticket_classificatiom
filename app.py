
import streamlit as st
import json
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import TicketPipeline
from data.generate_dataset import generate_dataset, TICKETS

# ─── Page Config ─────────────────────────────────────────
st.set_page_config(
    page_title="TechNova AI Support Intelligence",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────
st.markdown("""
<style>
    /* Main theme */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
    }

    /* Card styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(102, 126, 234, 0.5);
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-card .label {
        font-size: 0.85rem;
        color: rgba(255,255,255,0.6);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.25rem;
    }

    /* Priority badges */
    .priority-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
    }
    .priority-critical { background: #ff4444; color: white; }
    .priority-high { background: #ff8c00; color: white; }
    .priority-medium { background: #ffd700; color: #333; }
    .priority-low { background: #32cd32; color: white; }

    /* Response box */
    .response-box {
        background: linear-gradient(135deg, rgba(102,126,234,0.1), rgba(118,75,162,0.1));
        border: 1px solid rgba(102,126,234,0.3);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        line-height: 1.7;
    }
    .response-box h4 {
        color: #667eea;
        margin-bottom: 0.75rem;
    }

    /* Analysis section */
    .analysis-section {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
    }

    /* Emotion chip */
    .emotion-chip {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 16px;
        font-size: 0.85rem;
        margin: 0.2rem;
        border: 1px solid rgba(255,255,255,0.2);
    }

    /* Info banner */
    .info-banner {
        background: rgba(102, 126, 234, 0.15);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 10px;
        padding: 1rem 1.5rem;
        margin: 1rem 0;
    }

    /* SLA badge */
    .sla-badge {
        background: rgba(255,255,255,0.1);
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        text-align: center;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a3e 0%, #0f0c29 100%);
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Initialize Pipeline ─────────────────────────────────
@st.cache_resource
def load_pipeline():
    """Load and cache the ML pipeline."""
    pipeline = TicketPipeline()
    return pipeline


@st.cache_data
def load_dataset():
    """Load or generate the ticket dataset."""
    dataset_path = os.path.join(os.path.dirname(__file__), "data", "customer_tickets.json")
    if not os.path.exists(dataset_path):
        generate_dataset(dataset_path)
    with open(dataset_path, "r") as f:
        return json.load(f)


@st.cache_data
def load_rulebook():
    """Load the rulebook."""
    rulebook_path = os.path.join(os.path.dirname(__file__), "rulebook.json")
    with open(rulebook_path, "r") as f:
        return json.load(f)


def get_priority_html(priority_label):
    """Generate HTML badge for priority level."""
    css_class = {
        "Critical": "priority-critical",
        "High": "priority-high",
        "Medium": "priority-medium",
        "Low": "priority-low",
    }.get(priority_label, "priority-medium")
    return f'<span class="priority-badge {css_class}">{priority_label}</span>'


def render_header():
    """Render the main header."""
    st.markdown("""
    <div class="main-header">
        <h1>🎫 TechNova AI Support Intelligence</h1>
        <p>Automated Ticket Classification • Sentiment Detection • Smart Response Generation</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render sidebar with navigation and info."""
    with st.sidebar:
        st.markdown("### 🧠 AI Models Active")
        st.markdown("""
        <div style="padding: 0.5rem 0;">
            <div style="margin: 0.5rem 0; padding: 0.5rem; background: rgba(255,255,255,0.05); border-radius: 8px;">
                <small style="color: #667eea;">Sentiment</small><br>
                <span style="font-size: 0.85rem;">RoBERTa (Twitter fine tuned)</span>
            </div>
            <div style="margin: 0.5rem 0; padding: 0.5rem; background: rgba(255,255,255,0.05); border-radius: 8px;">
                <small style="color: #667eea;">Emotion</small><br>
                <span style="font-size: 0.85rem;">DistilRoBERTa (Emotion)</span>
            </div>
            <div style="margin: 0.5rem 0; padding: 0.5rem; background: rgba(255,255,255,0.05); border-radius: 8px;">
                <small style="color: #667eea;">Response</small><br>
                <span style="font-size: 0.85rem;">Flan-T5 (Guided)</span>
            </div>
            <div style="margin: 0.5rem 0; padding: 0.5rem; background: rgba(255,255,255,0.05); border-radius: 8px;">
                <small style="color: #667eea;">Priority</small><br>
                <span style="font-size: 0.85rem;">Multi Signal Classifier</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### ⚙️ Configuration")

        st.slider("Sentiment Weight", 0.0, 1.0, 0.4, key="sentiment_weight")
        st.slider("Emotion Weight", 0.0, 1.0, 0.4, key="emotion_weight")
        st.slider("Keyword Weight", 0.0, 1.0, 0.2, key="keyword_weight")

        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        dataset = load_dataset()
        st.metric("Total Tickets in DB", len(dataset))
        rulebook = load_rulebook()
        st.metric("Policy Categories", len(rulebook.get("category_rules", {})))
        st.metric("Escalation Triggers", len(rulebook.get("escalation_triggers", [])))


def render_single_ticket_analysis(pipeline):
    """Render the single ticket analysis interface."""
    st.markdown("### 📝 Analyze Customer Ticket")

    col_input, col_meta = st.columns([3, 1])

    with col_input:
        customer_text = st.text_area(
            "Enter customer message:",
            height=150,
            placeholder="Type or paste a customer support message here...\n\nExample: I ordered a laptop 3 weeks ago and it arrived completely shattered. I want my money back!",
        )

    with col_meta:
        st.markdown("**Ticket Metadata** (Optional)")
        order_id = st.text_input("Order ID", placeholder="ORD-XXXXX")
        product = st.text_input("Product", placeholder="Product name")
        amount = st.number_input("Amount ($)", min_value=0.0, value=0.0, step=0.01)

    # Sample tickets for quick testing
    st.markdown("**Quick Test Samples:**")
    sample_cols = st.columns(4)
    samples = [
        ("😡 Angry Refund", "I ordered a laptop 3 weeks ago and it arrived completely shattered. The screen is cracked and the keyboard is broken. I paid $1200 for this garbage! I want my money back RIGHT NOW."),
        ("😢 Shipping Delay", "My order has been stuck at the distribution center for 12 days. The tracking has not updated. I need this for an important presentation next week."),
        ("😐 Account Issue", "Hello, I forgot my password and the reset email is not coming through. I have checked my spam folder too. Can you help me regain access?"),
        ("😊 Positive Feedback", "Just wanted to say your customer support team was amazing! Sarah helped me resolve my issue in minutes. Keep up the great work!"),
    ]

    for i, (label, text) in enumerate(samples):
        with sample_cols[i]:
            if st.button(label, use_container_width=True):
                st.session_state["sample_text"] = text

    if "sample_text" in st.session_state:
        customer_text = st.session_state.pop("sample_text")

    if st.button("🚀 Analyze Ticket", type="primary", use_container_width=True) and customer_text:
        ticket_info = {
            "order_id": order_id if order_id else "ORD-PENDING",
            "product": product if product else "General",
            "amount": amount,
        }

        with st.spinner("🔍 Analyzing ticket..."):
            result = pipeline.process_ticket(customer_text, ticket_info)

        render_analysis_results(result)


def render_analysis_results(result):
    """Render the complete analysis results."""
    sentiment = result["sentiment"]
    emotion = result["emotion"]
    priority = result["priority"]
    category = result["category"]
    response = result["response"]

    st.markdown("---")

    # ── Metrics Row ──
    m1, m2, m3, m4, m5 = st.columns(5)

    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">{sentiment['label']}</div>
            <div class="label">Sentiment</div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">{emotion['icon']} {emotion['primary_emotion'].title()}</div>
            <div class="label">Primary Emotion</div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">{get_priority_html(priority['label'])}</div>
            <div class="label">Priority Level</div>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">📂 {category['category'].replace('_', ' ').title()}</div>
            <div class="label">Category</div>
        </div>
        """, unsafe_allow_html=True)

    with m5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">⏱️ {result['processing_time_seconds']}s</div>
            <div class="label">Processing Time</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── AI Generated Response ──
    st.markdown(f"""
    <div class="response-box">
        <h4>🤖 AI Generated Response</h4>
        <p>{response['response']}</p>
    </div>
    """, unsafe_allow_html=True)

    if response.get("compensation_suggestion"):
        st.info(f"💰 **Compensation Recommendation:** {response['compensation_suggestion']}")

    # ── Detailed Analysis ──
    st.markdown("")
    detail_tabs = st.tabs(["📊 Sentiment Details", "🎭 Emotion Profile", "🎯 Priority Breakdown", "📋 Category Analysis", "⚠️ Escalation Check"])

    with detail_tabs[0]:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("**Sentiment Breakdown:**")
            breakdown = sentiment.get("breakdown", {})
            if breakdown:
                fig = go.Figure(data=[
                    go.Bar(
                        x=list(breakdown.keys()),
                        y=list(breakdown.values()),
                        marker_color=["#ff4444", "#ffd700", "#32cd32"],
                    )
                ])
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("**Scores:**")
            st.markdown(f"""
            | Metric | Value |
            |--------|-------|
            | Compound Score | `{sentiment['compound_score']}` |
            | Confidence | `{sentiment['confidence']}` |
            | Raw Label | `{sentiment['raw_label']}` |
            | Detailed Label | `{sentiment['label']}` |
            """)

    with detail_tabs[1]:
        col1, col2 = st.columns([1, 1])
        with col1:
            all_emotions = emotion.get("all_emotions", {})
            if all_emotions:
                fig = go.Figure(data=[go.Pie(
                    labels=[e.title() for e in all_emotions.keys()],
                    values=list(all_emotions.values()),
                    hole=0.4,
                    marker_colors=px.colors.qualitative.Set3,
                )])
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    margin=dict(l=20, r=20, t=20, b=20),
                    showlegend=True,
                )
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown(f"**Primary:** {emotion['icon']} {emotion['primary_emotion'].title()} ({emotion['confidence']:.1%})")
            if emotion.get("secondary_emotion"):
                st.markdown(f"**Secondary:** {emotion['secondary_emotion'].title()}")
            st.markdown(f"**Mixed Emotions:** {'Yes' if emotion.get('is_mixed_emotion') else 'No'}")
            st.markdown(f"**Urgency Score:** {emotion['urgency_score']}/5")

    with detail_tabs[2]:
        col1, col2 = st.columns([1, 1])
        with col1:
            breakdown = priority.get("score_breakdown", {})
            if breakdown:
                fig = go.Figure(data=[
                    go.Bar(
                        x=["Sentiment\nUrgency", "Emotion\nUrgency", "Keyword\nUrgency"],
                        y=[breakdown["sentiment_urgency"], breakdown["emotion_urgency"], breakdown["keyword_urgency"]],
                        marker_color=["#667eea", "#764ba2", "#ff6b6b"],
                    )
                ])
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    yaxis_range=[0, 1],
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown(f"**Combined Score:** `{priority['combined_score']}`")
            st.markdown(f"**SLA Target:** {priority['sla_hours']} hours")
            if priority.get("matched_keywords"):
                st.markdown(f"**Matched Keywords:** {', '.join(priority['matched_keywords'])}")

    with detail_tabs[3]:
        st.markdown(f"**Detected Category:** `{category['category']}`")
        st.markdown(f"**Confidence:** `{category['confidence']:.1%}`")
        if category.get("matched_keywords"):
            st.markdown(f"**Matched Keywords:** {', '.join(category['matched_keywords'])}")
        if category.get("all_scores"):
            scores = category["all_scores"]
            fig = go.Figure(data=[go.Bar(
                x=[k.replace("_", " ").title() for k in scores.keys()],
                y=list(scores.values()),
                marker_color="#667eea",
            )])
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=250,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    with detail_tabs[4]:
        esc = priority.get("escalation", {})
        if esc.get("needs_escalation"):
            st.error(f"⚠️ **ESCALATION REQUIRED** — Triggers found: {', '.join(esc['triggers_found'])}")
        else:
            st.success("✅ No escalation triggers detected.")


def render_batch_analysis(pipeline):
    """Render batch analysis from the dataset."""
    st.markdown("### 📦 Batch Ticket Analysis")

    dataset = load_dataset()
    st.markdown(f"Loaded **{len(dataset)} tickets** from database.")

    num_tickets = st.slider("Number of tickets to analyze:", 1, len(dataset), 5)

    if st.button("🚀 Run Batch Analysis", type="primary"):
        results = []
        progress_bar = st.progress(0)
        status_text = st.empty()

        for i, ticket in enumerate(dataset[:num_tickets]):
            status_text.text(f"Processing ticket {i+1}/{num_tickets}...")
            progress_bar.progress((i + 1) / num_tickets)

            ticket_info = {
                "order_id": ticket.get("order_id", ""),
                "product": ticket.get("product", ""),
                "amount": ticket.get("amount", 0),
            }

            result = pipeline.process_ticket(ticket["text"], ticket_info)
            result["ticket_id"] = ticket.get("ticket_id", f"TKT-{i}")
            result["customer_name"] = ticket.get("customer", {}).get("name", "Unknown")
            result["channel"] = ticket.get("channel", "email")
            results.append(result)

        progress_bar.empty()
        status_text.empty()

        st.success(f"✅ Processed {num_tickets} tickets!")

        # Summary metrics
        st.markdown("#### Summary")
        priorities = [r["priority"]["label"] for r in results]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Critical", priorities.count("Critical"))
        m2.metric("High", priorities.count("High"))
        m3.metric("Medium", priorities.count("Medium"))
        m4.metric("Low", priorities.count("Low"))

        # Priority distribution chart
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(
                names=priorities,
                color=priorities,
                color_discrete_map={"Critical": "#ff4444", "High": "#ff8c00", "Medium": "#ffd700", "Low": "#32cd32"},
                title="Priority Distribution",
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            emotions = [r["emotion"]["primary_emotion"].title() for r in results]
            fig = px.pie(names=emotions, title="Emotion Distribution")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=350)
            st.plotly_chart(fig, use_container_width=True)

        # Results table
        st.markdown("#### Detailed Results")
        table_data = []
        for r in results:
            table_data.append({
                "Ticket": r["ticket_id"],
                "Customer": r["customer_name"],
                "Category": r["category"]["category"].replace("_", " ").title(),
                "Sentiment": r["sentiment"]["label"],
                "Emotion": f"{r['emotion']['icon']} {r['emotion']['primary_emotion'].title()}",
                "Priority": r["priority"]["label"],
                "SLA (hrs)": r["priority"]["sla_hours"],
                "Score": r["priority"]["combined_score"],
            })

        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Expandable details
        st.markdown("#### Individual Responses")
        for r in results:
            with st.expander(f"🎫 {r['ticket_id']} — {r['priority']['label']} Priority | {r['emotion']['icon']} {r['emotion']['primary_emotion'].title()}"):
                st.markdown(f"**Customer Message:**\n> {r['input_text'][:300]}...")
                st.markdown("**AI Response:**")
                st.markdown(f"""<div class="response-box">{r['response']['response']}</div>""", unsafe_allow_html=True)


def render_rulebook_viewer():
    """Render the rulebook viewer."""
    st.markdown("### 📖 Policy Rulebook")
    rulebook = load_rulebook()

    tab1, tab2, tab3, tab4 = st.tabs(["📂 Categories", "🚨 Priority Rules", "🚫 Forbidden Phrases", "💰 Compensation Matrix"])

    with tab1:
        for cat_name, cat_data in rulebook.get("category_rules", {}).items():
            with st.expander(f"📂 {cat_name.replace('_', ' ').title()}"):
                st.markdown(f"**Keywords:** {', '.join(cat_data.get('keywords', []))}")
                policies = cat_data.get("policies", {})
                if policies:
                    st.markdown("**Policies:**")
                    for k, v in policies.items():
                        clean_key = k.replace("_", " ").title()
                        if isinstance(v, list):
                            v = ", ".join(str(x) for x in v)
                        st.markdown(f"  • {clean_key}: {v}")
                guidelines = cat_data.get("response_guidelines", [])
                if guidelines:
                    st.markdown("**Response Guidelines:**")
                    for g in guidelines:
                        st.markdown(f"  • {g}")

    with tab2:
        for priority_key, priority_data in rulebook.get("priority_rules", {}).items():
            color = priority_data.get("color", "#ccc")
            st.markdown(f"""
            <div style="background: {color}20; border-left: 4px solid {color}; padding: 1rem; margin: 0.5rem 0; border-radius: 8px;">
                <strong style="color: {color};">{priority_data['label']}</strong> ({priority_key})<br>
                <small>{priority_data['description']}</small><br>
                <small>SLA: {priority_data['sla_hours']} hours | Emotions: {', '.join(priority_data.get('emotions', []))}</small>
            </div>
            """, unsafe_allow_html=True)

    with tab3:
        forbidden = rulebook.get("forbidden_phrases", [])
        for phrase in forbidden:
            st.markdown(f"🚫 ~~{phrase}~~")

    with tab4:
        matrix = rulebook.get("compensation_matrix", {})
        for level, data in matrix.items():
            clean_level = level.replace("_", " ").title()
            options = data.get("options", [])
            approval = "Manager Approval Required" if data.get("approval_needed") else "Auto Approved"
            st.markdown(f"**{clean_level}** ({approval}):")
            for opt in options:
                st.markdown(f"  • {opt}")
            st.markdown("")


def render_dataset_viewer():
    """Render the dataset viewer."""
    st.markdown("### 🗃️ Ticket Database")
    dataset = load_dataset()

    table_data = []
    for t in dataset:
        table_data.append({
            "Ticket ID": t["ticket_id"],
            "Customer": t.get("customer", {}).get("name", "Unknown"),
            "Category": t.get("category", "").replace("_", " ").title(),
            "Product": t.get("product", ""),
            "Channel": t.get("channel", ""),
            "Loyalty": t.get("customer", {}).get("loyalty_tier", ""),
            "Amount": f"${t.get('amount', 0):.2f}",
            "Message Preview": t.get("text", "")[:80] + "...",
        })

    df = pd.DataFrame(table_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown(f"**Total Records:** {len(dataset)}")


# ─── Main App ────────────────────────────────────────────
def main():
    render_header()
    render_sidebar()

    # Initialize pipeline
    pipeline = load_pipeline()

    if not pipeline._initialized:
        st.markdown("""
        <div class="info-banner">
            <strong>🔄 First time setup:</strong> Loading AI models. This may take a minute...
        </div>
        """, unsafe_allow_html=True)

        progress_bar = st.progress(0)
        status = st.empty()

        def progress_callback(msg, pct):
            progress_bar.progress(pct)
            status.text(msg)

        pipeline.initialize(progress_callback)
        progress_bar.empty()
        status.empty()
        st.success("✅ All models loaded successfully!")

    # Navigation
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎫 Single Ticket Analysis",
        "📦 Batch Analysis",
        "📖 Policy Rulebook",
        "🗃️ Ticket Database",
    ])

    with tab1:
        render_single_ticket_analysis(pipeline)

    with tab2:
        render_batch_analysis(pipeline)

    with tab3:
        render_rulebook_viewer()

    with tab4:
        render_dataset_viewer()


if __name__ == "__main__":
    main()
