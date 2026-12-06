import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import milp, LinearConstraint, Bounds

st.set_page_config(page_title="B2B Sales Resource Allocation DSS", layout="wide", page_icon="📊")

@st.cache_data
def load_data():
    with open("dss_bundle.pkl", "rb") as f:
        return pickle.load(f)

data = load_data()
df_open = data["df_open"].copy()
df_closed = data["df_closed"].copy()
skill_lookup = data["skill_lookup"]
all_agents = data["all_agents"]
sv = data["sv"]
feature_names = data["feature_names"]

with st.sidebar:
    lang = st.radio("🌐 Ngôn ngữ / Language:", ["Tiếng Việt", "English"], horizontal=True)
    st.divider()

is_en = (lang == "English")

def run_optimization(leads_df, active_agents, cap_per_agent, w_rev, w_strat, alpha_skill, manual_dict):
    top_leads = leads_df.sort_values(by="Expected_Revenue", ascending=False).head(300).reset_index(drop=True)
    num_leads, num_agents = len(top_leads), len(active_agents)
    num_vars = num_leads * num_agents

    max_rev = top_leads["revenue"].max() if top_leads["revenue"].max() > 0 else 1
    is_sub = top_leads["is_subsidiary"].values if "is_subsidiary" in top_leads.columns else np.zeros(num_leads)
    strategic_scores = np.clip((top_leads["revenue"] / max_rev).fillna(0.1).values + 0.2 * is_sub, 0, 1.2)
    mean_price = top_leads["sales_price"].mean()

    adj_prob_matrix = np.zeros((num_leads, num_agents))
    c = np.zeros(num_vars)

    for i in range(num_leads):
        p_base = top_leads.loc[i, "P_base"]
        deal_val = top_leads.loc[i, "sales_price"]
        prod = top_leads.loc[i, "product"]
        strat_val = strategic_scores[i] * mean_price

        for j in range(num_agents):
            skill = skill_lookup.get((active_agents[j], prod), 0.0)
            p_ij = np.clip(p_base * (1 + alpha_skill * skill), 0.01, 0.99)
            adj_prob_matrix[i, j] = p_ij
            c[i * num_agents + j] = -(w_rev * (p_ij * deal_val) + w_strat * strat_val)

    rows, lb, ub = [], [], []
    for i in range(num_leads):
        row = np.zeros(num_vars); row[i * num_agents : (i + 1) * num_agents] = 1
        rows.append(row); lb.append(-np.inf); ub.append(1.0)

    for j in range(num_agents):
        row = np.zeros(num_vars); row[j::num_agents] = 1
        rows.append(row); lb.append(-np.inf); ub.append(float(cap_per_agent))

    var_lb, var_ub = np.zeros(num_vars), np.ones(num_vars)
    for opp_id, forced_agent in manual_dict.items():
        if opp_id in top_leads["opportunity_id"].values and forced_agent in active_agents:
            i_idx = top_leads.index[top_leads["opportunity_id"] == opp_id].tolist()[0]
            j_idx = active_agents.index(forced_agent)
            idx = i_idx * num_agents + j_idx
            var_lb[idx] = 1.0; var_ub[idx] = 1.0

    res = milp(c=c, integrality=np.ones(num_vars), bounds=Bounds(var_lb, var_ub), constraints=LinearConstraint(np.array(rows), lb, ub))

    assignments = []
    if res.success:
        x_sol = np.round(res.x).reshape((num_leads, num_agents))
        for i in range(num_leads):
            for j in range(num_agents):
                if x_sol[i, j] == 1:
                    p_ij = adj_prob_matrix[i, j]
                    deal_val = top_leads.loc[i, "sales_price"]
                    if is_en:
                        assignments.append({
                            "Opportunity ID": top_leads.loc[i, "opportunity_id"],
                            "Account": top_leads.loc[i, "account"] if pd.notna(top_leads.loc[i, "account"]) else "Unassigned Prospect",
                            "Product": top_leads.loc[i, "product"],
                            "Deal Value ($)": deal_val,
                            "Recommended Rep (DSS)": active_agents[j],
                            "Current Rep": top_leads.loc[i, "sales_agent"],
                            "Base Win Prob": round(top_leads.loc[i, "P_base"], 3),
                            "Adjusted Win Prob": round(p_ij, 3),
                            "Expected Revenue ($)": round(p_ij * deal_val, 2),
                            "SHAP Diagnostic & Next Best Action": top_leads.loc[i, "Diagnostic_Action_EN"]
                        })
                    else:
                        assignments.append({
                            "Mã Cơ Hội": top_leads.loc[i, "opportunity_id"],
                            "Khách Hàng": top_leads.loc[i, "account"] if pd.notna(top_leads.loc[i, "account"]) else "Khách Mới",
                            "Sản Phẩm": top_leads.loc[i, "product"],
                            "Giá Trị HĐ ($)": deal_val,
                            "Sales Đề Xuất (DSS)": active_agents[j],
                            "Sales Cũ": top_leads.loc[i, "sales_agent"],
                            "Xác Suất Gốc": round(top_leads.loc[i, "P_base"], 3),
                            "Xác Suất Mới": round(p_ij, 3),
                            "Doanh Thu Kỳ Vọng ($)": round(p_ij * deal_val, 2),
                            "Chẩn Đoán & Hành Động (SHAP)": top_leads.loc[i, "Diagnostic_Action_VI"]
                        })
    return pd.DataFrame(assignments), top_leads

st.title("📊 Data-Driven Decision Support System: B2B Sales Resource Allocation" if is_en else "📊 Hệ Thống Hỗ Trợ Ra Quyết Định Phân Bổ Nguồn Lực Bán Hàng B2B")
st.markdown("**Analytical Pipeline:** `Historical Affinity Matrix` $\\rightarrow$ `Calibrated LightGBM` $\\rightarrow$ `SHAP Diagnostic` $\\rightarrow$ `MILP Optimization`" if is_en else "**Kiến trúc phân tích:** `Ma trận Năng lực` $\\rightarrow$ `Calibrated LightGBM` $\\rightarrow$ `Chẩn đoán SHAP` $\\rightarrow$ `Tối ưu hóa MILP`")

with st.sidebar:
    st.header("🎛️ Scenario Control Panel (What-If)" if is_en else "🎛️ Bảng Điều Khiển Kịch Bản (What-If)")
    st.subheader("1. Resource Constraints" if is_en else "1. Ràng buộc Nguồn lực")
    cap_per_agent = st.slider("Max Capacity per Sales Rep (Leads)" if is_en else "Công suất tối đa / Sales (Leads)", 3, 25, 10)
    absent_agents = st.multiselect("Unavailable / On-Leave Sales Reps:" if is_en else "Nhân viên nghỉ phép / Vắng mặt:", options=all_agents, default=[])
    active_agents = [a for a in all_agents if a not in absent_agents]

    st.subheader("2. Strategic Objective Weights" if is_en else "2. Trọng số Chiến lược Quản trị")
    w_rev = st.slider("Short-Term Expected Revenue Weight (w1)" if is_en else "Ưu tiên Doanh thu ngắn hạn (w1)", 0.0, 1.0, 0.8, 0.1)
    w_strat = round(1.0 - w_rev, 1)
    st.info(f"Enterprise Strategic Account Weight (w2): **{w_strat}**" if is_en else f"Trọng số Khách hàng chiến lược quy mô lớn (w2): **{w_strat}**")
    alpha_skill = st.slider("Rep-Product Skill Affinity Impact (Alpha)" if is_en else "Hệ số tác động kỹ năng Sales (Alpha)", 0.0, 1.0, 0.5, 0.1)

    st.subheader("3. Executive Manual Override" if is_en else "3. Khóa cứng Thủ công (Manual Override)")
    sample_opps = df_open.sort_values(by="Expected_Revenue", ascending=False).head(30)["opportunity_id"].tolist()
    none_label = "None" if is_en else "Không chọn"
    override_opp = st.selectbox("Select Priority Opportunity ID:" if is_en else "Chọn Mã Cơ Hội ưu tiên:", [none_label] + sample_opps)
    override_agent = st.selectbox("Force Assign to Sales Rep:" if is_en else "Ép buộc giao cho Sales:", [none_label] + active_agents)
    manual_dict = {override_opp: override_agent} if (override_opp != none_label and override_agent != none_label) else {}

df_opt, top_leads_ref = run_optimization(df_open, active_agents, cap_per_agent, w_rev, w_strat, alpha_skill, manual_dict)

tab_titles = [
    "📊 1. Historical EDA & Rep Affinity", "📈 2. Pipeline Overview & Segmentation",
    "🔍 3. Deal Bottleneck Diagnosis (SHAP)", "⚙️ 4. Quota-Constrained Optimization"
] if is_en else [
    "📊 1. Phân Tích Lịch Sử & Năng Lực Sales", "📈 2. Tổng Quan Phễu & Phân Loại Leads",
    "🔍 3. Chẩn Đoán Giao Dịch (SHAP)", "⚙️ 4. Tối Ưu Hóa & So Sánh Hiệu Quả"
]

tab1, tab2, tab3, tab4 = st.tabs(tab_titles)

with tab1:
    st.subheader("Historical Sales Performance & Rep-Product Affinity Matrix" if is_en else "Khám phá Dữ liệu Lịch sử & Ma trận Năng lực Đội ngũ Sales")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Closed Historical Deals" if is_en else "Tổng giao dịch lịch sử", f"{len(df_closed):,}")
    c2.metric("Historical Win Rate" if is_en else "Tỷ lệ chốt trung bình", f"{df_closed['target'].mean()*100:.1f}%")
    c3.metric("Avg. Sales Cycle" if is_en else "Chu kỳ bán hàng TB", f"{df_closed['sales_cycle_days'].mean():.0f} days" if is_en else f"{df_closed['sales_cycle_days'].mean():.0f} ngày")
    c4.metric("Total Sales Team" if is_en else "Số nhân viên Sales", f"{len(all_agents)} Reps" if is_en else f"{len(all_agents)} người")

    col_left, col_right = st.columns(2)
    with col_left:
        pivot_win = df_closed.pivot_table(index="sales_agent", columns="product", values="target", aggfunc="mean", observed=False) * 100
        fig_heat = px.imshow(
            pivot_win, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
            labels=dict(x="Product Line" if is_en else "Dòng sản phẩm", y="Sales Rep" if is_en else "Nhân viên Sales", color="Win Rate (%)"),
            title="Sales Rep Win Rate Heatmap by Product Line (%)" if is_en else "Bản đồ Nhiệt Năng lực Chốt đơn theo Sản phẩm (%)"
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with col_right:
        fig_box = px.box(
            df_closed, x="product", y="sales_cycle_days", color="deal_stage",
            color_discrete_map={"Won": "#00CC96", "Lost": "#EF553B"},
            labels={"product": "Product Line" if is_en else "Sản phẩm", "sales_cycle_days": "Days in Pipeline" if is_en else "Số ngày trong phễu", "deal_stage": "Outcome"},
            title="Sales Cycle Distribution (Won vs. Lost) by Product" if is_en else "Phân phối Thời gian Chốt đơn (Won vs Lost) theo Sản phẩm"
        )
        st.plotly_chart(fig_box, use_container_width=True)

with tab2:
    st.subheader("Strategic Lead Segmentation (2x2 Priority Matrix)" if is_en else "Phân loại Chiến lược Khách hàng Tiềm năng (Ma trận 2x2)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Active Open Opportunities" if is_en else "Tổng cơ hội đang mở", f"{len(df_open):,} Leads")
    col2.metric("Avg. Calibrated Win Prob" if is_en else "Xác suất chốt trung bình", f"{df_open['P_base'].mean()*100:.1f}%")
    col3.metric("Total Pipeline Expected Value" if is_en else "Tổng giá trị phễu kỳ vọng", f"${df_open['Expected_Revenue'].sum():,.0f}")

    c_left, c_right = st.columns([2, 1])
    with c_left:
        sample_plot = df_open.head(400).copy()
        lbl_high = "⭐ High Priority (Big Bets & Quick Wins)" if is_en else "⭐ Big Bets & Quick Wins (Ưu tiên cao)"
        lbl_risk = "💎 High Value - High Risk" if is_en else "💎 Giá trị cao - Rủi ro"
        lbl_nurt = "🌱 Nurture / Standard" if is_en else "🌱 Nuôi dưỡng / Tiêu chuẩn"
        sample_plot["Segment"] = np.where(
            (sample_plot["P_base"] >= sample_plot["P_base"].median()) & (sample_plot["sales_price"] >= sample_plot["sales_price"].median()),
            lbl_high, np.where(sample_plot["sales_price"] >= sample_plot["sales_price"].median(), lbl_risk, lbl_nurt)
        )
        fig_scatter = px.scatter(
            sample_plot, x="P_base", y="sales_price", color="Segment", size="Expected_Revenue",
            hover_data=["opportunity_id", "product", "sales_agent"],
            labels={"P_base": "Calibrated Win Prob" if is_en else "Xác suất chốt đơn", "sales_price": "Contract Value ($)" if is_en else "Giá trị hợp đồng ($)"},
            title="Opportunity Matrix: Win Probability vs. Deal Value" if is_en else "Ma trận Phân bổ Cơ hội (Xác suất vs Giá trị Hợp đồng)"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c_right:
        prod_rev = df_open.groupby("product", observed=False)["Expected_Revenue"].sum().reset_index()
        fig_pie = px.pie(
            prod_rev, values="Expected_Revenue", names="product", hole=0.4,
            title="Expected Revenue Share by Product" if is_en else "Cơ cấu Doanh thu Kỳ vọng theo Sản phẩm"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

with tab3:
    st.subheader("Deal Bottleneck Diagnosis & Next Best Action (Explainable AI)" if is_en else "Chẩn đoán Nguyên nhân & Khuyến nghị Hành động (Explainable AI)")
    col_shap_global, col_shap_local = st.columns(2)

    with col_shap_global:
        mean_abs_shap = np.abs(sv).mean(axis=0)
        global_shap_df = pd.DataFrame({"Feature": feature_names, "Mean |SHAP|": mean_abs_shap}).sort_values(by="Mean |SHAP|")
        fig_global = px.bar(
            global_shap_df, x="Mean |SHAP|", y="Feature", orientation="h",
            title="Global Feature Importance (Mean |SHAP|)" if is_en else "Tầm quan trọng Toàn cục của Các Biến (Global SHAP)",
            color_discrete_sequence=["#636EFA"]
        )
        st.plotly_chart(fig_global, use_container_width=True)

    with col_shap_local:
        selected_id = st.selectbox("Select Opportunity ID for Diagnosis:" if is_en else "Chọn Mã Cơ Hội để chẩn đoán:", df_open["opportunity_id"].head(50).tolist())
        idx_row = df_open.index[df_open["opportunity_id"] == selected_id].tolist()[0]
        pos_idx = df_open.index.get_loc(idx_row)
        row_info = df_open.loc[idx_row]

        action_txt = row_info["Diagnostic_Action_EN"] if is_en else row_info["Diagnostic_Action_VI"]
        prefix_txt = "Next Best Action" if is_en else "Khuyến nghị hành động"
        st.warning(f"💡 **{prefix_txt} ({row_info['product']} - ${row_info['sales_price']:,.0f}):** {action_txt}")

        row_sv = sv[pos_idx]
        shap_df = pd.DataFrame({"Feature": feature_names, "SHAP Value": row_sv}).sort_values(by="SHAP Value")
        fig_shap = go.Figure(go.Bar(
            x=shap_df["SHAP Value"], y=shap_df["Feature"], orientation="h",
            marker_color=np.where(shap_df["SHAP Value"] < 0, "#EF553B", "#00CC96")
        ))
        fig_shap.update_layout(title=f"Local Feature Attribution: {selected_id}" if is_en else f"Phân rã Yếu tố cho Cơ hội: {selected_id}", height=350)
        st.plotly_chart(fig_shap, use_container_width=True)

with tab4:
    st.subheader("Optimal Lead Assignment (MILP) vs. Baseline Allocation" if is_en else "Kết quả Phân bổ Tối ưu (MILP) vs. Phương pháp Hiện tại")
    if len(df_opt) > 0:
        baseline_rev = top_leads_ref.head(len(df_opt))["Expected_Revenue"].sum()
        rev_col = "Expected Revenue ($)" if is_en else "Doanh Thu Kỳ Vọng ($)"
        agent_col = "Recommended Rep (DSS)" if is_en else "Sales Đề Xuất (DSS)"
        opt_rev = df_opt[rev_col].sum()
        diff_pct = ((opt_rev - baseline_rev) / baseline_rev) * 100

        m1, m2, m3 = st.columns(3)
        m1.metric("Baseline Expected Revenue" if is_en else "Doanh thu kỳ vọng (Cách chia cũ)", f"${baseline_rev:,.2f}")
        m2.metric("DSS Optimized Expected Revenue" if is_en else "Doanh thu kỳ vọng (Tối ưu DSS)", f"${opt_rev:,.2f}", delta=f"+{diff_pct:.2f}%")
        m3.metric("Assigned Opportunities" if is_en else "Số cơ hội được phân bổ", f"{len(df_opt)} Leads ({len(active_agents)} Reps)")

        base_by_agent = top_leads_ref.head(len(df_opt)).groupby("sales_agent", observed=False)["Expected_Revenue"].sum().reset_index()
        base_lbl = "Baseline Revenue ($)" if is_en else "Doanh thu Cũ ($)"
        opt_lbl = "DSS Optimized Revenue ($)" if is_en else "Doanh thu Tối ưu DSS ($)"
        base_by_agent.columns = ["Sales Rep", base_lbl]

        opt_by_agent = df_opt.groupby(agent_col)[rev_col].sum().reset_index()
        opt_by_agent.columns = ["Sales Rep", opt_lbl]

        comp_df = pd.merge(base_by_agent, opt_by_agent, on="Sales Rep", how="outer").fillna(0)
        comp_melt = comp_df.melt(id_vars="Sales Rep", var_name="Strategy", value_name="Expected Revenue ($)")

        fig_comp = px.bar(
            comp_melt, x="Sales Rep", y="Expected Revenue ($)", color="Strategy", barmode="group",
            color_discrete_map={base_lbl: "#AB63FA", opt_lbl: "#00CC96"},
            title="Expected Revenue Comparison per Sales Rep" if is_en else "So sánh Doanh thu Kỳ vọng theo Từng Nhân viên"
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        st.markdown("### 📋 Recommended Lead Assignment Schedule" if is_en else "### 📋 Bảng Khuyến Nghị Phân Công Chi Tiết")
        st.dataframe(df_opt, use_container_width=True)
        csv_export = df_opt.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 Export Assignment Schedule (CSV)" if is_en else "📥 Tải xuống Bảng Phân Công (CSV)", data=csv_export, file_name="DSS_Sales_Assignment.csv", mime="text/csv")
    else:
        st.error("No feasible optimal solution found under current constraints. Please increase rep capacity!" if is_en else "Không tìm thấy nghiệm tối ưu phù hợp. Vui lòng tăng công suất nhân viên!")
