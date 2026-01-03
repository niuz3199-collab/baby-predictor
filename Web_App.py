import streamlit as st
import joblib
import pandas as pd
import os
import numpy as np

# ================= 配置 =================
st.set_page_config(page_title="生育压力计算器 Lite", page_icon="👶")

# 这里填你刚才保存 Lite 模型的文件夹路径
MODEL_DIR = "."


@st.cache_resource
def load_models():
    try:
        return {
            'mar': joblib.load(os.path.join(MODEL_DIR, 'lite_marriage.pkl')),
            'fin': joblib.load(os.path.join(MODEL_DIR, 'lite_finance.pkl')),
            'fun': joblib.load(os.path.join(MODEL_DIR, 'lite_fun.pkl'))
        }
    except:
        return None


mods = load_models()

# ================= 界面 =================
st.title("👶 生育经济压力计算器 (极简版)")
st.caption("基于 CFPS 大数据 · 仅需 5 项数据 · 预测你的生活质量变化")

if not mods:
    st.error("⚠️ 模型文件未找到，请先运行训练脚本！")
    st.stop()

# --- 输入区 ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("💰 你的钱包")
    income = st.number_input("家庭年总收入 (元)", value=200000, step=10000)
    asset = st.number_input("家庭总资产 (房产+存款-负债)", value=1500000, step=50000)

with col2:
    st.subheader("💸 你的消费")
    expense = st.number_input("家庭年总支出 (元)", value=120000, step=5000)
    food_exp = st.number_input("其中：吃饭支出 (元)", value=40000, step=2000, help="在家做饭+点外卖+下馆子")
    fun_exp = st.number_input("其中：享乐/提升支出 (元)", value=20000, step=2000, help="旅游、数码、医美、爱好、游戏、培训等")

# --- 预测逻辑 ---
if st.button("开始预测", type="primary"):
    # 自动计算特征
    r_engel = food_exp / (expense + 1)
    r_fun = fun_exp / (expense + 1)

    # 构造输入 (顺序必须与训练时一致: inc, exp, asset, engel, fun)
    input_data = pd.DataFrame([[income, expense, asset, r_engel, r_fun]],
                              columns=['inc_total', 'exp_total', 'asset_total', 'ratio_engel', 'ratio_fun'])

    # 推理
    p_mar = mods['mar'].predict_proba(input_data)[0][1]
    p_fin = mods['fin'].predict_proba(input_data)[0][1]
    v_fun = mods['fun'].predict(input_data)[0]

    # --- 结果展示 ---
    st.divider()

    # 1. 核心结论：快乐剥夺感
    st.subheader("🎯 核心预测：生活质量会降级吗？")

    # 计算变化
    old_ratio = r_fun
    new_ratio = max(0, old_ratio + v_fun)
    drop_pct = (v_fun / old_ratio) if old_ratio > 0.01 else 0

    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("当前的快乐浓度", f"{old_ratio:.1%}")
        st.metric("生娃后的快乐浓度", f"{new_ratio:.1%}", f"{v_fun * 100:.1f} pts", delta_color="inverse")

    with c2:
        if drop_pct < -0.5:
            st.error(
                f"🛑 **硬着陆预警！**\n\n模型预测你的享乐预算将被砍掉 **{abs(drop_pct):.0%}**。你现在过得很滋润，所以生娃后的落差感会极强。建议提前做好心理建设。")
        elif drop_pct < -0.2:
            st.warning(
                f"⚠️ **有震感！**\n\n你的享乐预算预计减少 **{abs(drop_pct):.0%}**。需要缩减部分非必要开支（如旅游频率）。")
        else:
            st.success(f"✅ **平稳过渡！**\n\n你的生活方式本来就很务实，生娃对你生活品质的冲击很小。")

    # 2. 风险底线
    st.subheader("🛡️ 风险底线评估")
    c3, c4 = st.columns(2)
    with c3:
        st.metric("资金链断裂概率", f"{p_fin:.1%}")
        if p_fin > 0.5:
            st.caption("🔴 高风险：建议增加储蓄")
        else:
            st.caption("🟢 财务安全")

    with c4:
        st.metric("婚姻不稳定概率", f"{p_mar:.1%}")
        if p_mar > 0.5:
            st.caption("🔴 需警惕家庭矛盾")
        else:
            st.caption("🟢 关系稳固")