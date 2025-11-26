import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from io import BytesIO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

st.set_page_config(page_title="CEAI Model", layout="wide")

st.title("📊 Circular Economy Adaptation Index (CEAI)")
st.write(
    "Інтерактивна система моделювання CEAI з PCA, порогами, динамікою та експортом."
)

uploaded_file = st.sidebar.file_uploader(
    "Завантажте CSV або Excel з показниками R, W, I, F, E, M, L, T",
    type=["csv", "xlsx"],
)

def generate_default_data(N: int = 100) -> pd.DataFrame:
    np.random.seed(42)
    return pd.DataFrame({
        "R": np.random.uniform(0, 1, N),
        "W": np.random.uniform(0, 1, N),
        "I": np.random.uniform(0, 1, N),
        "F": np.random.uniform(0.2, 1.2, N),
        "E": np.random.uniform(0, 1, N),
        "M": np.random.uniform(0, 1, N),
        "L": np.random.uniform(0, 1, N),
        "T": np.random.uniform(0, 1, N)
    })

if uploaded_file:
    try:
        if uploaded_file.name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)
        else:
            data = pd.read_excel(uploaded_file)
        st.sidebar.success("Файл успішно завантажено.")
    except Exception as e:
        st.sidebar.error(f"Помилка читання файлу ({e}). Використано тестові дані.")
        data = generate_default_data()
else:
    data = generate_default_data()

required_cols = ["R", "W", "I", "F", "E", "M", "L", "T"]
missing = [c for c in required_cols if c not in data.columns]
if missing:
    st.error(
        f"У даних відсутні обовʼязкові стовпчики: {missing}. "
        f"Будь ласка, завантажте файл з колонками {required_cols}."
    )

tabs = st.tabs(
    ["📄 Дані", "📉 PCA та ваги", "📈 CEAI індекс", "🔻 Пороги адаптації", "📊 Динаміка", "📥 Експорт"]
)

with tabs[0]:
    st.subheader("Вхідні дані")
    st.dataframe(data, use_container_width=True)

with tabs[1]:
    st.subheader("PCA та вагові коефіцієнти")
    scaler = StandardScaler()
    X = scaler.fit_transform(data[required_cols])
    pca = PCA()
    pca.fit(X)
    raw_weights = pca.components_[0]
    weights = np.abs(raw_weights / np.sum(np.abs(raw_weights)))
    alpha = weights[:5] * 0.6
    beta = weights[5:] * 0.4
    wdf = pd.DataFrame({"Показник": ["R","W (1-W)","I","F","E","M","L","T"], "Вага": np.concatenate([alpha,beta])})
    st.dataframe(wdf, use_container_width=True)

with tabs[2]:
    st.subheader("Розрахунок інтегрального індексу CEAI")
    CEAI = (alpha[0]*data["R"] + alpha[1]*(1-data["W"]) + alpha[2]*data["I"] + alpha[3]*data["F"] + alpha[4]*data["E"] + beta[0]*data["M"] + beta[1]*data["L"] + beta[2]*data["T"])
    data["CEAI"] = CEAI
    st.dataframe(data, use_container_width=True)
    fig, ax = plt.subplots(figsize=(10,5))
    ax.hist(CEAI,bins=20)
    ax.set_title("Гістограма CEAI")
    fig.tight_layout()
    st.pyplot(fig)

with tabs[3]:
    st.subheader("Порогові значення T1 та T2")
    T1 = data["CEAI"].quantile(0.33)
    T2 = data["CEAI"].quantile(0.66)
    st.write(f"### 📌 T1 = {T1:.4f}")
    st.write(f"### 📌 T2 = {T2:.4f}")
    fig2, ax2 = plt.subplots(figsize=(10,5))
    ax2.hist(data["CEAI"], bins=20)
    ax2.axvline(T1, linestyle="--", color='red')
    ax2.axvline(T2, linestyle="--", color='green')
    fig2.tight_layout()
    st.pyplot(fig2)

with tabs[4]:
    st.subheader("Динамічне моделювання CEAI")
    steps = st.slider("Кількість років",10,50,20)
    def simulate_ceai_random(eta=0.05, steps=20, ceai_start=0.3):
        np.random.seed(42)
        gamma = np.array([0.12,0.10,0.15,0.10,0.10])
        delta = np.array([0.12,0.11,0.10])
        ceai = [ceai_start]
        for _ in range(1,steps):
            dR = np.random.uniform(0,0.03)
            dW = np.random.uniform(-0.03,0)
            dI = np.random.uniform(0,0.02)
            dF = np.random.uniform(0,0.02)
            dE = np.random.uniform(0,0.025)
            dM = np.random.uniform(0,0.02)
            dL = np.random.uniform(0,0.015)
            dT = np.random.uniform(0,0.03)
            dCEAI = gamma[0]*dR + gamma[1]*(-dW) + gamma[2]*dI + gamma[3]*dF + gamma[4]*dE + delta[0]*dM + delta[1]*dL + delta[2]*dT - eta
            ceai.append(min(max(ceai[-1]+dCEAI,0),1))
        return ceai
    C1 = simulate_ceai_random(steps=steps)
    C2 = simulate_ceai_random(steps=steps)
    C3 = simulate_ceai_random(steps=steps)
    fig3, ax3 = plt.subplots(figsize=(10,5))
    ax3.plot(C1,label="Сценарій 1")
    ax3.plot(C2,label="Сценарій 2")
    ax3.plot(C3,label="Сценарій 3")
    ax3.set_title("Три сценарії розвитку CEAI")
    ax3.legend()
    fig3.tight_layout()
    st.pyplot(fig3)

with tabs[5]:
    st.subheader("Експорт результатів")
    def export_excel(df):
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer,index=False,sheet_name="CEAI")
        return output.getvalue()
    st.download_button("⬇️ Завантажити Excel", data=export_excel(data), file_name="CEAI_results.xlsx")
    def export_pdf(df,T1,T2):
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer,pagesize=A4)
        styles = getSampleStyleSheet()
        story = [Paragraph(f"<b>CEAI Report</b><br/>T1={T1:.4f}, T2={T2:.4f}", styles["Normal"])]
        table_data = [df.columns.tolist()] + df.values.tolist()
        table = Table(table_data)
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.grey),('GRID',(0,0),(-1,-1),1,colors.black)]))
        story.append(table)
        doc.build(story)
        return buffer.getvalue()
    st.download_button("⬇️ Завантажити PDF", data=export_pdf(data,T1,T2), file_name="CEAI_report.pdf")
