import plotly.graph_objects as go
import plotly.express as px

PALETTE = {
    'deep_teal': '#173F3A',
    'muted_sage': '#477C70',
    'soft_mint': '#DCE9E1',
    'warm_ivory': '#F6F5F0',
    'pure_white': '#FFFFFF',
    'slate_text': '#34433F',
    'muted_text': '#78847E',
    'terracotta': '#D99A72',
    'risk_low': '#2E7D5B',
    'risk_med': '#B87A1E',
    'risk_high': '#B23A32'
}

def plot_probabilitas_risiko(prob_array, nama_model):
    kategori = ['Risiko Tinggi', 'Risiko Sedang', 'Risiko Rendah']
    nilai = [
        round(float(prob_array[2]) * 100, 2),
        round(float(prob_array[1]) * 100, 2),
        round(float(prob_array[0]) * 100, 2)
    ]
    warna = [PALETTE['risk_high'], PALETTE['risk_med'], PALETTE['risk_low']]

    fig = go.Figure(go.Bar(
        x=nilai,
        y=kategori,
        orientation='h',
        marker=dict(color=warna, line=dict(width=0)),
        text=[f"{v}%" for v in nilai],
        textposition='outside',
        textfont=dict(family='Plus Jakarta Sans', size=13, color=PALETTE['deep_teal'])
    ))

    fig.update_layout(
        title=dict(
            text=f"Distribusi Probabilitas Kelas ({nama_model})",
            font=dict(family='Manrope', size=15, color=PALETTE['deep_teal'])
        ),
        xaxis=dict(range=[0, 115], title="Probabilitas (%)", showgrid=True, gridcolor='#ECEBE4'),
        yaxis=dict(title=""),
        plot_bgcolor=PALETTE['pure_white'],
        paper_bgcolor=PALETTE['pure_white'],
        margin=dict(l=20, r=40, t=45, b=35),
        height=240
    )
    return fig

def plot_confusion_matrix_plotly(cm, nama_model):
    labels = ['Rendah (0)', 'Sedang (1)', 'Tinggi (2)']
    fig = px.imshow(
        cm,
        text_auto=True,
        x=labels,
        y=labels,
        color_continuous_scale=[[0, '#F6F5F0'], [0.5, '#DCE9E1'], [1, '#173F3A']]
    )
    fig.update_layout(
        title=dict(
            text=f"Confusion Matrix — {nama_model}",
            font=dict(family='Manrope', size=14, color=PALETTE['deep_teal'])
        ),
        xaxis_title="Prediksi Model",
        yaxis_title="Label Aktual",
        coloraxis_showscale=False,
        plot_bgcolor=PALETTE['pure_white'],
        paper_bgcolor=PALETTE['pure_white'],
        margin=dict(l=20, r=20, t=45, b=35),
        height=310
    )
    fig.update_traces(textfont=dict(size=14, family='Manrope'))
    return fig

def plot_kurva_overfitting(kurva_dt):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=kurva_dt['depth'], y=kurva_dt['train'],
        mode='lines+markers', name='Accuracy Data Latih (%)',
        line=dict(color=PALETTE['deep_teal'], width=2.5),
        marker=dict(size=7)
    ))
    fig.add_trace(go.Scatter(
        x=kurva_dt['depth'], y=kurva_dt['test'],
        mode='lines+markers', name='Accuracy Data Uji (%)',
        line=dict(color=PALETTE['terracotta'], width=2.5),
        marker=dict(size=7)
    ))
    fig.add_vline(x=4, line_dash="dash", line_color=PALETTE['muted_text'], annotation_text="Optimal (depth=4)")

    fig.update_layout(
        title=dict(
            text="Kurva Generalisasi Decision Tree (Max Depth 1–10)",
            font=dict(family='Manrope', size=15, color=PALETTE['deep_teal'])
        ),
        xaxis=dict(title="Kedalaman Pohon (max_depth)", dtick=1, showgrid=True, gridcolor='#ECEBE4'),
        yaxis=dict(title="Accuracy (%)", showgrid=True, gridcolor='#ECEBE4'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor=PALETTE['pure_white'],
        paper_bgcolor=PALETTE['pure_white'],
        margin=dict(l=20, r=20, t=60, b=40),
        height=330
    )
    return fig

def plot_feature_importance(df_imp):
    fig = go.Figure(go.Bar(
        x=df_imp['Importance'],
        y=df_imp['Fitur'],
        orientation='h',
        marker=dict(color=PALETTE['muted_sage']),
        text=[f"{v:.4f}" for v in df_imp['Importance']],
        textposition='outside',
        textfont=dict(family='Plus Jakarta Sans', size=12, color=PALETTE['deep_teal'])
    ))
    max_val = max(df_imp['Importance']) if len(df_imp) > 0 else 1.0
    fig.update_layout(
        title=dict(
            text="Tingkat Kepentingan Faktor Pemicu (Information Gain)",
            font=dict(family='Manrope', size=15, color=PALETTE['deep_teal'])
        ),
        xaxis=dict(range=[0, max_val * 1.25], title="Nilai Information Gain", showgrid=True, gridcolor='#ECEBE4'),
        yaxis=dict(title=""),
        plot_bgcolor=PALETTE['pure_white'],
        paper_bgcolor=PALETTE['pure_white'],
        margin=dict(l=20, r=40, t=45, b=35),
        height=330
    )
    return fig
