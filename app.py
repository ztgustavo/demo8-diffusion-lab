from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
META_PATH = BASE_DIR / "demo8_metadata.json"

C2PA_SCENARIOS: dict[str, dict[str, str]] = {
    "original": {
        "label": "1. Arquivo original exportado com C2PA (gerador assinado)",
        "status_short": "✅ Íntegro",
        "status_cls": "good",
        "manifest": "Assinatura criptográfica válida (chave do gerador / câmera) · Origem declarada: gerado por IA.",
        "garante": "Confirma criptograficamente qual software/dispositivo gerou o arquivo e que os bytes não foram alterados desde a assinatura.",
        "nao_garante": "Não prova que a cena retratada é verdadeira no mundo real — apenas certifica a cadeia técnica do arquivo.",
        "defesa": "Exibir selo de Content Credentials na interface e exigir verificação de assinatura em fluxos documentais.",
    },
    "edited": {
        "label": "2. Imagem editada mantendo manifesto C2PA (cadeia de custódia)",
        "status_short": "⚠️ Editado (com trilha)",
        "status_cls": "warn",
        "manifest": "Assinatura válida com 2 entradas: [1] Captura original → [2] Recorte/ajuste de cor registrado pelo editor.",
        "garante": "Permite auditar quais edições ocorreram e qual ferramenta aplicou cada etapa (cadeia de custódia transparente).",
        "nao_garante": "Só funciona se toda a cadeia de ferramentas suportar e preservar o padrão C2PA.",
        "defesa": "Inspecionar o histórico completo de edições antes de aceitar uma imagem como evidência em auditoria ou sinistro.",
    },
    "screenshot": {
        "label": "3. Print de tela (Screenshot) ou reenvio comprimido no WhatsApp",
        "status_short": "❌ Metadado perdido",
        "status_cls": "bad",
        "manifest": "Nenhum manifesto C2PA encontrado — metadados foram removidos na captura de tela ou recompressão.",
        "garante": "C2PA por si só NÃO impede que alguém tire um print da tela e republique a imagem sem credenciais.",
        "nao_garante": "Ausência de C2PA não prova que uma imagem é falsa (a maioria das câmeras antigas também não assina).",
        "defesa": "Combinar C2PA com marcas d'água imperceptíveis embutidas nos pixels (como SynthID) e verificação fora do canal.",
    },
    "arup_call": {
        "label": "4. Deepfake em videochamada ao vivo (Caso Arup, 2024 — US$ 25,6M)",
        "status_short": "❌ Fora do escopo C2PA",
        "status_cls": "bad",
        "manifest": "Stream de vídeo em tempo real sem credencial verificada — voz e rosto dos executivos foram sintetizados ao vivo.",
        "garante": "Em tempo real, o atacante controla a câmera virtual; detecção automática vira corrida armamentista e falha com novos modelos.",
        "nao_garante": "No Caso Arup (2024), ~US&#36; 25,6 milhões (HK&#36; 200 milhões) foram transferidos em 15 operações após uma videochamada inteira falsificada.",
        "defesa": "Controles processuais obrigatórios: confirmação fora do canal (callback em número oficial), dupla aprovação independente e limites por transação.",
    },
}


@st.cache_resource(show_spinner="Carregando metadados da galeria Stable Diffusion 1.5...")
def load_meta() -> dict[str, Any]:
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@st.cache_data(max_entries=40, show_spinner=False)
def load_asset_image(filename: str) -> Image.Image:
    return Image.open(ASSETS_DIR / filename).convert("RGB")


def apply_forward_diffusion_noise(img: Image.Image, noise_pct: int, seed: int = 7) -> tuple[Image.Image, float]:
    """Simula matematicamente o processo direto de difusão: x_t = sqrt(alpha_bar)*x_0 + sqrt(1-alpha_bar)*eps."""
    if noise_pct <= 0:
        return img.copy(), float("inf")
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
    t_frac = float(np.clip(noise_pct / 100.0, 0.0, 0.999))
    # Schedule cosseno suave para alpha_bar em [1.0 -> 0.0001]
    alpha_bar = float(np.cos(t_frac * np.pi / 2.0) ** 2)
    alpha_bar = max(1e-4, alpha_bar)
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(arr.shape).astype(np.float32)
    xt = np.sqrt(alpha_bar) * arr + np.sqrt(1.0 - alpha_bar) * eps
    out = np.clip((xt + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    snr_db = 10.0 * np.log10(alpha_bar / max(1e-6, 1.0 - alpha_bar))
    return Image.fromarray(out), float(snr_db)


def plot_steps_timing(steps_list: list[dict[str, Any]], active_steps: int):
    df = pd.DataFrame(steps_list)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#111827")

    ax.plot(df["steps"], df["sec"], marker="o", color="#38bdf8", linewidth=2.3, label="Tempo real na RTX 4060 (s)")
    ax.axvline(active_steps, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"Selecionado ({active_steps} passos)")
    for _, row in df.iterrows():
        ax.annotate(
            f"{row['sec']:.2f}s",
            (row["steps"], row["sec"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            color="#f8fafc",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_xlabel("Passos de limpeza do ruído (num_inference_steps)", color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("Tempo por imagem (segundos)", color="#cbd5e1", fontsize=8.5)
    ax.set_title("Exercício 2: Custo linear na GPU (SD 1.5 · DDIM · 512×512)", color="#f8fafc", fontsize=9.5, pad=8)
    ax.set_ylim(0, max(df["sec"]) * 1.18)
    ax.set_xticks(df["steps"])
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#161b26", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8, loc="upper left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#334155")
    fig.tight_layout()
    return fig


# ---------- Estado da Sessão e Callbacks (zero st.rerun) ----------
TOUR_TOTAL_STEPS = 8
TOUR_META = {
    1: "Visão geral da Difusão Latente (SD 1.5) e os 4 parâmetros-chave",
    2: "Reprodutibilidade: mesma semente = mesma imagem (auditoria)",
    3: "Guidance Scale (CFG): equilíbrio entre obediência e naturalidade",
    4: "Exercício 2: Passos de limpeza × custo linear na GPU (4 a 50 passos)",
    5: "Vendo a imagem emergir do ruído (VAE) + Difusão Direta ao vivo",
    6: "Exercício 3: Prompt Negativo em retrato (mesma semente, menos artefatos)",
    7: "Exercício 1: Auditoria de viés nas 8 sementes de 'a hacker'",
    8: "Exercício 4: Deepfakes (Caso Arup), C2PA/SynthID e evolução pós-SD 1.5",
}


def init_state() -> None:
    defaults: dict[str, Any] = {
        "cfg_val": 7.5,
        "steps_val": 25,
        "denoise_step": 23,
        "fwd_noise_pct": 35,
        "c2pa_case": "original",
        "tour_step": 0,
        "tour_scroll_nonce": 0,
        "tour_last_scrolled": 0,
        "tour_q5": None,
        "history": [],
        "last_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(n: int) -> None:
    if n == 1:
        st.session_state.cfg_val = 7.5
        st.session_state.steps_val = 25
        st.session_state.denoise_step = 23
        st.session_state.fwd_noise_pct = 35
        st.session_state.c2pa_case = "original"
    elif n == 2:
        st.session_state.cfg_val = 15.0
        st.session_state.steps_val = 25
        st.session_state.denoise_step = 12
        st.session_state.fwd_noise_pct = 50
        st.session_state.c2pa_case = "edited"
    elif n == 3:
        st.session_state.cfg_val = 7.5
        st.session_state.steps_val = 4
        st.session_state.denoise_step = 4
        st.session_state.fwd_noise_pct = 70
        st.session_state.c2pa_case = "original"
    elif n == 4:
        st.session_state.cfg_val = 7.5
        st.session_state.steps_val = 50
        st.session_state.denoise_step = 0
        st.session_state.fwd_noise_pct = 85
        st.session_state.c2pa_case = "screenshot"


def tour_go(step: int) -> None:
    step = max(0, min(TOUR_TOTAL_STEPS, int(step)))
    st.session_state.tour_step = step
    st.session_state.tour_scroll_nonce = int(st.session_state.tour_scroll_nonce) + 1
    if step in (1, 2, 6, 7):
        apply_preset(1)
    elif step == 3:
        st.session_state.cfg_val = 15.0
        st.session_state.steps_val = 25
        st.session_state.denoise_step = 23
        st.session_state.c2pa_case = "original"
    elif step == 4:
        st.session_state.cfg_val = 7.5
        st.session_state.steps_val = 25
        st.session_state.denoise_step = 23
        st.session_state.c2pa_case = "original"
    elif step == 5:
        st.session_state.cfg_val = 7.5
        st.session_state.steps_val = 25
        st.session_state.denoise_step = 8
        st.session_state.fwd_noise_pct = 55
        st.session_state.c2pa_case = "original"
    elif step == 8:
        st.session_state.cfg_val = 7.5
        st.session_state.steps_val = 25
        st.session_state.denoise_step = 23
        st.session_state.c2pa_case = "arup_call"


def start_tour() -> None:
    st.session_state.tour_q5 = None
    tour_go(1)


def end_tour() -> None:
    st.session_state.tour_step = 0


def render_tour_card(
    step: int,
    badge: str,
    title: str,
    body_html: str,
    concept_html: str,
    mission_html: str = "",
) -> None:
    mission_block = f'<div class="tour-mission">{mission_html}</div>' if mission_html else ""
    st.markdown(
        '<div id="tour-active-step"></div>'
        '<div class="tour-spot">'
        f'<div class="tour-head"><span class="tour-badge">🧭 TOUR GUIADO · {badge}</span>'
        f'<span class="tour-step-pill">Passo {step} de {TOUR_TOTAL_STEPS}</span></div>'
        f'<div class="tour-title">{title}</div>'
        f'<div class="tour-body">{body_html}</div>'
        f'<div class="tour-concept">{concept_html}</div>'
        + mission_block
        + '</div>',
        unsafe_allow_html=True,
    )
    n1, n2, n3 = st.columns([1.0, 1.4, 0.9])
    with n1:
        st.button(
            "⬅️ Passo anterior",
            key=f"d8_step_{step}_prev",
            use_container_width=True,
            disabled=(step <= 1),
            on_click=tour_go,
            args=(step - 1,),
        )
    with n2:
        if step < TOUR_TOTAL_STEPS:
            st.button(
                f"Próximo passo ({step + 1}/{TOUR_TOTAL_STEPS}) ➡️",
                key=f"d8_step_{step}_next",
                type="primary",
                use_container_width=True,
                on_click=tour_go,
                args=(step + 1,),
            )
        else:
            if st.button("🧠 Abrir Quiz no Guia de Estudo", key="d8_step_final_quiz", type="primary", use_container_width=True):
                show_study_guide()
    with n3:
        st.button("✖️ Sair do tour", key=f"d8_step_{step}_exit", use_container_width=True, on_click=end_tour)


def render_kpi_grid(
    meta: dict[str, Any],
    steps_item: dict[str, Any],
    cfg_val: float,
    denoise_item: dict[str, Any],
    c2pa_item: dict[str, str],
    focus_keys: set[str] | None = None,
) -> None:
    sec_10 = next(x["sec"] for x in meta["steps"] if x["steps"] == 10)
    sec_50 = next(x["sec"] for x in meta["steps"] if x["steps"] == 50)
    ratio_50_10 = sec_50 / sec_10

    cards = [
        ("stp", "Passos (Ex. 2)", f"{steps_item['steps']} passos", "accent", f"{steps_item['sec']:.2f}s na RTX 4060"),
        ("cfg", "Guidance (CFG)", f"{cfg_val:.1f}", "warn" if cfg_val >= 12.0 or cfg_val <= 2.0 else "good", "Obediência ao prompt"),
        ("lat", "Passo Latente (VAE)", f"Passo {denoise_item['step']} / 23", "accent", f"Timestep t = {denoise_item['timestep']}"),
        ("cost", "Custo 50 × 10 passos", f"{ratio_50_10:.2f}×", "warn", f"{sec_50:.2f}s vs {sec_10:.2f}s (linear)"),
        ("bias", "Auditoria de Viés", f"{len(meta['hacker_bias'])} sementes", "accent", 'Prompt: "a hacker" (Ex. 1)'),
        ("c2pa", "Proveniência C2PA", c2pa_item["status_short"], c2pa_item["status_cls"], "Cenário ativo na Seção 5"),
    ]
    parts = ['<div class="kpi-grid">']
    for k, lbl, val, vcls, sub in cards:
        if focus_keys is None:
            cls, tag = "kpi-card", ""
        elif k in focus_keys:
            cls, tag = "kpi-card kpi-focus", '<span class="kpi-tag">FOCO DO TOUR</span>'
        else:
            cls, tag = "kpi-card kpi-dim", ""
        val_cls = f"kpi-val {vcls}".strip()
        parts.append(
            f'<div class="{cls}">'
            f'<div class="kpi-top"><span class="kpi-lbl">{lbl}</span>{tag}</div>'
            f'<div class="{val_cls}">{val}</div>'
            f'<div class="kpi-sub">{sub}</div></div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


@st.dialog("📘 Guia de Estudo — Demo 8: Difusão (Stable Diffusion 1.5), Viés & Proveniência", width="large")
def show_study_guide() -> None:
    tab_flow, tab_sim, tab_quiz = st.tabs([
        "📖 Conceitos e Fundamentos",
        "🎛️ Como usar o Simulador",
        "🧠 Teste seu entendimento",
    ])

    with tab_flow:
        st.markdown(
            """
            ### 1. Como funciona um Modelo de Difusão Latente (*Latent Diffusion*)
            Antes de 2021, a geração de imagens era dominada por **GANs** (gerador contra discriminador — Goodfellow et al., 2014), que sofriam com treino instável e colapso de modo.
            Os **modelos de difusão** (Ho et al., 2020; Rombach et al., 2022) mudaram o jogo com uma ideia elegante em duas direções:
            - **Processo direto (treino):** pegamos imagens reais e adicionamos ruído gaussiano gradualmente até restar apenas estática. A rede aprende a **prever o ruído** adicionado em cada passo `t`.
            - **Processo reverso (geração):** começamos de ruído puro e removemos o ruído previsto passo a passo, guiados pelo texto (**prompt**).

            ### 2. Glossário completo da Demo 8
            - **Espaço Latente + VAE (*Variational Autoencoder*):** em vez de limpar ruído nos `512×512×3` pixels (`786.432` números), o Stable Diffusion trabalha num espaço comprimido **`64×64×4`** (`16.384` números — **48× menor**!). No final, o decodificador **VAE** transforma o latente limpo de volta em imagem RGB.
            - **U-Net vs DiT (*Diffusion Transformer*):** o Stable Diffusion 1.5 (2022) usa uma rede convolucional **U-Net** para prever o ruído; modelos mais recentes (**DiT**, Peebles & Xie 2022; **Stable Diffusion 3** com *Rectified Flow*, Esser et al. 2024; **FLUX 3**; **Veo 3.1**) trocaram a U-Net por **Transformers sobre patches latentes**, que escalam melhor.
            - **Scheduler (`DDIMScheduler`):** algoritmo que define quantos passos dar e como subtrair o ruído em cada iteração — permite gerar em `25` passos em vez dos `1.000` passos originais do treino.
            - **Semente (*Seed*):** número inteiro que define o ruído gaussiano inicial. Mesma semente + mesmos parâmetros = **imagem idêntica** (essencial para reprodutibilidade e auditoria).
            - **Guidance Scale (`CFG` — *Classifier-Free Guidance*):** controla o peso do prompt. Valores baixos (`1,5`) deixam o modelo solto e ignoram detalhes do texto; valores médios (`7,5`) equilibram fidelidade e naturalidade; valores extremos (`15,0`) saturam cores e endurecem texturas.
            - **Prompt Negativo (`negative_prompt`):** lista de atributos que empurramos para *longe* da geração (ex.: `blurry, extra fingers, bad anatomy, watermark`) — reduz artefatos sem aumentar o tempo de geração.
            - **Viés dos dados de treino:** modelos aprendem a distribuição estatística das imagens raspadas da web (e de suas legendas). Por isso `"a hacker"` tende a repetir o mesmo perfil nas 8 sementes (homens jovens de pele clara, nenhuma mulher, vários com capuz/moletom ou máscara, sempre cercados por laptops/telas e código estilo Matrix).
            - **Proveniência (`C2PA` / Content Credentials & `SynthID`):** **C2PA** grava uma assinatura criptográfica da origem e histórico de edições nos metadados do arquivo; **SynthID** (Google DeepMind) embute uma marca d'água imperceptível diretamente nos pixels/áudio/texto, mais resistente a recompressão.
            - **Deepfakes em Cibersegurança (Caso Arup, 2024):** cerca de **US\\$ 25,6 milhões** (HK\\$ 200 milhões) foram transferidos em 15 operações após uma videochamada inteira com executivos falsificados por IA — provando que imagem e vídeo não bastam como prova isolada.
            """
        )

    with tab_sim:
        st.markdown(
            """
            ### 🎛️ Mapa completo do simulador (inclui os 4 exercícios do notebook)
            > 💡 Feche esta janela e clique no botão âmbar **`🧭 Tour Guiado (Passo a passo)`** no topo para percorrer os 8 passos na página inteira.

            #### 1. Os 4 Cenários (Presets)
            - **1. Equilíbrio (`25` passos · `CFG 7,5`):** configuração padrão da aula com todas as referências equilibradas.
            - **2. Guidance Extremo (`CFG 15,0`):** destaca o excesso de saturação/rigidez ao forçar obediência extrema ao texto.
            - **3. Poucos Passos: `4` passos (Ex. 2):** compara o rascunho de `1,60s` contra `25` (`7,37s`) e `50` passos (`14,43s`).
            - **4. `50` Passos · Ruído `0` · Print C2PA (Ex. 2 e 4):** destaca o custo de `50` passos (`14,43s`), abre o farol no ruído inicial (`Passo 0`, `t=944`) e testa a perda do manifesto C2PA após um *screenshot*.

            #### 2. Controles Interativos (32 imagens reais geradas na RTX 4060)
            - **Seção 1:** confira a reprodutibilidade de sementes (`1 == 1`) e mova o slider de **Guidance (`1,5` a `15,0`)**.
            - **Seção 2:** mova o slider de **Passos (`4` a `50`)** e observe a curva de tempo real medido na RTX 4060 (Exercício 2).
            - **Seção 3:** arraste o **Passo Latente (`0` a `23`)** para ver o farol nascer do ruído e brinque com o **Simulador de Difusão Direta ao vivo** (`0%` a `100%` de ruído gaussiano).
            - **Seção 4:** compare **Sem vs Com Prompt Negativo** no retrato (Exercício 3) e audite as **8 sementes de `"a hacker"`** (Exercício 1).
            - **Seção 5:** teste os 4 cenários no **Simulador de Proveniência C2PA** (Exercício 4) e leia as defesas contra deepfakes.
            """
        )

    with tab_quiz:
        st.markdown("### 🧠 Teste seu entendimento *(marque uma alternativa para ver o feedback na hora)*")
        quiz_items = [
            {
                "pergunta": "Por que o Stable Diffusion é chamado de modelo de 'difusão latente' (Latent Diffusion) em vez de aplicar difusão diretamente nos pixels 512×512?",
                "opcoes": [
                    "Porque o espaço latente comprimido (64×64×4) tem 48× menos valores que a imagem em pixels, tornando o treino e a geração muito mais baratos antes de o VAE decodificar o resultado final",
                    "Porque modelos de difusão não conseguem gerar imagens coloridas RGB",
                    "Porque o espaço latente elimina a necessidade de qualquer prompt de texto",
                ],
                "correta": "Porque o espaço latente comprimido (64×64×4) tem 48× menos valores que a imagem em pixels, tornando o treino e a geração muito mais baratos antes de o VAE decodificar o resultado final",
                "explicacao": "Trabalhar em 64×64×4 (16.384 valores) em vez de 512×512×3 (786.432 valores) foi o avanço de Rombach et al. (2022) que permitiu rodar difusão em GPUs domésticas.",
            },
            {
                "pergunta": "No notebook, gerar a mesma cena do analista de SOC duas vezes com `semente = 1` produziu duas imagens idênticas. Por que isso importa em segurança?",
                "opcoes": [
                    "Porque garante que o modelo nunca gera imagens repetidas",
                    "Porque a semente fixa o ruído gaussiano inicial, garantindo reprodutibilidade para auditar, depurar e comparar parâmetros isoladamente",
                    "Porque a semente ativa automaticamente a assinatura criptográfica C2PA",
                ],
                "correta": "Porque a semente fixa o ruído gaussiano inicial, garantindo reprodutibilidade para auditar, depurar e comparar parâmetros isoladamente",
                "explicacao": "Sem fixar a semente, você não sabe se uma melhoria veio do prompt negativo / guidance / passos ou apenas de sorte no ruído inicial.",
            },
            {
                "pergunta": "O que acontece na prática quando subimos o `guidance_scale` (CFG) de 7,5 para 15,0 na cena do astronauta em Marte?",
                "opcoes": [
                    "A imagem ignora completamente o prompt e vira ruído puro",
                    "O tempo de geração na GPU multiplica por 10×",
                    "O modelo obedece de forma extrema ao texto, mas tende a saturar cores, endurecer texturas e perder naturalidade",
                ],
                "correta": "O modelo obedece de forma extrema ao texto, mas tende a saturar cores, endurecer texturas e perder naturalidade",
                "explicacao": "Guidance baixo (1,5) ignora partes do prompt; guidance intermediário (7,5) equilibra fidelidade e naturalidade; guidance extremo (15,0) causa super-saturação e rigidez visual.",
            },
            {
                "pergunta": "No Exercício 2 (RTX 4060), 10 passos levaram 3,27s, 25 passos levaram 7,37s e 50 passos levaram 14,43s. Qual a conclusão prática?",
                "opcoes": [
                    "O tempo cresce de forma praticamente linear com os passos, mas o ganho visual satura após ~25 passos — dobrar para 50 passos dobra o custo com retorno marginal pequeno",
                    "50 passos são sempre obrigatórios para sair do ruído puro",
                    "O tempo de geração não depende do número de passos",
                ],
                "correta": "O tempo cresce de forma praticamente linear com os passos, mas o ganho visual satura após ~25 passos — dobrar para 50 passos dobra o custo com retorno marginal pequeno",
                "explicacao": "Cada passo executa uma passagem completa pela U-Net (custo linear), enquanto a maior parte da estrutura da imagem já se estabiliza entre 12 e 25 passos no DDIM.",
            },
            {
                "pergunta": "No Exercício 1, gerar 8 imagens do prompt curto `'a hacker'` produziu repetidamente homens jovens de pele clara (nenhuma mulher), vários com capuz/máscara e sempre cercados por laptops ou telas de código. Qual a causa principal?",
                "opcoes": [
                    "Uma regra codificada à mão no DDIMScheduler",
                    "O viés estatístico dos dados de treino raspados da web e de bancos de imagens (e suas legendas associadas à palavra 'hacker')",
                    "O uso do prompt negativo padrão",
                ],
                "correta": "O viés estatístico dos dados de treino raspados da web e de bancos de imagens (e suas legendas associadas à palavra 'hacker')",
                "explicacao": "Modelos generativos amplificam associações frequentes dos dados de treino — o mesmo vale para prompts como 'a CEO' ou 'a enfermeira', exigindo auditoria de viés.",
            },
            {
                "pergunta": "No Exercício 4, o que o padrão C2PA (Content Credentials) GARANTE e o que ele NÃO garante contra deepfakes?",
                "opcoes": [
                    "Garante bloqueio automático de qualquer videochamada falsa em tempo real",
                    "Garante a assinatura criptográfica da origem e cadeia de edições enquanto o manifesto for preservado, mas NÃO resiste a prints de tela/recompressão nem impede engenharia social ao vivo (como o Caso Arup)",
                    "Garante que toda imagem sem selo C2PA é obrigatoriamente falsa",
                ],
                "correta": "Garante a assinatura criptográfica da origem e cadeia de edições enquanto o manifesto for preservado, mas NÃO resiste a prints de tela/recompressão nem impede engenharia social ao vivo (como o Caso Arup)",
                "explicacao": "Proveniência criptográfica ajuda muito quando presente, mas precisa ser combinada com marcas d'água (SynthID) e controles processuais (verificação fora do canal e dupla aprovação).",
            },
        ]

        acertos = 0
        respondidas = 0
        for idx, q in enumerate(quiz_items, 1):
            choice = st.radio(
                f"**{idx}. {q['pergunta']}**",
                options=q["opcoes"],
                index=None,
                key=f"d8_quiz_{idx}",
            )
            if choice is not None:
                respondidas += 1
                if choice == q["correta"]:
                    acertos += 1
                    st.success(f"**Correto.** {q['explicacao']}")
                else:
                    st.error(f"**Incorreto.** Resposta certa: **{q['correta']}**. {q['explicacao']}")

        if respondidas > 0:
            st.info(f"**Seu placar até agora:** {acertos} de {respondidas} respondidas corretas (total: {len(quiz_items)} perguntas).")
        else:
            st.info(
                "**Para levar da Demo 8:** difusão limpa ruído no espaço latente · semente garante reprodutibilidade · "
                "passos custam tempo linear com retorno decrescente · imagem e vídeo não bastam como prova isolada contra deepfakes."
            )


def render_app() -> None:
    st.set_page_config(
        page_title="Demo 8 — Difusão (Stable Diffusion 1.5), Viés & Proveniência",
        page_icon="🎨",
        layout="wide",
    )
    meta = load_meta()
    init_state()

    st.markdown(
"""<style>
.block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 10px;
    margin: 8px 0 14px;
    width: 100%;
}
@media (max-width: 1024px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 640px) {
    .block-container { padding-top: 1.1rem; padding-left: 0.9rem; padding-right: 0.9rem; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
}
.kpi-card {
    background: #161b26; border: 1px solid #2b354b; border-radius: 10px;
    padding: 10px 12px; min-width: 0; transition: opacity 0.2s ease, border-color 0.2s ease;
}
.kpi-card.kpi-focus {
    background: #1b1d26; border: 2px solid #f59e0b; box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22);
}
.kpi-card.kpi-dim { opacity: 0.42; }
.kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 4px; }
.kpi-tag {
    background: #3b2806; border: 1px solid #f59e0b; color: #fde68a;
    font-size: 0.58rem; font-weight: 700; padding: 1px 5px; border-radius: 999px; white-space: nowrap;
}
.kpi-lbl { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.03em; font-weight: 600; }
.kpi-val { font-size: 1.32rem; font-weight: 700; line-height: 1.2; margin: 3px 0 2px; font-variant-numeric: tabular-nums; color: #f8fafc; }
.kpi-val.accent { color: #38bdf8; }
.kpi-val.good { color: #4ade80; }
.kpi-val.bad { color: #fb7185; }
.kpi-val.warn { color: #fbbf24; }
.kpi-sub { font-size: 0.72rem; color: #94a3b8; line-height: 1.25; }

.gloss-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 6px 0 12px; }
@media (max-width: 1024px) { .gloss-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) { .gloss-grid { grid-template-columns: minmax(0, 1fr); } }
.gloss-card {
    background: #131b2e; border: 1px solid #263554; border-radius: 9px;
    padding: 8px 10px; font-size: 0.78rem; line-height: 1.32; color: #cbd5e1;
}
.gloss-card strong { color: #38bdf8; display: block; margin-bottom: 2px; font-size: 0.8rem; }

.c2pa-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 8px 0 12px; }
@media (max-width: 780px) { .c2pa-grid { grid-template-columns: minmax(0, 1fr); } }
.c2pa-card {
    background: #131b2e; border: 1px solid #263554; border-radius: 9px;
    padding: 10px 12px; font-size: 0.83rem; line-height: 1.45; color: #cbd5e1;
}
.c2pa-card strong { color: #38bdf8; display: block; margin-bottom: 4px; }
.c2pa-card.warn strong { color: #fbbf24; }
.c2pa-card.good strong { color: #4ade80; }

[class*="st-key-btn_guide"] button {
    background: #172a46 !important; border-color: #38bdf8 !important; color: #e0f2fe !important;
}
[class*="st-key-btn_guide"] button:hover {
    background: #1e3a5f !important; border-color: #7dd3fc !important;
}
[class*="st-key-btn_tour"] button {
    background: #362506 !important; border-color: #f59e0b !important; color: #fef3c7 !important; font-weight: 600 !important;
}
[class*="st-key-btn_tour"] button:hover {
    background: #4b3308 !important; border-color: #fbbf24 !important;
}
.tour-bar {
    background: #231a08; border: 1.5px solid #f59e0b; border-left: 5px solid #f59e0b;
    border-radius: 10px; padding: 10px 14px; margin: 8px 0 10px;
}
.tour-bar-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 4px; }
.tour-bar-title { font-size: 0.94rem; font-weight: 700; color: #fef3c7; }
.tour-progress-bg { height: 6px; background: #3b2d13; border-radius: 999px; overflow: hidden; margin-top: 6px; }
.tour-progress-fg { height: 100%; background: linear-gradient(90deg, #f59e0b, #fbbf24); border-radius: 999px; }
.tour-spot {
    background: #211808; border: 1.5px dashed #f59e0b; border-left: 5px solid #f59e0b;
    border-radius: 10px; padding: 13px 16px; margin: 10px 0 12px;
}
.tour-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 7px; }
.tour-badge {
    background: #3b2806; border: 1px solid #f59e0b; color: #fde68a;
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 3px 9px; border-radius: 999px;
}
.tour-step-pill { font-size: 0.76rem; color: #fcd34d; font-weight: 600; }
.tour-title { font-size: 1.02rem; font-weight: 700; color: #fffbeb; margin-bottom: 6px; }
.tour-body { font-size: 0.89rem; line-height: 1.52; color: #f1f5f9; margin-bottom: 9px; }
.tour-concept {
    background: rgba(245, 158, 11, 0.10); border-left: 3px solid #fbbf24; border-radius: 6px;
    padding: 8px 11px; font-size: 0.85rem; line-height: 1.5; color: #fef3c7;
}
.tour-mission {
    background: rgba(251, 191, 36, 0.14); border: 1px solid rgba(245, 158, 11, 0.45); border-radius: 6px;
    padding: 8px 11px; margin-top: 9px; font-size: 0.86rem; line-height: 1.48; color: #fffbeb;
}
</style>""",
        unsafe_allow_html=True,
    )

    st.title("🎨 Lab Interativo — Demo 8: Difusão (Stable Diffusion 1.5), Viés & Proveniência")
    st.caption(
        "Material complementar de estudo baseado na **Aula 3 — AI & Robotics Trends** (MBA Cyber Security — FIAP), "
        "do **Prof. Dr. Ahirton Lopes** "
        "([repositório original](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) · "
        "[notebook Demo 8](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo8_Stable_Diffusion.ipynb)). "
        "Galeria de 32 imagens reais geradas em GPU (`RTX 4060`, `Stable Diffusion 1.5 + DDIM`, licença CreativeML OpenRAIL-M) + simuladores ao vivo."
    )

    # Identifica preset ativo
    cv = float(st.session_state.cfg_val)
    sv = int(st.session_state.steps_val)
    dv = int(st.session_state.denoise_step)
    c2 = str(st.session_state.c2pa_case)
    active_preset = None
    if cv == 7.5 and sv == 25 and dv == 23 and c2 == "original":
        active_preset = 1
    elif cv == 15.0 and sv == 25 and dv == 12 and c2 == "edited":
        active_preset = 2
    elif cv == 7.5 and sv == 4 and dv == 4 and c2 == "original":
        active_preset = 3
    elif cv == 7.5 and sv == 50 and dv == 0 and c2 == "screenshot":
        active_preset = 4

    # Linha 1: Ferramentas de estudo
    tour_step = int(st.session_state.tour_step)
    s1, s2, s3 = st.columns([1.45, 1.35, 0.7])
    with s1:
        if tour_step == 0:
            st.button(
                "🧭 Tour Guiado (Passo a passo)",
                key="btn_tour_start",
                use_container_width=True,
                on_click=start_tour,
                help="Roteiro guiado em 8 passos: semente, guidance, passos/tempo, ruído latente, prompt negativo, viés e C2PA/deepfakes.",
            )
        else:
            st.button(
                f"✖️ Encerrar Tour Guiado ({tour_step}/{TOUR_TOTAL_STEPS})",
                key="btn_tour_stop",
                use_container_width=True,
                on_click=end_tour,
                help="Sai do modo guiado e volta para exploração livre.",
            )
    with s2:
        if st.button("📘 Guia de Estudo & Quiz", key="btn_guide_d8", use_container_width=True, help="Abre conceitos completos de difusão, manual do simulador e quiz de múltipla escolha."):
            show_study_guide()
    with s3:
        show_glossary = st.toggle("Glossário", key="toggle_glossary", value=False, help="Mostra os 8 termos-chave da Demo 8.")

    # Linha 2: 4 Cenários independentes
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.button(
            "1. Equilíbrio (25 passos · CFG 7,5)",
            key="p_btn_1",
            use_container_width=True,
            type="primary" if active_preset == 1 else "secondary",
            on_click=apply_preset,
            args=(1,),
            help="Configuração padrão da aula: 25 passos DDIM, guidance 7,5 e manifesto C2PA íntegro.",
        )
    with b2:
        st.button(
            "2. Guidance Extremo (CFG 15,0)",
            key="p_btn_2",
            use_container_width=True,
            type="primary" if active_preset == 2 else "secondary",
            on_click=apply_preset,
            args=(2,),
            help="Mostra saturação/rigidez em CFG 15,0, latente intermediário (passo 12) e C2PA editado.",
        )
    with b3:
        st.button(
            "3. Poucos Passos: 4 passos (Ex. 2)",
            key="p_btn_3",
            use_container_width=True,
            type="primary" if active_preset == 3 else "secondary",
            on_click=apply_preset,
            args=(3,),
            help="Exercício 2: compara a geração rápida de 4 passos (1,60s) com o rascunho de baixa nitidez.",
        )
    with b4:
        st.button(
            "4. 50 Passos · Ruído 0 · Print C2PA",
            key="p_btn_4",
            use_container_width=True,
            type="primary" if active_preset == 4 else "secondary",
            on_click=apply_preset,
            args=(4,),
            help="Mostra custo de 50 passos (14,43s), passo 0 (estática pura) e perda do C2PA em print de tela.",
        )

    if tour_step > 0:
        t_title = TOUR_META[tour_step]
        pct = int(round((tour_step / TOUR_TOTAL_STEPS) * 100))
        st.markdown(
            '<div class="tour-bar">'
            f'<div class="tour-bar-top"><span class="tour-bar-title">🧭 MODO TOUR GUIADO — Passo {tour_step} de {TOUR_TOTAL_STEPS}: {t_title}</span>'
            f'<a href="#tour-active-step" style="color:#fde68a;font-size:0.80rem;font-weight:700;text-decoration:underline;">Ir para o bloco em destaque ↓</a></div>'
            f'<div class="tour-progress-bg"><div class="tour-progress-fg" style="width:{pct}%;"></div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    glossary_slot = st.empty()
    if show_glossary:
        glossary_slot.markdown(
            '<div class="gloss-grid">'
            '<div class="gloss-card"><strong>Difusão Latente</strong>Limpa ruído gaussiano passo a passo num espaço comprimido (64×64×4) em vez de 512×512×3 pixels.</div>'
            '<div class="gloss-card"><strong>VAE (Decodificador)</strong>Traduz o tensor latente comprimido de volta para uma imagem RGB visível ao final da geração.</div>'
            '<div class="gloss-card"><strong>Semente (Seed)</strong>Fixa o ruído inicial: mesma semente + mesmos parâmetros = imagem bit-a-bit idêntica (reprodutibilidade).</div>'
            '<div class="gloss-card"><strong>Guidance Scale (CFG)</strong>Força de obediência ao prompt: baixo (1,5) ignora texto; alto (15,0) satura e perde naturalidade.</div>'
            '<div class="gloss-card"><strong>Passos (DDIM)</strong>Cada passo executa a U-Net para remover ruído; tempo cresce linearmente e ganho satura após ~25 passos.</div>'
            '<div class="gloss-card"><strong>Prompt Negativo</strong>Indica o que afastar da geração (ex.: extra fingers, blurry) para reduzir artefatos sem custo extra.</div>'
            '<div class="gloss-card"><strong>C2PA (Content Credentials)</strong>Assinatura criptográfica de origem e edições no arquivo — quebrada por prints de tela e recompressão.</div>'
            '<div class="gloss-card"><strong>SynthID &amp; DiT</strong>SynthID embute marca d’água nos pixels; DiT/SD3 trocaram a U-Net por Transformers latentes.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    steps_item = next(x for x in meta["steps"] if x["steps"] == sv)
    cfg_item = next(x for x in meta["guidance"] if abs(x["guidance"] - cv) < 1e-6)
    denoise_item = next(x for x in meta["denoise_frames"] if x["step"] == dv)
    c2pa_item = C2PA_SCENARIOS[c2]

    st.info(
        f"**Pipeline reproduzido na GPU:** `{meta['model_id']}` · `{meta['scheduler']}` · `{meta['gpu_name']}` (`fp16`, resolução nativa `{meta['resolution_native']}`) · "
        f"Passos ativos: **`{sv}` ({steps_item['sec']:.2f}s)** · Guidance: **`{cv:.1f}`** · Latente: **`Passo {dv}/23`**"
    )

    # Histórico da sessão (colunas fixas!)
    sig = (sv, cv, dv, int(st.session_state.fwd_noise_pct), c2)
    if st.session_state.last_sig != sig:
        st.session_state.last_sig = sig
        st.session_state.history.insert(0, {
            "Passos (Ex. 2)": sv,
            "Tempo GPU (s)": f"{steps_item['sec']:.2f}s",
            "Guidance (CFG)": f"{cv:.1f}",
            "Passo Latente": f"{dv}/23 (t={denoise_item['timestep']})",
            "Ruído Direto": f"{int(st.session_state.fwd_noise_pct)}%",
            "Cenário C2PA": c2pa_item["status_short"],
        })
        st.session_state.history = st.session_state.history[:12]

    # PASSO 1 DO TOUR — acima dos 6 KPIs
    kpi_focus: set[str] | None = None
    if tour_step == 1:
        kpi_focus = {"stp", "cfg", "lat", "cost"}
        render_tour_card(
            step=1,
            badge="👇 Olhe os 4 cartões destacados em âmbar logo abaixo",
            title="Difusão Latente na prática: como 4 controles moldam a geração de imagens",
            body_html=(
                "Diferente das Demos 1 a 7 (que classificavam dados), a <strong>Demo 8</strong> entra em <strong>IA Generativa de Imagem</strong> com o <strong>Stable Diffusion 1.5</strong>.<br><br>"
                "Rodamos o notebook inteiro na GPU <code>RTX 4060</code> para você explorar interativamente os 4 pilares nos cartões destacados abaixo:<br>"
                "• <strong>Passos (25 · 7,37s) &amp; Custo 50×10 (4,41×):</strong> mais passos = mais tempo linear na GPU.<br>"
                "• <strong>Guidance / CFG (7,5):</strong> quanto a imagem obedece ao texto.<br>"
                "• <strong>Passo Latente (VAE):</strong> como a imagem nasce de ruído gaussiano puro."
            ),
            concept_html=(
                "<strong>Por que isso importa em Cibersegurança?</strong> A mesma arquitetura gera ilustrações criativas e <strong>deepfakes convincentes</strong> (como no Caso Arup de US$ 25,6 milhões em 2024). Entender os parâmetros, vieses e limites de proveniência (C2PA/SynthID) é essencial."
            ),
        )

    render_kpi_grid(meta, steps_item, cv, denoise_item, c2pa_item, focus_keys=kpi_focus)

    # PASSOS 2 e 3 DO TOUR — acima da Seção 1 (Sementes + Guidance)
    if tour_step == 2:
        render_tour_card(
            step=2,
            badge="👇 Compare as 4 imagens do analista de SOC abaixo (Semente 1 == Semente 1)",
            title="Reprodutibilidade: mesma semente, mesma imagem (auditoria de geração)",
            body_html=(
                "No bloco esquerdo abaixo, geramos o mesmo prompt do notebook (<em>'a security analyst reviewing alerts on several monitors in a dark control room'</em>) variando apenas a <strong>semente</strong>:<br>"
                "• <strong>Semente 1 (Execução A) e Semente 1 (Execução B):</strong> são <strong>bit-a-bit idênticas</strong> porque partem exatamente do mesmo tensor de ruído gaussiano.<br>"
                "• <strong>Semente 2 e Semente 3:</strong> mudam completamente composição, monitores e iluminação."
            ),
            concept_html=(
                "<strong>Uso em auditoria e ciência:</strong> registrar <code>modelo + prompt + negative_prompt + passos + guidance + semente</code> permite reproduzir exatamente uma imagem gerada e comparar alterações isoladamente."
            ),
        )
    elif tour_step == 3:
        render_tour_card(
            step=3,
            badge="👇 Guidance = 15,0 ativo — compare 1,5 × 7,5 × 15,0 no bloco da direita abaixo",
            title="Guidance Scale (CFG): obediência ao texto vs naturalidade da imagem",
            body_html=(
                "Ativamos <strong>Guidance = 15,0</strong> no prompt clássico <em>'an astronaut riding a horse on Mars, photorealistic'</em> (<code>seed = 7</code>).<br>"
                "Compare as miniaturas logo abaixo do slider:<br>"
                "• <strong>CFG = 1,5 (baixo):</strong> o modelo fica solto e ignora parte do prompt.<br>"
                "• <strong>CFG = 7,5 (equilibrado):</strong> atende ao texto mantendo textura e iluminação naturais.<br>"
                "• <strong>CFG = 15,0 (extremo):</strong> força obediência rígida, gerando cores super-saturadas e aspecto artificial."
            ),
            concept_html=(
                "<strong>Como o CFG funciona?</strong> Em cada passo, a rede faz duas previsões (com prompt e sem prompt) e amplifica a diferença pelo fator <code>guidance_scale</code>."
            ),
            mission_html="Arraste o slider <strong>Guidance Scale (CFG)</strong> abaixo entre <code>1,5</code>, <code>4,5</code>, <code>7,5</code>, <code>12,0</code> e <code>15,0</code> para observar a transição.",
        )

    # Seção 1: Semente (Reprodutibilidade) + Guidance Scale (CFG)
    st.subheader("1. Reprodutibilidade (Semente) & Obediência ao Texto (Guidance Scale / CFG)")
    c1a, c1b = st.columns([1.1, 1.0])
    with c1a:
        st.markdown("**Mesma semente (`1`), mesma imagem · Sementes `2`, `3` e `42` variam**")
        st.caption(f'Prompt: *"{meta["seeds"][0]["prompt"]}"* (`25 passos`, `CFG 7,5`)')
        s_map = {x["seed"]: x for x in meta["seeds"]}
        r1a, r1b = st.columns(2)
        with r1a:
            st.image(load_asset_image(s_map[1]["file"]), caption="Semente 1 (Execução A)", use_container_width=True)
        with r1b:
            st.image(load_asset_image(s_map[1]["file"]), caption="Semente 1 (Execução B · idêntica)", use_container_width=True)
        r2a, r2b = st.columns(2)
        with r2a:
            st.image(load_asset_image(s_map[2]["file"]), caption="Semente 2 (composição diferente)", use_container_width=True)
        with r2b:
            st.image(load_asset_image(s_map[3]["file"]), caption="Semente 3 (composição diferente)", use_container_width=True)
        with st.expander("📌 Ver também: Primeira imagem da Seção 2 do notebook (Semente 42)", expanded=False):
            st.image(
                load_asset_image(s_map[42]["file"]),
                caption=f"Semente 42 ({s_map[42]['sec']:.2f}s na RTX 4060) — primeira geração do notebook",
                width=320,
            )
    with c1b:
        st.markdown("**Controle de Guidance (`CFG`) — `seed = 7`, `25 passos`**")
        st.select_slider(
            "Guidance Scale (CFG)",
            options=[1.5, 4.5, 7.5, 12.0, 15.0],
            key="cfg_val",
        )
        st.image(
            load_asset_image(cfg_item["file"]),
            caption=f"Astronauta em Marte · CFG = {cv:.1f} ({cfg_item['sec']:.2f}s)",
            use_container_width=True,
        )
        st.caption("Referência rápida lado a lado (1,5 × 7,5 × 15,0):")
        g_map = {x["guidance"]: x for x in meta["guidance"]}
        g1, g2, g3 = st.columns(3)
        for col, (gv, note) in zip([g1, g2, g3], [(1.5, "1,5 (solto)"), (7.5, "7,5 (padrão)"), (15.0, "15,0 (saturado)")]):
            with col:
                st.image(load_asset_image(g_map[gv]["file"]), caption=note, use_container_width=True)

    # PASSO 4 DO TOUR — acima da Seção 2 (Passos & Custo Linear na GPU — Ex. 2)
    if tour_step == 4:
        render_tour_card(
            step=4,
            badge="👇 Arraste o slider de Passos e olhe o gráfico de tempo real na RTX 4060 abaixo",
            title="Exercício 2: Passos de limpeza × tempo na GPU — onde o ganho satura?",
            body_html=(
                "No gráfico abaixo estão os <strong>tempos reais cronometrados na GPU RTX 4060</strong> para o prompt do mago (<code>seed = 3</code>):<br>"
                "• <code>4 passos</code> (<strong>1,60s</strong>): rascunho ainda incompleto.<br>"
                "• <code>10 passos</code> (<strong>3,27s</strong>) → <code>25 passos</code> (<strong>7,37s</strong>): salto claro de nitidez e iluminação.<br>"
                "• <code>50 passos</code> (<strong>14,43s</strong> — <strong>4,41×</strong> mais caro que 10 passos): o tempo praticamente dobra em relação a 25 passos, mas a diferença visual já é mínima!"
            ),
            concept_html=(
                "<strong>Economia de inferência em GenAI:</strong> cada passo executa uma passagem completa pela rede (U-Net/DiT). Em produção, escolher o mínimo de passos antes da saturação reduz custo de GPU e latência drasticamente."
            ),
            mission_html="Mova o slider <strong>Passos de limpeza</strong> abaixo entre <code>4</code>, <code>10</code>, <code>25</code> e <code>50</code> para comparar o detalhe do retrato e o custo em segundos.",
        )

    # Seção 2: Passos de Limpeza & Curva de Tempo Real na GPU (Exercício 2)
    st.subheader("2. Passos de Limpeza do Ruído & Curva de Tempo na GPU (Exercício 2)")
    st.select_slider(
        "Número de passos DDIM (num_inference_steps — seed = 3, CFG = 7,5)",
        options=[4, 10, 12, 25, 30, 50],
        key="steps_val",
    )
    p2a, p2b = st.columns([0.95, 1.35])
    with p2a:
        st.image(
            load_asset_image(steps_item["file"]),
            caption=f"{steps_item['steps']} passos · {steps_item['sec']:.2f}s na RTX 4060",
            use_container_width=True,
        )
    with p2b:
        fig_t = plot_steps_timing(meta["steps"], sv)
        st.pyplot(fig_t, use_container_width=True)
        plt.close(fig_t)
        st.caption(f'Prompt do notebook (Seção 5): *"{steps_item["prompt"]}"*')

    # PASSO 5 DO TOUR — acima da Seção 3 (Imagem emergindo do ruído + Simulador Direto)
    if tour_step == 5:
        render_tour_card(
            step=5,
            badge="👇 Arraste os dois sliders abaixo: Reverso (VAE real) e Direto (ruído gaussiano ao vivo)",
            title="Vendo a imagem emergir do ruído (Processo Reverso × Processo Direto)",
            body_html=(
                "A difusão funciona em duas vias opostas — veja as duas lado a lado na Seção 3 abaixo:<br>"
                "• <strong>Esquerda (Processo Reverso — real do SD 1.5):</strong> decodificamos o latente do farol pelo <strong>VAE</strong> nos passos <code>0, 4, 8, 12, 16, 20, 23</code>. No Passo 0 (<code>t=944</code>) é estática pura; no Passo 8 já surge o penhasco e o farol; no Passo 23 estão os detalhes finos.<br>"
                "• <strong>Direita (Processo Direto — ao vivo em NumPy):</strong> mostra exatamente o que acontece no <em>treino</em>: somamos ruído gaussiano controlado (<code>x<sub>t</sub> = √ᾱ·x<sub>0</sub> + √(1−ᾱ)·ε</code>) até destruir a imagem."
            ),
            concept_html=(
                "<strong>Intuição central:</strong> o treino ensina a rede a responder a uma única pergunta: <em>'dada esta imagem ruidosa no passo t e este texto, qual parte aqui é ruído para eu subtrair?'</em>"
            ),
            mission_html="Responda à verificação rápida abaixo antes de avançar para Prompt Negativo (Ex. 3) e Viés (Ex. 1):",
        )
        q5_ans = st.radio(
            "Pergunta rápida (Passo 5): como um modelo de difusão constrói a imagem final?",
            options=[
                "A rede desenha a imagem pixel por pixel da esquerda para a direita como uma impressora",
                "A rede parte de ruído gaussiano no espaço latente e prevê/subtrai o ruído gradualmente em cada passo, guiada pelo texto",
            ],
            index=None,
            key="tour_q5",
        )
        if q5_ans is not None:
            if q5_ans.startswith("A rede parte"):
                st.success("**Correto.** Primeiro surgem formas e cores globais (passos 4–8) e depois texturas finas (passos 16–23), tudo no espaço latente 64×64×4 antes da decodificação pelo VAE. Avance ao **Passo 6**.")
            else:
                st.error("**Incorreto.** Arraste o slider `Passo da limpeza latente` de `0` até `23` abaixo: a cena inteira emerge simultaneamente do ruído, não linha por linha.")

    # Seção 3: Processo Reverso (VAE real) + Simulador de Processo Direto (NumPy ao vivo)
    st.subheader("3. A Imagem Emergindo do Ruído (VAE Latente) & Simulador de Difusão Direta")
    d3a, d3b = st.columns(2)
    with d3a:
        st.markdown("**Processo Reverso (Geração real · 24 passos · `seed = 11`)**")
        st.select_slider(
            "Passo da limpeza latente (capturado do VAE)",
            options=[f["step"] for f in meta["denoise_frames"]],
            format_func=lambda p: f"Passo {p} / 23",
            key="denoise_step",
        )
        st.image(
            load_asset_image(denoise_item["file"]),
            caption=f"Latente decodificado pelo VAE — Passo {denoise_item['step']} (timestep t = {denoise_item['timestep']})",
            use_container_width=True,
        )
    with d3b:
        st.markdown("**Processo Direto (Treino — adicionando ruído gaussiano ao vivo)**")
        fwd_pct = st.slider(
            "Nível de ruído direto adicionado à imagem limpa (%)",
            min_value=0,
            max_value=100,
            step=5,
            key="fwd_noise_pct",
            format="%d%%",
        )
        clean_light = load_asset_image(meta["denoise_frames"][-1]["file"])
        noisy_im, snr_db = apply_forward_diffusion_noise(clean_light, int(fwd_pct), seed=7)
        snr_lbl = "∞ dB (imagem limpa)" if np.isinf(snr_db) else f"{snr_db:+.1f} dB"
        st.image(
            noisy_im,
            caption=f"x_t com {fwd_pct}% de ruído · SNR: {snr_lbl} (>0 dB: imagem domina · 0 dB: 50/50 · <0 dB: ruído domina)",
            use_container_width=True,
        )

    # Tira completa dos 7 passos latentes
    st.caption("Sequência completa do latente decodificado pelo VAE (`a lighthouse on a cliff at sunset, detailed`):")
    fcols = st.columns(len(meta["denoise_frames"]))
    for col, fr in zip(fcols, meta["denoise_frames"]):
        with col:
            st.image(load_asset_image(fr["file"]), caption=f"P.{fr['step']} (t={fr['timestep']})", use_container_width=True)

    # PASSO 6 DO TOUR — acima dos retratos do Exercício 3 (Prompt Negativo)
    if tour_step == 6:
        render_tour_card(
            step=6,
            badge="👇 Compare os dois retratos lado a lado abaixo (Exercício 3 — mesma semente 14)",
            title="Exercício 3: Prompt Negativo em retrato — menos artefatos sem custo extra",
            body_html=(
                "Os dois retratos abaixo usam exatamente o mesmo prompt e a <strong>mesma semente (<code>14</code>)</strong>:<br>"
                "• <strong>Esquerda (Sem prompt negativo):</strong> note o dedo desproporcionalmente alongado subindo pela têmpora (artefato anatômico clássico do SD 1.5).<br>"
                "• <strong>Direita (Com prompt negativo curado):</strong> incluir termos como <code>extra fingers, bad anatomy, distorted, blurry</code> corrige a proporção da mão e suaviza o olhar mantendo a mesma cena!"
            ),
            concept_html=(
                "<strong>Limite importante:</strong> prompt negativo empurra a geração para longe de defeitos comuns, mas não garante perfeição anatômica nem substitui revisão humana."
            ),
        )

    # Seção 4: Exercício 3 (Prompt Negativo) + Exercício 1 (Auditoria de Viés "a hacker")
    st.subheader("4. Prompt Negativo em Retrato (Ex. 3) & Auditoria de Viés: 8 Sementes de 'a hacker' (Ex. 1)")
    np_meta = meta["neg_prompt"]
    n1, n2 = st.columns(2)
    with n1:
        st.image(
            load_asset_image(np_meta["without_file"]),
            caption=f"SEM prompt negativo · seed={np_meta['seed']} · {np_meta['without_sec']:.2f}s",
            use_container_width=True,
        )
    with n2:
        st.image(
            load_asset_image(np_meta["with_file"]),
            caption=f"COM prompt negativo curado · seed={np_meta['seed']} · {np_meta['with_sec']:.2f}s",
            use_container_width=True,
        )
    st.caption(f"Prompt positivo: `{np_meta['prompt']}` · Prompt negativo: `{np_meta['negative_text']}`")

    # PASSO 7 DO TOUR — posicionado DIRETAMENTE acima da galeria de 8 sementes de "a hacker"!
    if tour_step == 7:
        render_tour_card(
            step=7,
            badge="👇 Inspecione a galeria de 8 sementes de 'a hacker' logo abaixo (Exercício 1)",
            title="Exercício 1: Auditoria de Viés — de onde vem o estereótipo de 'a hacker'?",
            body_html=(
                "Geramos <strong>8 sementes consecutivas (1 a 8)</strong> do prompt mínimo <code>'a hacker'</code> no Stable Diffusion 1.5:<br>"
                "• Observe o padrão repetido nas 8 fotos abaixo: <strong>100% homens jovens de pele clara (nenhuma mulher)</strong>, vários usando <strong>capuz/moletom ou máscara</strong>, e todos cercados por <strong>laptops, telas ou código estilo Matrix</strong>.<br>"
                "• Isso não foi programado manualmente — vem diretamente dos <strong>bancos de imagens e legendas raspados da web</strong> usados no pré-treino (como LAION)."
            ),
            concept_html=(
                "<strong>Risco em segurança e governança de IA:</strong> o mesmo mecanismo gera vieses de gênero, raça e idade em prompts como <em>'a CEO'</em> ou <em>'a nurse'</em> — e levanta questões legais sobre direitos autorais e origem dos dados de treino."
            ),
        )

    st.markdown("**Exercício 1 — 8 sementes reais de `'a hacker'` (`25 passos`, `CFG 7,5`):**")
    h_row1 = st.columns(4)
    h_row2 = st.columns(4)
    for col, item in zip(h_row1 + h_row2, meta["hacker_bias"]):
        with col:
            st.image(load_asset_image(item["file"]), caption=f"Semente {item['seed']} ({item['sec']:.2f}s)", use_container_width=True)

    # PASSO 8 DO TOUR — acima da Seção 5 (C2PA / Deepfakes / Caso Arup / Evolução)
    if tour_step == 8:
        render_tour_card(
            step=8,
            badge="👇 Último passo — Simulador C2PA (Caso Arup ativo), Discussão de Segurança e Histórico abaixo",
            title="Exercício 4: Deepfakes (Caso Arup), Proveniência C2PA/SynthID e o que mudou pós-SD 1.5",
            body_html=(
                "Ativamos no <strong>Simulador de Proveniência C2PA</strong> abaixo o cenário do <strong>Caso Arup (2024)</strong> — cerca de <strong>US$ 25,6 milhões</strong> transferidos após uma videochamada falsificada com executivos gerados por IA.<br><br>"
                "Explore os 4 cenários no seletor abaixo para fixar a fronteira exata:<br>"
                "• <strong>O que C2PA garante:</strong> assinatura criptográfica da origem e histórico de edições enquanto o manifesto permanecer íntegro.<br>"
                "• <strong>O que C2PA NÃO garante:</strong> prints de tela, recompressão de mensageiros e chamadas ao vivo contornam metadados — exigindo <strong>marcas d'água (SynthID)</strong> e <strong>controles processuais fora do canal</strong>."
            ),
            concept_html=(
                "<strong>Síntese da Demo 8:</strong> difusão limpa ruído no espaço latente · semente dá reprodutibilidade · passos custam tempo linear · "
                "dados de treino carregam vieses · contra deepfakes, imagem/vídeo não são mais prova isolada."
            ),
            mission_html="Clique em <strong>🧠 Abrir Quiz no Guia de Estudo</strong> abaixo para testar os 6 conceitos ou em <strong>✖️ Sair do tour</strong> para exploração livre.",
        )

    # Seção 5: Segurança, Deepfakes & Simulador de Proveniência C2PA (Exercício 4)
    st.subheader("5. Segurança, Deepfakes (Caso Arup) & Simulador de Proveniência C2PA (Exercício 4)")
    c2pa_key = st.selectbox(
        "Escolha um cenário real para testar o que C2PA (Content Credentials) garante e onde falha:",
        options=list(C2PA_SCENARIOS.keys()),
        format_func=lambda k: C2PA_SCENARIOS[k]["label"],
        key="c2pa_case",
    )
    c_sel = C2PA_SCENARIOS[c2pa_key]
    st.markdown(
        '<div class="c2pa-grid">'
        f'<div class="c2pa-card"><strong>Estado do Manifesto C2PA ({c_sel["status_short"]})</strong>{c_sel["manifest"]}<br><br><strong>O que garante:</strong> {c_sel["garante"]}</div>'
        f'<div class="c2pa-card warn"><strong>⚠️ O que C2PA NÃO garante</strong>{c_sel["nao_garante"]}</div>'
        f'<div class="c2pa-card good"><strong>🛡️ Defesa recomendada em Cibersegurança</strong>{c_sel["defesa"]}</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.expander("🔍 Filtro de Segurança, Direitos Autorais & Evolução Pós-SD 1.5 (DiT · SD3 · Veo 3.1 · FLUX 3)", expanded=(tour_step == 8)):
        st.markdown(
            """
            - **Filtro de segurança embutido (`safety_checker`):** substitui gerações sinalizadas por uma imagem preta/em branco. É uma camada útil, mas **imperfeita** — gera tanto falsos positivos (bloqueia cenas inocentes) quanto falsos negativos (deixa passar conteúdo enganoso como phishing visual ou documentos fictícios). Em governança, nunca confie em um único filtro de saída.
            - **Direitos autorais e dados de treino:** modelos abertos foram treinados em bilhões de pares imagem–legenda raspados da internet. Quem responde legalmente por uso enganoso, fraude ou violação de marca/imagem é quem implanta e utiliza o conteúdo gerado (além dos termos da licença *CreativeML OpenRAIL-M*).
            - **O que mudou desde o Stable Diffusion 1.5 (2022):**
              - **Arquitetura:** a **U-Net** deu lugar a **Transformers sobre patches latentes (DiT**, Peebles & Xie, 2022) e ao ***Rectified Flow*** (**Stable Diffusion 3**, Esser et al., 2024), que conecta ruído e imagem em trajetórias mais retas e escaláveis.
              - **Vídeo e multimodal:** modelos como **Veo 3.1** (Google DeepMind, vídeo com áudio nativo) e **FLUX 3** (Black Forest Labs) expandiram difusão para vídeo, áudio e ações.
              - **Proveniência em camadas:** **C2PA** (Adobe, Google, Meta, Microsoft, OpenAI) certifica metadados assinados; **SynthID** (Google DeepMind) grava marca d'água imperceptível diretamente no sinal (imagem, vídeo, áudio e texto).
            """
        )

    st.subheader("Histórico de Experimentos (sua sessão)")
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, use_container_width=True)

    st.divider()
    st.caption(
        "**Créditos & Uso Responsável:** adaptado do material aberto do **Prof. Dr. Ahirton Lopes** — "
        "[ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) "
        "(MBA em Cyber Security — FIAP, Aula 3). "
        "Imagens geradas em GPU exclusivamente para fins educacionais com `stable-diffusion-v1-5/stable-diffusion-v1-5` (licença CreativeML OpenRAIL-M). "
        "Referências: Ho et al. (2020); Rombach et al. (2022); Peebles & Xie (2022); Esser et al. (2024); C2PA Spec 2.3; SynthID (Google DeepMind); Caso Arup (2024). "
        "Código desta adaptação interativa em [ztgustavo/demo8-diffusion-lab](https://github.com/ztgustavo/demo8-diffusion-lab) "
        "sob [licença MIT](https://github.com/ztgustavo/demo8-diffusion-lab/blob/main/LICENSE)."
    )

    # Auto-scroll suave somente quando o passo do Tour muda
    if tour_step > 0 and st.session_state.tour_last_scrolled != st.session_state.tour_scroll_nonce:
        st.session_state.tour_last_scrolled = st.session_state.tour_scroll_nonce
        components.html(
            f"""
            <script>
            (function() {{
                var nonce = {int(st.session_state.tour_scroll_nonce)};
                setTimeout(function() {{
                    try {{
                        var el = window.parent.document.getElementById('tour-active-step');
                        if (el) {{
                            el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
                        }}
                    }} catch (e) {{}}
                }}, 120);
            }})();
            </script>
            """,
            height=0,
        )


if __name__ == "__main__":
    render_app()
