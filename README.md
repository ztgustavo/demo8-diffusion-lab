# Lab Interativo — Demo 8: Modelos de Difusão (Stable Diffusion 1.5), Viés & Proveniência

Aplicação web interativa (Streamlit) criada como material complementar de estudo para a **Aula 3 — Artificial Intelligence & Robotics Trends** (MBA em Cyber Security — FIAP).

## Créditos e Uso Responsável
- **Material original:** Prof. Dr. Ahirton Lopes — [ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends)
- **Notebook base:** [Notebooks/Demo8_Stable_Diffusion.ipynb](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo8_Stable_Diffusion.ipynb)
- **Modelo utilizado na geração da galeria:** `stable-diffusion-v1-5/stable-diffusion-v1-5` (`DDIMScheduler`, `fp16`, licença CreativeML OpenRAIL-M).
- **Uso responsável:** todas as imagens exibidas foram geradas exclusivamente para fins educacionais, sem imitar pessoas reais nem produzir conteúdo enganoso.
- **Referências:** Ho et al. (2020); Rombach et al. (2022); Peebles & Xie (2022); Esser et al. (2024); C2PA Spec 2.3; SynthID (Google DeepMind).

## O que você pode explorar no laboratório
- **Tour Guiado em 8 passos (`🧭 Tour Guiado`):** percorre do ruído gaussiano latente até deepfakes, viés de dados de treino e proveniência (C2PA / SynthID).
- **Semente, Guidance (CFG) e Passos (com tempos reais na GPU RTX 4060):** compare lado a lado a reprodutibilidade de sementes, o controle de obediência ao texto (`1,5` a `15,0`) e a curva tempo × passos (`4` a `50` — Exercício 2).
- **Imagem Emergindo do Ruído (VAE Latente) + Simulador de Difusão Direta ao Vivo:** arraste o slider do Passo `0` ao Passo `23` para ver o farol se formar e teste a adição matemática de ruído gaussiano em tempo real.
- **Prompt Negativo em Retrato (Exercício 3):** compare sem vs com `negative_prompt` curado.
- **Auditoria de Viés (Exercício 1):** inspecione as 8 sementes reais de `"a hacker"` e discuta a origem dos estereótipos nos dados de treino.
- **Segurança, Deepfakes (Caso Arup 2024) & Simulador C2PA (Exercício 4):** teste o que C2PA garante e onde falha (screenshot, recompressão, chamada ao vivo).
- **Guia de Estudo & Quiz (`📘`):** 3 abas completas + 6 perguntas de múltipla escolha.

## Rodar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Licença
Distribuído sob licença [MIT](LICENSE).
