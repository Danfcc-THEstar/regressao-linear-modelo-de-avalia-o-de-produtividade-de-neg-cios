# 02 — Visualização 3D e Interativa (`Grafico3d.py`)

Segunda etapa: entender visualmente como a **função de custo** $J(w, b)$ funciona antes de automatizar o aprendizado.

- `compute_cost()`: calcula o erro médio quadrático dividido por $2m$.
- `plot_data_and_fit()`: mostra os pontos reais junto com uma reta manual (`w=200, b=100`).
- `soup_bowl()`: gera a superfície 3D em formato de "tigela" para vários pares `(w, b)`.
- `interactive_cost()`: abre um gráfico de contorno onde **clicar** atualiza a reta e o custo na hora.

## Como rodar
```bash
python Grafico3d.py
```

*Código escrito à mão durante os estudos e revisado com apoio de IA (Claude e Gemini).*
