# Regressão Linear — Modelo de Avaliação de Produtividade de Negócios

O arquivo principal e vitrine deste repositório é o **[`prototipo1.py`](./prototipo1.py)**. Ele implementa um modelo de regressão linear do zero em Python para estimar valores de negócio (como faturamento) a partir de quantidades informadas pelo usuário, exibindo o aprendizado em 4 gráficos.

## Download e acesso rápido
- **[Ver `prototipo1.py` no navegador](https://github.com/Danfcc-THEstar/regressao-linear-modelo-de-avalia-o-de-produtividade-de-neg-cios/blob/main/prototipo1.py)**
- **[Baixar somente o `prototipo1.py` (direto)](https://raw.githubusercontent.com/Danfcc-THEstar/regressao-linear-modelo-de-avalia-o-de-produtividade-de-neg-cios/main/prototipo1.py)** *(clique direito → "Salvar link como..." se abrir o texto)*
- **[Baixar projeto completo (`.zip`)](https://github.com/Danfcc-THEstar/regressao-linear-modelo-de-avalia-o-de-produtividade-de-neg-cios/archive/refs/heads/main.zip)**

> **Como este projeto foi feito:** todos os códigos foram **escritos à mão** por mim como parte da minha jornada de aprendizado em Machine Learning, e **revisados com apoio de IA (Claude e Gemini)** para validar matemática, organizar os gráficos e adicionar travas de segurança.

---

## Para donos de negócio (sem precisar entender código nem matemática)

Você digita alguns números reais do seu negócio — por exemplo, quantos produtos vendeu e quanto entrou no caixa:
- *"Vendi 10 caixas de leite e faturei R$ 50."*
- *"Vendi 20 caixas e faturei R$ 100."*
- *"Vendi 30 caixas e faturei R$ 152."*

O programa analisa esse histórico, testa **1.000 ajustes** até errar o menos possível e mostra uma tela com o resultado.

### O que é a "Reta aprendida"?
No gráfico **"Regressão linear"**:
- Os **pontinhos** são o passado real do seu negócio (o que já aconteceu).
- A **reta aprendida** (linha vermelha) é a **tendência geral** que a IA descobriu olhando esses pontinhos — sem se confundir com um dia atípico ou pequenas variações.

Ela serve para responder *"e se?"* antes de tomar decisão:
- *"Se eu vender 50 caixas em vez de 30, quanto devo faturar?"* → É só olhar na altura da reta.
- *"Esse dia foi bom ou fraco?"* → Pontos **acima** da reta renderam mais que o padrão; **abaixo**, renderam menos.
- *"Vale a pena reforçar o estoque?"* → Ajuda a planejar compras e caixa sem ir só no achismo.

### Como usar os dois números finais (`w` e `b`)
Ao final, o programa mostra **`w`** e **`b`**:
- **`w` (valor por unidade):** em média, quanto entra a mais no caixa a cada 1 unidade vendida.
- **`b` (base fixa):** um ponto de partida fixo do ajuste (fica perto de zero quando o valor é proporcional à quantidade).

Para fazer uma previsão na calculadora do celular:

```text
Previsão = (quantidade que quero vender × w) + b
```

*Exemplo:* se o programa mostrou `w = 5.00` e `b = 2.00`, para estimar 40 caixas: `(40 × 5) + 2 = R$ 202,00`.

### O que são os outros 3 gráficos?
Apenas o gráfico da reta serve para tomar decisão. Os outros 3 são o **"comprovante de que a IA estudou direito e não chutou"**:
1. **Custo ao longo das iterações** *(superior esquerdo)*: mostra o erro caindo do início até estabilizar.
2. **Soup bowl 3D** *(inferior esquerdo)*: mostra todas as tentativas possíveis em formato de tigela — o fundo é onde o erro é menor.
3. **Tigela vista de cima (contorno)** *(inferior direito)*: mostra o caminho que a IA percorreu saindo do zero (ponto laranja) até chegar na melhor resposta final (`X` azul).

> **Aviso importante:** a previsão funciona melhor para valores **dentro ou perto** dos dados informados e não substitui a análise de fatores externos (promoções, época do ano, variação de custo do fornecedor).

---

## Para desenvolvedores (Python / Machine Learning)

O **`prototipo1.py`** implementa regressão linear univariada com *batch gradient descent* implementado manualmente (sem `scikit-learn`), usando apenas `numpy` e `matplotlib`.

### Modelo matemático
- **Hipótese:** $f_{w,b}(x) = w \cdot x + b$ (`linear_regrecion`)
- **Função de custo (MSE / 2):** $J(w, b) = \frac{1}{2m}\sum_{i=1}^{m} (f_{w,b}(x^{(i)}) - y^{(i)})^2$ (`custo`)
- **Gradiente descendente:** (`gradiente_descendente`, `m_interact = 1000`, `w = 0`, `b = 0`)
  $$w \leftarrow w - \alpha \frac{1}{m}\sum_{i=1}^{m}(f_{w,b}(x^{(i)}) - y^{(i)})x^{(i)}, \qquad b \leftarrow b - \alpha \frac{1}{m}\sum_{i=1}^{m}(f_{w,b}(x^{(i)}) - y^{(i)})$$
- **Escala e taxa de aprendizado adaptativa:** o usuário escolhe uma escala de `1` a `7` (`model = 10 ** escolha`) e o programa define:
  - $\alpha = \frac{1}{\text{model}^2 + 1}$
  - `LIMITE_X` $= \sqrt{\frac{2}{\alpha} - 1}$ — garante estabilidade numérica da atualização do gradiente para $|x| \le \text{LIMITE\_X}$.

### Validações e segurança
- Conversão segura com `np.asarray(..., dtype=float)` em `custo` e `gradiente_descendente`.
- Bloqueio de entradas vazias, tamanhos diferentes entre `x` e `y`, valores não finitos (`nan`/`inf`) e `x` acima de `LIMITE_X`.
- Detecção de overflow numérico durante o treinamento com `np.isfinite` e supressão de `RuntimeWarning` (`np.errstate`).
- Aviso quando `x` é muito pequeno em relação à escala escolhida (evitando sub-aprendizado silencioso).
- Banner inicial e execução protegidos por `if __name__ == "__main__":` (import seguro sem efeitos colaterais).
- Tratamento de `ValueError` exibindo o motivo real do erro e saída limpa com `Ctrl+C` (`KeyboardInterrupt` / `EOFError`).

### Como instalar e executar

```bash
pip install -r requirements.txt
python prototipo1.py
```

Durante a execução:
1. Escolha a escala de `1` a `7` conforme o maior valor de `x` (ex.: `1` para até `10`, `2` para até `100`, etc.).
2. Digite os valores de `x` separados por espaço (ex.: `1 2 3 4 5`).
3. Digite os valores de `y` separados por espaço (ex.: `3 5 7 9 11`).
4. Use ponto (`.`) para casas decimais.

---

## Mapa da evolução do aprendizado (`evolucao/`)

O **`prototipo1.py`** na raiz é a **etapa final / vitrine do projeto**. A pasta [`evolucao/`](./evolucao) guarda os arquivos anteriores que mostram minha progressão passo a passo:

| Etapa | Pasta | O que foi praticado |
| :--- | :--- | :--- |
| 01 | [`evolucao/01_primeiros_graficos/`](./evolucao/01_primeiros_graficos/) | Primeiros gráficos de dispersão (`plt.scatter`) com `numpy` e `matplotlib`. |
| 02 | [`evolucao/02_visualizacao_3d_interativa/`](./evolucao/02_visualizacao_3d_interativa/) | Função de custo `J(w, b)`, superfície 3D (*soup bowl*) e contorno interativo com clique do mouse. |
| 03 | [`evolucao/03_pratica_cli/`](./evolucao/03_pratica_cli/) | Primeira versão interativa no terminal com gradiente descendente e leitura de `x` e `y`. |
| 04 | [`evolucao/04_referencia_curso_semana1/`](./evolucao/04_referencia_curso_semana1/) | Script de referência dos estudos da Semana 1 (função de custo, gradiente e divergência). |

---

## Créditos e processo de desenvolvimento

- **Autor:** Daniel Francisco Carneiro Cavalcanti ([`Danfcc-THEstar`](https://github.com/Danfcc-THEstar))
- **Processo:** códigos desenvolvidos manualmente durante os estudos de Machine Learning, com revisões, testes e ajustes pontuais de segurança auxiliados por IA (**Claude** e **Gemini**).
