# 03 — Primeira Versão Interativa no Terminal (`pratica1.py`)

Terceira etapa: juntar `linear_regrecion`, `custo` e `gradiente_descendente` com entrada pelo terminal (`input`) para o usuário digitar os próprios valores de `x` e `y`, visualizar a queda do custo e ver a reta aprendida.

Foi a base direta que evoluiu para o [`prototipo1.py`](../../prototipo1.py) na raiz do repositório (que adicionou escala adaptativa, painel com 4 gráficos e explicação guiada).

- Inclui também `mensagem()`, função auxiliar para aceitar separadores `,`, `;`, `/` e `:` preservando ponto decimal.
- Possui ajuste automático de `alpha` (`min(0.00271, 1 / (mean(x²) + 1))`) e validações contra valores vazios, `nan`, `inf` e overflow.

## Como rodar
```bash
python pratica1.py
```

*Código escrito à mão durante os estudos e revisado com apoio de IA (Claude e Gemini).*
