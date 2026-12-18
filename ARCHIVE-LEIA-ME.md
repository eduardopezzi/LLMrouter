# ⚠️ Branch de arquivo — NÃO MERGEAR

Esta branch existe apenas para preservar o conteúdo de
`Hermes-ollama-cloud-priorities` (removida em 18/12/2026 na limpeza de branches).

Ela parte de um ponto **antigo** da main. Mergear ou restaurar por cima da main
**reverteria código** entregue depois (redaction LGPD, roteamento Ollama, etc.).

## O que aqui interessa (3 arquivos)

- `config/models.example.yaml` — política de prioridade ollama-cloud (P1 frontier / P2 código / P3 equilíbrio / P4 volume)
- `tests/test_model_catalog.py`
- `tests/test_registry_loader.py`

## Estado quando foi arquivada

A política nunca foi aplicada: a config real de produção (`config/models.yaml` na VPS)
segue outra ordem, e os modelos `ollama/*:cloud` estão desabilitados desde 09/12
(sem signin → 401). Para reaproveitar a ideia, copie os trechos desejados à mão
para uma branch nova a partir da main atual — não faça merge desta branch.
