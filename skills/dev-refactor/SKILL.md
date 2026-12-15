---
name: dev-refactor
description: Refatora código após GREEN preservando comportamento e contratos.
metadata:
  task_role: refactoring
  hermes:
    category: development
---

# Refatora código após GREEN preservando comportamento e contratos

Execute somente esta etapa, sem iniciar outro pipeline. Respeite as permissões do pedido e identifique a revisão avaliada.

Confira GREEN antes de alterar código. Procure duplicação, acoplamento ou complexidade na fatia autorizada. Só faça mudanças internas com benefício concreto. Preserve testes protegidos, interfaces e escopo. Compare os mesmos testes antes e depois, execute lint e tipos pertinentes.

## Entrega

Diff incremental e evidências de equivalência, ou conclusão de que não há melhoria justificada. Identifique qualquer regressão.
