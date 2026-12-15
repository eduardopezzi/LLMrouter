---
name: dev-acceptance
description: Valida o valor entregue como PO após QA aprovado e emite parecer por critério.
metadata:
  task_role: review
  hermes:
    category: development
---

# Valida o valor entregue como PO após QA aprovado e emite parecer por critério

Execute somente esta etapa, sem iniciar outro pipeline. Respeite as permissões do pedido e identifique a revisão avaliada.

Receba plano congelado, candidato identificado, resultado do QA e meio de demonstração. Confira revisão e aprovação técnica. Execute ou confira uma demonstração por CA com dados representativos. Registre esperado e observado. Não modifique os critérios para acomodar a entrega. Destaque métricas que dependem de uso futuro.

## Entrega

Parecer de agente por CA com accepted booleano e demo apontando para a evidência. Inclua request_id e hashes verificados do plano e patch quando disponíveis. Falta de demonstração impede aceite. Não substitua aprovação humana reservada.
