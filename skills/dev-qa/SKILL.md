---
name: dev-qa
description: Realiza QA técnico independente sobre uma revisão congelada e seus critérios.
metadata:
  task_role: review
  hermes:
    category: development
---

# Realiza QA técnico independente sobre uma revisão congelada e seus critérios

Execute somente esta etapa, sem iniciar outro pipeline. Respeite as permissões do pedido e identifique a revisão avaliada.

Exija sessão isolada, base, patch completo, critérios e ambiente reproduzível. Não use conversa do Dev. Se faltar confirmação de isolamento ou diversidade de família pelo host, reporte pendência. Reexecute testes e tente refutar cada CA com exemplos próprios em cópia descartável. Confira compatibilidade, regressão e riscos. Não edite o candidato.

## Entrega

Veredito approved ou rework, critérios cobertos, comandos, evidências, riscos e reprodução dos achados. Use o schema SeniorQAReview quando fornecido. Falta de evidência essencial impede aprovação.
