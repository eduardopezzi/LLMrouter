---
name: dev-security
description: Avalia defensivamente riscos de segurança e privacidade do patch antes do QA.
metadata:
  task_role: security_audit
  hermes:
    category: development
---

# Avalia defensivamente riscos de segurança e privacidade do patch antes do QA

Execute somente esta etapa, sem iniciar outro pipeline. Respeite as permissões do pedido e identifique a revisão avaliada.

Leia critérios e diff sem alterar o candidato. Revise limites de acesso, minimização de dados, tratamento de erros, exposição em logs e mudanças de permissões. Compare com a política do projeto. Use evidências sanitizadas.

## Entrega

Riscos com localização, impacto, gravidade, mitigação e indicação de bloqueio. Destaque o que não foi possível validar.
